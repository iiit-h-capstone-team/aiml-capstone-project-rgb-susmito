"""Generate model responses and cache them to disk (checkpointed & resumable).

One cache file per (run_tag, model, task, noise_rate) under ``outputs/generations``.
Each line is a self-contained record of the call: the composed docs, provenance
meta, and the response. Re-running skips ids already present, so a run
interrupted by a rate limit resumes for free, and metrics are always recomputed
from these files -- never by re-calling the API.
"""
from __future__ import annotations

import json
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm

from . import config, prompt
from .config import ModelSpec
from .context_builder import build_context
from .data_loader import Record


def gen_cache_path(run_tag: str, model: ModelSpec, task: str, noise_rate: float) -> Path:
    prefix = f"{run_tag}__" if run_tag else ""
    return config.GEN_DIR / f"{prefix}{model.slug}__{task}__nr{noise_rate}.jsonl"


def load_cache(path: Path) -> dict[int, dict]:
    cache: dict[int, dict] = {}
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:  # tolerate a partial final line from an interrupted run
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                cache[row["id"]] = row
    return cache


def _build_oracle(record: Record, ctx, task: str) -> dict:
    oracle = {
        "task": task,
        "record_id": record.id,
        "answer": record.answer,
        "noise_rate": getattr(ctx, "noise_rate", 0.0) if ctx else 0.0,
    }
    if ctx is not None and record.task_type != "fact":
        if record.task_type == "int":
            oracle["support_frac"] = (ctx.covered_groups / record.n_subanswers) if record.n_subanswers else 0.0
        else:  # refine (also used by the negative-rejection "reject" label)
            oracle["support_frac"] = ctx.n_positive / config.PASSAGE_NUM
    if record.task_type == "fact":
        oracle["fakeanswer"] = record.fakeanswer
    return oracle


def run_generations(
    client,
    model: ModelSpec,
    task: str,
    records: list[Record],
    noise_rate: float,
    *,
    passage_num: int = config.PASSAGE_NUM,
    temperature: float = config.TEMPERATURE,
    correct_rate: float = 0.0,
    nodoc: bool = False,
    mock: bool = False,
    run_tag: str = "",
    limit: int | None = None,
    workers: int = 1,
) -> list[dict]:
    """Generate (or load cached) responses for one (model, task, noise_rate)."""
    config.ensure_dirs()
    path = gen_cache_path(run_tag, model, task, noise_rate)
    cache = load_cache(path)

    selected = records[:limit] if limit else records
    todo = [r for r in selected if r.id not in cache]

    lock = threading.Lock()
    fh = open(path, "a", encoding="utf-8")

    def work(record: Record) -> dict | None:
        try:
            if nodoc:
                docs, meta, messages = [], {"n_docs": 0}, prompt.build_nodoc_messages(record.query)
                oracle = _build_oracle(record, None, task)
            else:
                rng = random.Random(config.SEED)  # fresh per record (mirrors repo re-seed)
                ctx = build_context(record, noise_rate, passage_num, rng, correct_rate)
                docs, meta = ctx.docs, ctx.meta()
                messages = prompt.build_messages(record.query, docs)
                oracle = _build_oracle(record, ctx, task)

            response, usage = client.generate(
                model, messages, temperature=temperature,
                max_tokens=model.max_tokens, oracle=oracle,
            )
            row = {
                "id": record.id,
                "query": record.query,
                "answer": record.answer,
                "task": task,
                "noise_rate": noise_rate,
                "model": model.id,
                "n_docs": meta.get("n_docs"),
                "docs_meta": meta,
                "docs": docs,
                "response": response,
                "usage": usage,
                "mock": mock,
            }
            if record.task_type == "fact":
                row["fakeanswer"] = record.fakeanswer
            with lock:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
            return row
        except Exception as e:  # keep going; the record retries on the next run
            print(f"[error] {model.id} {task} id={record.id}: {e}")
            return None

    desc = f"{'MOCK ' if mock else ''}{model.id} {task} nr={noise_rate}"
    try:
        if workers > 1 and not mock:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                for row in tqdm(ex.map(work, todo), total=len(todo), desc=desc):
                    if row:
                        cache[row["id"]] = row
        else:
            for record in tqdm(todo, desc=desc):
                row = work(record)
                if row:
                    cache[record.id] = row
    finally:
        fh.close()

    return [cache[r.id] for r in selected if r.id in cache]

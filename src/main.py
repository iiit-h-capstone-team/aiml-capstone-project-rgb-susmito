"""CLI entry point.

Examples
--------
Offline dry run (no API key), 5 records per condition, all four tasks::

    python -m src.main --task all --mock --limit 5

Full evaluation on Groq (needs GROQ_API_KEY in .env)::

    python -m src.main --task all

Just check which configured models the live catalog serves::

    python -m src.main --list-models
"""
from __future__ import annotations

import argparse
import datetime as _dt

from . import config
from .config import get_models
from .groq_client import GroqLLM, MockLLM
from .tasks import (
    counterfactual,
    information_integration,
    negative_rejection,
    noise_robustness,
)

TASKS = {
    "noise": noise_robustness,
    "reject": negative_rejection,
    "integration": information_integration,
    "counterfactual": counterfactual,
}


def _parse_args(argv=None):
    p = argparse.ArgumentParser(description="RGB Task-RAG evaluation on Groq LLMs (EN).")
    p.add_argument("--task", default="all", choices=["all", *TASKS.keys()])
    p.add_argument("--mock", action="store_true", help="offline run with a canned client (no API key)")
    p.add_argument("--models", default=None, help="comma-separated model ids (default: all configured)")
    p.add_argument("--core", action="store_true", help="use only the 3 core models")
    p.add_argument("--limit", type=int, default=None, help="records per condition (dry runs)")
    p.add_argument("--workers", type=int, default=4, help="concurrent requests for live runs")
    p.add_argument("--run-tag", default="", help="filename tag to isolate a run")
    p.add_argument("--list-models", action="store_true", help="print the live Groq catalog and exit")
    return p.parse_args(argv)


def _select_models(args):
    if args.models:
        return get_models([s.strip() for s in args.models.split(",") if s.strip()])
    if args.core:
        return get_models(config.CORE_MODEL_IDS)
    return get_models(None)


def _write_summary(results: dict, models, args, run_tag: str) -> str:
    prefix = f"{run_tag}_" if run_tag else ""
    lines = [
        f"# RGB Task-RAG results{' (MOCK / illustrative)' if args.mock else ''}",
        "",
        f"- Generated: {_dt.datetime.now().isoformat(timespec='seconds')}",
        f"- Mode: {'OFFLINE MOCK (no API calls)' if args.mock else 'LIVE Groq API'}",
        f"- Records per condition: {args.limit if args.limit else 'all'}",
        f"- Settings: passage_num={config.PASSAGE_NUM}, temperature={config.TEMPERATURE}, seed={config.SEED}",
        "",
        "## Models",
        "",
        "| Model | Family | Tier | Reasoning |",
        "| --- | --- | --- | --- |",
    ]
    for m in models:
        lines.append(f"| {m.id} | {m.family} | {m.tier} | {'yes' if m.reasoning else 'no'} |")
    lines.append("")
    for key in ["noise", "reject", "integration", "counterfactual"]:
        if key in results:
            lines.append(results[key]["markdown"])
            lines.append("")
    doc = "\n".join(lines)
    config.ensure_dirs()
    (config.RESULTS_DIR / f"{prefix}summary.md").write_text(doc, encoding="utf-8")
    return doc


def main(argv=None) -> int:
    args = _parse_args(argv)

    if args.list_models:
        client = GroqLLM()
        data = client.clients[0].models.list().data
        print(f"Live Groq models ({client.num_keys} key(s) loaded):")
        for m in sorted(x.id for x in data):
            print(" ", m)
        return 0

    run_tag = args.run_tag or ("MOCK" if args.mock else "")
    models = _select_models(args)
    client = MockLLM() if args.mock else GroqLLM()
    if not args.mock:
        models = client.verify(models)
    if not models:
        print("No usable models. Aborting.")
        return 1

    task_keys = list(TASKS) if args.task == "all" else [args.task]
    results = {}
    for key in task_keys:
        print(f"\n=== {key} ===")
        results[key] = TASKS[key].run(
            client, models, mock=args.mock, run_tag=run_tag,
            limit=args.limit, workers=args.workers,
        )
        print(results[key]["markdown"])

    doc = _write_summary(results, models, args, run_tag)
    prefix = f"{run_tag}_" if run_tag else ""
    print(f"\nWrote tables to {config.RESULTS_DIR}/ (see {prefix}summary.md)")

    if not args.mock:  # usage is only recorded for live calls
        from . import usage
        report = usage.render(models, task_keys, run_tag, args.limit)
        (config.RESULTS_DIR / f"{prefix}usage.md").write_text(report, encoding="utf-8")
        print("\n" + report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

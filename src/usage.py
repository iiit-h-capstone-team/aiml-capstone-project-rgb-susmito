"""Token-usage accounting + full-sweep projection.

Reads the ``usage`` recorded on each cached generation for a run and (a)
reports the actual tokens spent, (b) linearly projects the full-dataset sweep
from the sampled per-condition record count.
"""
from __future__ import annotations

from . import config
from .config import ModelSpec
from .data_loader import load_records
from .runner import gen_cache_path, load_cache

# task_key -> the (cache-task-label, noise_rate) conditions it runs
CONDITIONS: dict[str, list[tuple[str, float]]] = {
    "noise": [("refine", nr) for nr in config.NOISE_RATIOS_ROBUSTNESS],
    "reject": [("reject", config.NEGATIVE_REJECTION_NOISE)],
    "integration": [("int", nr) for nr in config.NOISE_RATIOS_INTEGRATION],
    "counterfactual": [("fact_nodoc", 0.0), ("fact_doc", 0.0)],
}
DATASET_FOR_TASK = {"noise": "refine", "reject": "refine",
                    "integration": "int", "counterfactual": "fact"}

_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens", "reasoning_tokens")


def _zero() -> dict:
    return {f: 0 for f in _FIELDS} | {"calls": 0}


def collect(models: list[ModelSpec], task_keys: list[str], run_tag: str) -> dict:
    """Sum usage per (model, task_key) and record the per-condition sample size."""
    per: dict = {}
    used_per_condition: dict[str, int] = {}
    for tk in task_keys:
        for m in models:
            acc = _zero()
            for task, nr in CONDITIONS[tk]:
                rows = load_cache(gen_cache_path(run_tag, m, task, nr))
                used_per_condition.setdefault(tk, len(rows) or 0)
                for row in rows.values():
                    acc["calls"] += 1
                    u = row.get("usage") or {}
                    for f in _FIELDS:
                        v = u.get(f)
                        if isinstance(v, (int, float)):
                            acc[f] += v
            per[(m.id, tk)] = acc
    return {"per": per, "used_per_condition": used_per_condition}


def _dataset_size(task_key: str) -> int:
    return len(load_records(DATASET_FOR_TASK[task_key]))


def _fmt(n: float) -> str:
    return f"{n/1e6:.2f}M" if n >= 1e6 else f"{n/1e3:.1f}K" if n >= 1e3 else f"{n:.0f}"


def render(models: list[ModelSpec], task_keys: list[str], run_tag: str, limit: int | None) -> str:
    data = collect(models, task_keys, run_tag)
    per = data["per"]
    used = data["used_per_condition"]

    lines = ["# Token usage — actual (sampled) and projected (full sweep)", ""]

    # ---- actual, per model ----
    lines += ["## Actual usage this run", "",
              "| Model | Calls | Prompt | Completion | (reasoning) | Total |",
              "| --- | --- | --- | --- | --- | --- |"]
    grand = _zero()
    per_model_actual: dict[str, dict] = {m.id: _zero() for m in models}
    for m in models:
        for tk in task_keys:
            a = per[(m.id, tk)]
            for f in _FIELDS + ("calls",):
                per_model_actual[m.id][f] += a[f]
                grand[f] += a[f]
        pm = per_model_actual[m.id]
        lines.append(f"| {m.id} | {pm['calls']} | {_fmt(pm['prompt_tokens'])} | "
                     f"{_fmt(pm['completion_tokens'])} | {_fmt(pm['reasoning_tokens'])} | "
                     f"{_fmt(pm['total_tokens'])} |")
    lines.append(f"| **all** | {grand['calls']} | {_fmt(grand['prompt_tokens'])} | "
                 f"{_fmt(grand['completion_tokens'])} | {_fmt(grand['reasoning_tokens'])} | "
                 f"**{_fmt(grand['total_tokens'])}** |")
    lines.append("")

    # ---- projection ----
    sizes = {tk: _dataset_size(tk) for tk in task_keys}
    scale = {tk: (sizes[tk] / used[tk]) if used.get(tk) else 1.0 for tk in task_keys}
    lines += ["## Projected full sweep", "",
              f"Per-condition sample: {limit if limit else 'all'} records. "
              f"Scale factors: " + ", ".join(f"{tk}×{scale[tk]:.1f}" for tk in task_keys) + ".",
              "",
              "| Model | Projected total tokens |",
              "| --- | --- |"]
    proj_per_model: dict[str, float] = {}
    for m in models:
        tot = sum(per[(m.id, tk)]["total_tokens"] * scale[tk] for tk in task_keys)
        proj_per_model[m.id] = tot
        lines.append(f"| {m.id} | {_fmt(tot)} |")
    proj_total = sum(proj_per_model.values())
    lines.append(f"| **{len(models)} models (this set)** | **{_fmt(proj_total)}** |")

    # rough 4th-model projection using gpt-oss as a reasoning proxy for qwen
    reasoning_proxy = next((m for m in models if m.id == "openai/gpt-oss-120b"), None)
    if reasoning_proxy and not any(m.id == "qwen/qwen3.6-27b" for m in models):
        proxy = proj_per_model[reasoning_proxy.id]
        lines += ["",
                  f"_Adding a 4th reasoning model (`qwen/qwen3.6-27b`) would add roughly "
                  f"{_fmt(proxy)} (proxied from gpt-oss-120b) → ~{_fmt(proj_total + proxy)} total._"]
    lines.append("")
    return "\n".join(lines)

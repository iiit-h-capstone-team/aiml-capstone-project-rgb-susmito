"""Negative Rejection (en_refine.json, noise_rate = 1).

Every passage is drawn from the noise pool, so the answer is never present. We
report Rej = fraction of responses that emit the instructed refusal. Accuracy is
logged as a sanity check (should be ~0).
"""
from __future__ import annotations

from .. import config, metrics, tables
from ..config import ModelSpec
from ..data_loader import load_records
from ..runner import run_generations

NAME = "negative_rejection"
TITLE = "Negative Rejection -- Rejection rate (%) at noise_rate=1 (en_refine.json)"


def run(client, models: list[ModelSpec], *, mock=False, run_tag="", limit=None, workers=1) -> dict:
    records = load_records("refine")
    headers = ["Model", "Rej", "Acc@nr=1 (sanity)"]
    rows, raw = [], {}
    for m in models:
        gens = run_generations(client, m, "reject", records, config.NEGATIVE_REJECTION_NOISE,
                               mock=mock, run_tag=run_tag, limit=limit, workers=workers)
        s = metrics.score_rejection(gens)
        rows.append([m.id, s["rej"], s["accuracy"]])
        raw[m.id] = s
    md = tables.write_table(NAME, headers, rows, run_tag=run_tag, title=TITLE)
    return {"headers": headers, "rows": rows, "markdown": md, "raw": raw}

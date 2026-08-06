"""Noise Robustness (en_refine.json).

Accuracy as the noise ratio rises across {0, 0.2, 0.4, 0.6, 0.8}. Accuracy
should generally *decrease* with more noise (plan section 12 monotonicity check).
"""
from __future__ import annotations

from .. import config, metrics, tables
from ..config import ModelSpec
from ..data_loader import load_records
from ..runner import run_generations

NAME = "noise_robustness"
TITLE = "Noise Robustness -- Accuracy (%) by noise ratio (en_refine.json)"


def run(client, models: list[ModelSpec], *, mock=False, run_tag="", limit=None, workers=1) -> dict:
    records = load_records("refine")
    ratios = config.NOISE_RATIOS_ROBUSTNESS
    headers = ["Model"] + [str(r) for r in ratios]
    rows, raw = [], {}
    for m in models:
        row = [m.id]
        raw[m.id] = {}
        for nr in ratios:
            gens = run_generations(client, m, "refine", records, nr,
                                   mock=mock, run_tag=run_tag, limit=limit, workers=workers)
            acc = metrics.score_accuracy(gens)["accuracy"]
            row.append(acc)
            raw[m.id][nr] = acc
        rows.append(row)
    md = tables.write_table(NAME, headers, rows, run_tag=run_tag, title=TITLE)
    return {"headers": headers, "rows": rows, "markdown": md, "raw": raw}

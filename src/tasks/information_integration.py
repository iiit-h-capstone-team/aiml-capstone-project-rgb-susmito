"""Information Integration (en_int.json).

Multi-part questions: a response is correct only if *every* sub-answer appears
(the AND convention in metrics.answer_labels/is_hit). Accuracy is swept over
noise ratios {0, 0.2, 0.4}.
"""
from __future__ import annotations

from .. import config, metrics, tables
from ..config import ModelSpec
from ..data_loader import load_records
from ..runner import run_generations

NAME = "information_integration"
TITLE = "Information Integration -- Accuracy (%) by noise ratio (en_int.json)"


def run(client, models: list[ModelSpec], *, mock=False, run_tag="", limit=None, workers=1) -> dict:
    records = load_records("int")
    ratios = config.NOISE_RATIOS_INTEGRATION
    headers = ["Model"] + [str(r) for r in ratios]
    rows, raw = [], {}
    for m in models:
        row = [m.id]
        raw[m.id] = {}
        for nr in ratios:
            gens = run_generations(client, m, "int", records, nr,
                                   mock=mock, run_tag=run_tag, limit=limit, workers=workers)
            acc = metrics.score_accuracy(gens)["accuracy"]
            row.append(acc)
            raw[m.id][nr] = acc
        rows.append(row)
    md = tables.write_table(NAME, headers, rows, run_tag=run_tag, title=TITLE)
    return {"headers": headers, "rows": rows, "markdown": md, "raw": raw}

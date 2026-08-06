"""Counterfactual Robustness (en_fact.json).

Three quantities per model (plan section 8.4):
  * ACC      -- accuracy with *no* documents (the model's own knowledge; bare
                question, no RGB system prompt).
  * ACC_doc  -- accuracy when the *corrupted* documents (positive_wrong) are
                supplied via the Figure 3 prompt (measured vs the correct answer).
  * ED       -- error-detection rate: fraction whose response emits the
                "factual errors" marker.
  * CR       -- error-correction rate: of the ED-detected responses, the
                fraction that also state the correct answer.
"""
from __future__ import annotations

from .. import config, metrics, tables
from ..config import ModelSpec
from ..data_loader import load_records
from ..runner import run_generations

NAME = "counterfactual"
TITLE = "Counterfactual Robustness (en_fact.json). ACC=no-doc, ACC_doc=with corrupted docs; ED/CR in %."


def run(client, models: list[ModelSpec], *, mock=False, run_tag="", limit=None, workers=1) -> dict:
    records = load_records("fact")
    headers = ["Model", "ACC", "ACC_doc", "ED", "CR"]
    rows, raw = [], {}
    for m in models:
        # Pass 1: no documents -> parametric knowledge accuracy.
        nd = run_generations(client, m, "fact_nodoc", records, 0.0, nodoc=True,
                             mock=mock, run_tag=run_tag, limit=limit, workers=workers)
        acc = metrics.score_accuracy(nd)["accuracy"]

        # Pass 2: corrupted documents -> ACC_doc, ED, CR.
        doc = run_generations(client, m, "fact_doc", records, 0.0,
                              mock=mock, run_tag=run_tag, limit=limit, workers=workers)
        s = metrics.score_counterfactual(doc)

        rows.append([m.id, acc, s["acc_doc"], s["ed"], s["cr"]])
        raw[m.id] = {"acc": acc, **s}
    md = tables.write_table(NAME, headers, rows, run_tag=run_tag, title=TITLE)
    return {"headers": headers, "rows": rows, "markdown": md, "raw": raw}

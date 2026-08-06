"""Load the English RGB testbeds into a uniform ``Record`` shape.

Actual schemas (verified by inspecting the downloaded files):

``en_refine.json`` (300 records) -- noise robustness + negative rejection::
    id: int
    query: str
    answer: list            # list of answer "groups"; each group is either a
                            #   list[str] of accepted surface forms, or a bare
                            #   str. Usually length 1, occasionally multi-part.
    positive: list[str]     # answer-bearing docs
    negative: list[str]     # relevant-but-answerless noise docs

``en_int.json`` (100 records) -- information integration::
    id, query
    answer: list            # one element per sub-question (list[str] or str)
    asnwer1, answer2: ...    # per-subanswer duplicates (note the typo in the
                            #   source); IGNORED -- we use the top-level answer.
    positive: list[list[str]]  # docs grouped per sub-question
    negative: list[str]

``en_fact.json`` (100 records) -- counterfactual robustness::
    id, query
    answer: str | list      # the *correct* answer (str, or [[variants]])
    fakeanswer: str         # the counterfactual answer the corrupted docs assert
    positive_wrong: list[str]  # docs edited to contain the factual error
    positive: list[str]        # the original correct docs
    negative: list[str]
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from . import config


@dataclass
class Record:
    id: int
    query: str
    answer: object                      # raw RGB answer field (str | list)
    positive: list                      # list[str] (refine/fact) | list[list[str]] (int)
    negative: list[str]
    task_type: str                      # "refine" | "int" | "fact"
    positive_wrong: list[str] | None = None   # fact only: the corrupted docs
    fakeanswer: str | None = None             # fact only: the wrong answer

    @property
    def answer_groups(self) -> list[list[str]]:
        """Normalize ``answer`` to a list of variant-groups (list[list[str]]).

        Mirrors RGB's ``checkanswer`` view of the gold answer: a bare string
        becomes a single-variant group; a list element that is itself a list is
        a group of accepted surface forms; a list element that is a string is a
        one-variant group. A hit requires *every* group to be matched.
        """
        ans = self.answer
        if not isinstance(ans, list):
            ans = [ans]
        groups: list[list[str]] = []
        for elem in ans:
            groups.append(list(elem) if isinstance(elem, list) else [elem])
        return groups

    @property
    def n_subanswers(self) -> int:
        return len(self.answer_groups)


def load_jsonl(path: str | Path) -> list[dict]:
    path = Path(path)
    records: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


_REQUIRED = {
    "refine": ("query", "answer", "positive", "negative"),
    "int": ("query", "answer", "positive", "negative"),
    "fact": ("query", "answer", "positive", "negative", "positive_wrong", "fakeanswer"),
}


def load_records(task_key: str) -> list[Record]:
    """Load and normalize one testbed. ``task_key`` in {"refine","int","fact"}."""
    if task_key not in config.DATASET_FILES:
        raise ValueError(f"unknown task_key {task_key!r}")
    path = config.data_path(task_key)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python -m src.download_data` first."
        )
    raw = load_jsonl(path)
    out: list[Record] = []
    for i, r in enumerate(raw):
        missing = [k for k in _REQUIRED[task_key] if k not in r]
        if missing:
            raise KeyError(f"{path.name} record {i} missing keys {missing}")
        out.append(
            Record(
                id=r.get("id", i),
                query=r["query"],
                answer=r["answer"],
                negative=r["negative"],
                positive=r["positive"],
                task_type=task_key,
                positive_wrong=r.get("positive_wrong"),
                fakeanswer=r.get("fakeanswer"),
            )
        )
    return out

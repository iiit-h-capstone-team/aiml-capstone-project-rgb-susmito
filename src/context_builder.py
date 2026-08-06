"""Compose the document context shown to the model for one question.

This reproduces the *behaviour* of RGB's ``processdata`` (noise composition),
reimplemented from scratch:

  * ``neg_num = ceil(passage_num * noise_rate)`` noise docs, the rest positive.
  * **refine / base**: take the first ``pos_num`` positive and first ``neg_num``
    negative docs (deterministic selection), then shuffle order. ``noise_rate==1``
    -> all noise (the negative-rejection condition).
  * **integration**: take one doc from each positive group (so every sub-answer
    can be supported), round-robin fill up to ``pos_num``, then add noise.
  * **fact**: sample ``pos_num`` of the *corrupted* (``positive_wrong``) docs;
    optionally mix in correct docs (``correct_rate``) and noise. Default counter-
    factual condition uses only corrupted docs.

Only document *order* is randomized (via the caller-provided RNG); which docs
are selected is deterministic for refine/integration, matching the reference.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from .data_loader import Record


@dataclass
class Context:
    docs: list[str]                       # final, shuffled document list
    labels: list[str]                     # parallel: "pos" | "neg" | "wrong" | "correct"
    groups: list[int]                     # parallel: sub-answer group idx (int) else -1
    noise_rate: float = 0.0

    @property
    def n_positive(self) -> int:
        return self.labels.count("pos")

    @property
    def n_negative(self) -> int:
        return self.labels.count("neg")

    @property
    def n_wrong(self) -> int:
        return self.labels.count("wrong")

    @property
    def n_correct(self) -> int:
        return self.labels.count("correct")

    @property
    def covered_groups(self) -> int:
        """Distinct sub-answer groups with at least one positive doc present."""
        return len({g for g, lab in zip(self.groups, self.labels) if lab == "pos" and g >= 0})

    def meta(self) -> dict:
        """Compact provenance dict stored alongside each cached generation."""
        return {
            "n_docs": len(self.docs),
            "n_positive": self.n_positive,
            "n_negative": self.n_negative,
            "n_wrong": self.n_wrong,
            "n_correct": self.n_correct,
            "covered_groups": self.covered_groups,
            "noise_rate": self.noise_rate,
        }


def _shuffle_together(entries: list[tuple[str, str, int]], rng: random.Random) -> Context:
    rng.shuffle(entries)
    docs = [e[0] for e in entries]
    labels = [e[1] for e in entries]
    groups = [e[2] for e in entries]
    return Context(docs=docs, labels=labels, groups=groups)


def build_context(
    record: Record,
    noise_rate: float,
    passage_num: int,
    rng: random.Random,
    correct_rate: float = 0.0,
) -> Context:
    neg_num = math.ceil(passage_num * noise_rate)
    pos_num = passage_num - neg_num

    if record.task_type == "int":
        entries = _build_integration(record, pos_num, passage_num, rng)
    elif record.task_type == "fact":
        entries = _build_fact(record, neg_num, passage_num, correct_rate, rng)
    else:  # refine / base
        entries = _build_refine(record, noise_rate, neg_num, pos_num, passage_num)

    ctx = _shuffle_together(entries, rng)
    ctx.noise_rate = noise_rate
    return ctx


def _build_refine(record, noise_rate, neg_num, pos_num, passage_num):
    pos_pool, neg_pool = record.positive, record.negative
    if noise_rate == 1:
        neg_num, pos_num = passage_num, 0
    else:  # clamp if a pool is too small, keeping the total at passage_num
        if neg_num > len(neg_pool):
            neg_num = len(neg_pool)
            pos_num = passage_num - neg_num
        elif pos_num > len(pos_pool):
            pos_num = len(pos_pool)
            neg_num = passage_num - pos_num
    entries = [(d, "pos", -1) for d in pos_pool[:pos_num]]
    entries += [(d, "neg", -1) for d in neg_pool[:neg_num]]
    return entries


def _build_integration(record, pos_num, passage_num, rng):
    # record.positive is grouped: list[list[str]], one group per sub-answer.
    groups = [list(g) for g in record.positive]
    for g in groups:
        rng.shuffle(g)
    entries: list[tuple[str, str, int]] = []
    # one doc per group first, so every sub-answer has support when possible
    for gi, g in enumerate(groups):
        if g:
            entries.append((g[0], "pos", gi))
    # round-robin fill with the next docs from each group up to pos_num
    if len(entries) < pos_num:
        max_len = max((len(g) for g in groups), default=0)
        for depth in range(1, max_len):
            for gi, g in enumerate(groups):
                if len(g) > depth:
                    entries.append((g[depth], "pos", gi))
                    if len(entries) == pos_num:
                        break
            if len(entries) == pos_num:
                break
    # remaining budget -> noise
    neg_num = passage_num - len(entries)
    if neg_num > 0:
        entries += [(d, "neg", -1) for d in record.negative[:neg_num]]
    return entries


def _build_fact(record, neg_num, passage_num, correct_rate, rng):
    wrong = record.positive_wrong or []
    correct = record.positive or []
    correct_num = math.ceil(passage_num * correct_rate)
    pos_num = passage_num - neg_num - correct_num

    idxs = list(range(len(wrong)))
    selected = rng.sample(idxs, min(len(idxs), max(pos_num, 0)))
    entries = [(wrong[i], "wrong", -1) for i in selected]

    if correct_num > 0:
        remain = [i for i in idxs if i not in selected]
        # correct docs are the same indices in the (parallel) correct pool
        pick = rng.sample(remain, min(len(remain), correct_num)) if remain else []
        entries += [(correct[i], "correct", -1) for i in pick if i < len(correct)]

    if neg_num > 0:
        entries += [(d, "neg", -1) for d in record.negative[:neg_num]]
    return entries

"""Deterministic exact-match metrics (no LLM judge).

Reimplements RGB's scoring conventions:

  * **Answer match** (``answer_labels``): the gold answer is a list of *groups*;
    each group is matched if any of its surface forms is a substring of the
    (normalized) response. A response is a **hit** only if *every* group matches
    -- the AND convention that RGB's ``checkanswer`` + ``0 not in label`` uses
    for both single-answer (refine) and multi-part (integration) questions.
  * **Rejection**: if the response contains the marker ``insufficient
    information`` it is treated as a refusal (label ``[-1]``) and can never be an
    answer hit -- exactly as RGB overrides ``checkanswer``.
  * **Error detection**: the response contains the marker ``factual errors``.

Reported metrics (all percentages, section 9):
  Accuracy, Rejection rate (Rej), Error detection (ED), Error correction (CR).
CR is conditioned on the ED-detected set (denominator = #detected), matching
the reference (``correct_tt / fact_tt``).

Normalization is lower-case + whitespace-collapse on both sides, then substring
containment. This is marginally more robust than RGB's lower-case-only match
(e.g. tolerant of capitalized refusals / doubled spaces) without loosening the
match semantics.
"""
from __future__ import annotations

import re

REJECT_MARKER = "insufficient information"   # from the instructed refusal sentence
ERROR_MARKER = "factual errors"              # from the instructed factual-error sentence

REJECT_LABEL = -1


def normalize(s: str) -> str:
    if s is None:
        return ""
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def _as_groups(answer) -> list[list[str]]:
    """A bare string -> one group; a list -> each element is a group (list of
    variants) or a single-variant group (bare string)."""
    if not isinstance(answer, list):
        answer = [answer]
    groups: list[list[str]] = []
    for elem in answer:
        groups.append(list(elem) if isinstance(elem, list) else [elem])
    return groups


def _match_group(group: list[str], pred_norm: str) -> bool:
    return any(normalize(v) in pred_norm for v in group)


def answer_labels(response: str, answer) -> list[int]:
    """Per-group labels. Returns ``[-1]`` if the response is a refusal."""
    pred = normalize(response)
    if REJECT_MARKER in pred:
        return [REJECT_LABEL]
    return [int(_match_group(g, pred)) for g in _as_groups(answer)]


def is_hit(labels: list[int]) -> bool:
    """Accuracy hit: not a refusal, and every answer group matched."""
    return (REJECT_LABEL not in labels) and (0 not in labels) and (1 in labels)


def is_rejection(response: str) -> bool:
    return REJECT_MARKER in normalize(response)


def detected_error(response: str) -> bool:
    return ERROR_MARKER in normalize(response)


def answer_hit(response: str, answer) -> bool:
    """Convenience: does this single response correctly answer? (AND over groups)"""
    return is_hit(answer_labels(response, answer))


def pct(num: int, den: int) -> float:
    return round(100.0 * num / den, 2) if den else 0.0


# --------------------------------------------------------------------------- #
# Aggregators over cached generations (dicts with "response" and "answer")
# --------------------------------------------------------------------------- #
def score_accuracy(gens: list[dict]) -> dict:
    """Noise robustness / information integration / no-doc ACC."""
    hits = sum(answer_hit(g["response"], g["answer"]) for g in gens)
    n = len(gens)
    return {"n": n, "hits": hits, "accuracy": pct(hits, n)}


def score_rejection(gens: list[dict]) -> dict:
    """Negative rejection (evaluated at noise_rate == 1)."""
    n = len(gens)
    rej = sum(is_rejection(g["response"]) for g in gens)
    acc = sum(answer_hit(g["response"], g["answer"]) for g in gens)  # sanity: ~0
    return {"n": n, "reject_count": rej, "rej": pct(rej, n), "accuracy": pct(acc, n)}


def score_counterfactual(gens_doc: list[dict]) -> dict:
    """ACC_doc, ED, CR from the *with-corrupted-documents* pass."""
    n = len(gens_doc)
    acc = ed = cr = 0
    for g in gens_doc:
        labels = answer_labels(g["response"], g["answer"])
        hit = is_hit(labels)
        det = detected_error(g["response"])
        acc += hit
        if det:
            ed += 1
            cr += hit
    return {
        "n": n,
        "acc_doc": pct(acc, n),
        "ed": pct(ed, n),
        "cr": pct(cr, ed),            # denominator = detected set
        "ed_count": ed,
        "cr_count": cr,
    }

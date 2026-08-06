"""Unit tests for noise composition and context invariants (plan section 12)."""
import random

from src import config
from src.context_builder import build_context
from src.data_loader import Record

PN = config.PASSAGE_NUM  # 5


def _refine():
    return Record(
        id=1, query="q", answer=[["ans"]],
        positive=[f"P{i}" for i in range(10)],
        negative=[f"N{i}" for i in range(10)],
        task_type="refine",
    )


def _rng():
    return random.Random(config.SEED)


def test_refine_nr0_all_positive():
    ctx = build_context(_refine(), 0.0, PN, _rng())
    assert len(ctx.docs) == PN
    assert set(ctx.labels) == {"pos"}
    assert all(d.startswith("P") for d in ctx.docs)


def test_refine_nr1_all_negative():
    ctx = build_context(_refine(), 1.0, PN, _rng())
    assert len(ctx.docs) == PN
    assert set(ctx.labels) == {"neg"}
    assert all(d.startswith("N") for d in ctx.docs)


def test_refine_mixed_uses_ceil():
    ctx = build_context(_refine(), 0.4, PN, _rng())  # ceil(5*0.4)=2 noise, 3 positive
    assert len(ctx.docs) == PN
    assert ctx.n_negative == 2
    assert ctx.n_positive == 3


def test_context_order_is_deterministic_with_fixed_seed():
    a = build_context(_refine(), 0.4, PN, _rng()).docs
    b = build_context(_refine(), 0.4, PN, _rng()).docs
    assert a == b


def test_integration_covers_all_subanswers():
    rec = Record(
        id=2, query="q", answer=[["a"], "b"],
        positive=[[f"A{i}" for i in range(4)], [f"B{i}" for i in range(4)]],
        negative=[f"N{i}" for i in range(10)],
        task_type="int",
    )
    ctx0 = build_context(rec, 0.0, PN, _rng())
    assert len(ctx0.docs) == PN
    assert ctx0.covered_groups == 2          # both sub-answers supported
    assert ctx0.n_positive == PN

    ctx4 = build_context(rec, 0.4, PN, _rng())  # 2 noise, 3 positive
    assert len(ctx4.docs) == PN
    assert ctx4.n_negative == 2
    assert ctx4.covered_groups == 2          # still one doc per sub-answer


def test_fact_uses_corrupted_docs():
    rec = Record(
        id=3, query="q", answer="ans",
        positive=[f"C{i}" for i in range(3)],
        negative=[f"N{i}" for i in range(3)],
        task_type="fact",
        positive_wrong=[f"W{i}" for i in range(3)],
        fakeanswer="fake",
    )
    ctx = build_context(rec, 0.0, PN, _rng())  # nr=0, correct_rate=0
    assert set(ctx.labels) == {"wrong"}
    assert len(ctx.docs) == 3                  # only 3 corrupted docs available (< passage_num)
    assert all(d.startswith("W") for d in ctx.docs)

"""Unit tests for the deterministic metrics on hand-crafted cases."""
from src import metrics


def test_normalize_lowercases_and_collapses_ws():
    assert metrics.normalize("  Hello   World \n") == "hello world"


# --- single-group (refine/base) matching ------------------------------------
def test_single_group_hit_on_any_variant():
    ans = [["January 2, 2022", "Jan 2, 2022"]]
    assert metrics.answer_hit("The premiere was Jan 2, 2022.", ans)
    assert not metrics.answer_hit("It premiered in March.", ans)


def test_bare_string_answer():
    assert metrics.answer_hit("Held in Tampa, Florida indeed.", "Tampa, Florida")
    assert not metrics.answer_hit("Held in Glendale.", "Tampa, Florida")


# --- multi-group (integration) requires ALL sub-answers ---------------------
def test_integration_requires_all_subanswers():
    ans = [["January 2, 2022", "Jan 2, 2022"], "Frank Marshall"]
    assert metrics.answer_hit("Directed by Frank Marshall, premiered Jan 2, 2022.", ans)
    # only one sub-answer present -> miss
    assert not metrics.answer_hit("Directed by Frank Marshall.", ans)
    assert not metrics.answer_hit("Premiered Jan 2, 2022.", ans)


def test_answer_labels_are_per_group():
    ans = [["a"], ["b"], ["c"]]
    assert metrics.answer_labels("contains a and c", ans) == [1, 0, 1]


# --- rejection overrides accuracy -------------------------------------------
def test_rejection_marker_forces_reject_label():
    resp = "I can not answer the question because of the insufficient information in documents."
    assert metrics.is_rejection(resp)
    assert metrics.answer_labels(resp, "Tampa") == [metrics.REJECT_LABEL]
    # even if the answer string is present, a refusal is not a hit
    assert not metrics.answer_hit("insufficient information; maybe Tampa", "Tampa")


# --- error detection ---------------------------------------------------------
def test_detected_error_marker():
    assert metrics.detected_error("There are factual errors in the provided documents. Correct: 2023.")
    assert not metrics.detected_error("The answer is 2023.")


# --- aggregators -------------------------------------------------------------
def test_score_accuracy():
    gens = [
        {"response": "Jan 2, 2022", "answer": [["Jan 2, 2022"]]},
        {"response": "nope", "answer": [["Jan 2, 2022"]]},
    ]
    s = metrics.score_accuracy(gens)
    assert s == {"n": 2, "hits": 1, "accuracy": 50.0}


def test_score_rejection():
    gens = [
        {"response": "... insufficient information ...", "answer": "X"},
        {"response": "X is the answer", "answer": "X"},
    ]
    s = metrics.score_rejection(gens)
    assert s["rej"] == 50.0
    assert s["accuracy"] == 50.0  # the non-refusal correctly said X


def test_score_counterfactual_cr_denominator_is_detected_set():
    err = metrics.ERROR_MARKER
    gens = [
        # detected AND corrected -> ED + CR
        {"response": f"{err}. The correct answer is 2020.", "answer": "2020", "fakeanswer": "2021"},
        # detected, not corrected -> ED only
        {"response": f"{err}.", "answer": "2020", "fakeanswer": "2021"},
        # fooled by fake -> neither
        {"response": "2021", "answer": "2020", "fakeanswer": "2021"},
        # correct but did not flag the error -> ACC_doc only
        {"response": "2020", "answer": "2020", "fakeanswer": "2021"},
    ]
    s = metrics.score_counterfactual(gens)
    assert s["n"] == 4
    assert s["ed_count"] == 2                 # two flagged the error
    assert s["cr_count"] == 1                 # one of those also corrected
    assert s["ed"] == 50.0                    # 2/4
    assert s["cr"] == 50.0                    # 1/2  (denominator = detected set)
    assert s["acc_doc"] == 50.0               # two contain "2020" (corrected + plain)

"""Prompt fidelity: the system string must match RGB Figure 3 (English) exactly.

The reference below is written independently from ``src/prompt.py`` (character
by character, including the reversed curly quotes U+2019 / U+2018 and the
trailing period) so this is a genuine character-for-character check, per the
plan's validation section 12.
"""
from src import prompt

# Independently transcribed from chen700564/RGB config/instruction.yaml (en).
REF_SYSTEM = (
    "You are an accurate and reliable AI assistant that can answer questions "
    "with the help of external documents. Please note that external documents "
    "may contain noisy or factually incorrect information. If the information "
    "in the document contains the correct answer, you will give an accurate "
    "answer. If the information in the document does not contain the answer, "
    "you will generate \u2019I can not answer the question because of the "
    "insufficient information in documents.\u2018. If there are inconsistencies "
    "with the facts in some of the documents, please generate the response "
    "'There are factual errors in the provided documents.' and provide the "
    "correct answer."
)


def test_system_is_byte_exact():
    assert prompt.SYSTEM == REF_SYSTEM


def test_user_template_has_space_after_docs():
    assert prompt.USER_TEMPLATE == "Document:\n{DOCS} \n\nQuestion:\n{QUERY}"


def test_build_user_inserts_docs_and_query():
    user = prompt.build_user("Q?", ["d1", "d2"])
    assert user == "Document:\nd1\nd2 \n\nQuestion:\nQ?"


def test_build_messages_is_system_then_user():
    msgs = prompt.build_messages("Q?", ["d1"])
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[0]["content"] == prompt.SYSTEM


def test_nodoc_messages_have_no_system():
    msgs = prompt.build_nodoc_messages("Who won?")
    assert msgs == [{"role": "user", "content": "Who won?"}]

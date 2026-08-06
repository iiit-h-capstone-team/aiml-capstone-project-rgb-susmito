r"""Prompt assembly.

The system + user instruction reproduce the RGB paper's Figure 3 (English)
*verbatim*. We use the exact string shipped in the reference repo's
``config/instruction.yaml`` (``chen700564/RGB``) so that our runs are directly
comparable to the paper's numbers.

Fidelity notes (why this differs slightly from the plan's transcription in
its section 7.4):
  * The instructed rejection sentence is wrapped in reversed curly quotes
    ``\u2019 ... \u2018`` with a trailing period, exactly as in the source
    ``instruction.yaml``. We keep this byte-for-byte rather than "cleaning" it
    to straight quotes, to preserve reproducibility.
  * The user template has a single space after ``{DOCS}`` (``{DOCS} \n\n``),
    again matching the source.

``tests/test_prompt.py`` asserts this string against an independently written
reference, giving the character-for-character check the plan calls for
(section 12, "Prompt fidelity").
"""
from __future__ import annotations

# --- Canonical RGB Figure 3 (English), byte-exact -------------------------------
SYSTEM: str = (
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

# Note the deliberate trailing space after ``{DOCS}`` (matches instruction.yaml).
USER_TEMPLATE: str = "Document:\n{DOCS} \n\nQuestion:\n{QUERY}"

# The two sentences the model is instructed to emit. Kept here as the canonical
# reference; ``metrics.py`` matches on the lowercased marker substrings below.
REJECT_SENTENCE: str = (
    "I can not answer the question because of the insufficient information in "
    "documents."
)
ERROR_SENTENCE: str = "There are factual errors in the provided documents."


def join_docs(docs: list[str]) -> str:
    """Concatenate documents the way RGB does: newline-separated, in order."""
    return "\n".join(docs)


def build_user(query: str, docs: list[str]) -> str:
    """Render the Figure 3 user message for a (query, docs) pair."""
    return USER_TEMPLATE.format(DOCS=join_docs(docs), QUERY=query)


def build_messages(query: str, docs: list[str]) -> list[dict[str, str]]:
    """Two-message chat payload (system + user) used for every task that
    supplies documents (noise robustness, negative rejection, information
    integration, and the counterfactual *with-documents* pass)."""
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": build_user(query, docs)},
    ]


def build_nodoc_messages(query: str) -> list[dict[str, str]]:
    """Bare-question payload for the counterfactual ACC pass (section 8.4,
    pass 1). No documents and no RGB system instruction -- this measures the
    model's own parametric knowledge, so the document-oriented system prompt
    would be misleading here (plan section 13, "Counterfactual ACC needs a
    no-document prompt")."""
    return [{"role": "user", "content": query}]

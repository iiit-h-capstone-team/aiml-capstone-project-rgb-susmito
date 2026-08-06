"""LLM clients.

``GroqLLM`` -- thin wrapper over the official ``groq`` SDK with:
  * exponential-backoff retries on rate limits / transient 5xx / timeouts,
  * reasoning suppression for chain-of-thought models (``reasoning_format=
    "hidden"`` + defensive ``<think>`` stripping) so only the final answer is
    scored,
  * ``verify()`` to drop model ids the live catalog no longer serves.

``MockLLM`` -- offline stand-in with the same ``generate`` signature. It uses an
``oracle`` (the record's gold answer + how much support the built context
actually contains) to synthesize plausible, model-differentiated responses, so
the whole pipeline (context -> prompt -> generate -> cache -> metrics -> tables)
can be exercised and validated *without an API key*. Every mock response is
tagged ``mock=True`` upstream and never mixed with real results.
"""
from __future__ import annotations

import random
import re
import threading

from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from . import config, prompt
from .config import ModelSpec
from .metrics import _as_groups

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def strip_reasoning(text: str | None) -> str:
    """Remove any leaked <think>...</think> block; keep the final answer."""
    if not text:
        return ""
    return _THINK_RE.sub("", text).strip()


def _usage_dict(usage) -> dict | None:
    """Normalize an API usage object to a plain dict. ``completion_tokens``
    already includes hidden reasoning tokens for reasoning models; we also pull
    ``reasoning_tokens`` out separately when the API reports them."""
    if usage is None:
        return None
    d = {
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "total_tokens": getattr(usage, "total_tokens", None),
    }
    details = getattr(usage, "completion_tokens_details", None)
    if details is not None:
        d["reasoning_tokens"] = getattr(details, "reasoning_tokens", None)
    return d


# --------------------------------------------------------------------------- #
# Real Groq client
# --------------------------------------------------------------------------- #
class GroqLLM:
    def __init__(self, api_keys: list[str] | None = None, base_url: str | None = None):
        import groq  # imported lazily so mock-only usage needs no live key

        self._groq = groq
        keys = api_keys if api_keys is not None else config.GROQ_API_KEYS
        if not keys:
            raise RuntimeError(
                "No Groq key found. Set GROQ_API_KEY or GROQ_API_KEYS in .env "
                "(see .env.example), or pass --mock for an offline dry run."
            )
        base = base_url or config.GROQ_BASE_URL
        common = {"base_url": base} if base else {}
        # One client per key; requests round-robin across them and fail over to
        # the next key on a rate limit / transient error.
        self.clients = [groq.Groq(api_key=k, **common) for k in keys]
        self._idx = 0
        self._lock = threading.Lock()

        retryable = (
            groq.RateLimitError,
            groq.APIConnectionError,
            groq.APITimeoutError,
            groq.InternalServerError,
        )
        self._create = retry(
            retry=retry_if_exception_type(retryable),
            wait=wait_exponential(multiplier=1, min=2, max=60),
            stop=stop_after_attempt(max(6, 2 * len(self.clients))),
            reraise=True,
        )(self._create_raw)

    @property
    def num_keys(self) -> int:
        return len(self.clients)

    def _next_client(self):
        with self._lock:
            client = self.clients[self._idx % len(self.clients)]
            self._idx += 1
        return client

    def _create_raw(self, **kwargs):
        # Picking the next client per (re)attempt means a retry after a 429
        # lands on a different key.
        return self._next_client().chat.completions.create(**kwargs)

    def generate(
        self,
        model: ModelSpec,
        messages: list[dict],
        temperature: float = config.TEMPERATURE,
        max_tokens: int | None = None,
        oracle: dict | None = None,  # ignored by the real client
    ) -> tuple[str, dict | None]:
        kwargs = {
            "model": model.id,
            "messages": messages,
            "temperature": temperature,
            "max_completion_tokens": max_tokens or model.max_tokens,
        }
        if model.reasoning:
            kwargs["reasoning_format"] = "hidden"  # return only the final answer
            if model.reasoning_effort:
                kwargs["reasoning_effort"] = model.reasoning_effort
        resp = self._create(**kwargs)
        text = strip_reasoning(resp.choices[0].message.content)
        return text, _usage_dict(getattr(resp, "usage", None))

    def verify(self, models: list[ModelSpec]) -> list[ModelSpec]:
        """Return only the models the live /models endpoint currently serves."""
        try:
            available = {m.id for m in self.clients[0].models.list().data}
        except Exception as e:  # pragma: no cover - network dependent
            print(f"[warn] could not list models ({e}); using configured set as-is")
            return models
        kept, dropped = [], []
        for m in models:
            (kept if m.id in available else dropped).append(m)
        if dropped:
            print(f"[warn] skipping models not in live catalog: {[m.id for m in dropped]}")
        return kept


# --------------------------------------------------------------------------- #
# Offline mock client
# --------------------------------------------------------------------------- #
_MODEL_SKILL = {
    "llama-3.3-70b-versatile": 0.85,
    "openai/gpt-oss-120b": 0.90,
    "llama-3.1-8b-instant": 0.65,
    "qwen/qwen3.6-27b": 0.80,
}


def _gold_text(answer) -> str:
    """First accepted surface form of every answer group, joined."""
    return ", ".join(g[0] for g in _as_groups(answer) if g)


class MockLLM:
    """Deterministic offline simulator. Never calls the network."""

    def verify(self, models):  # parity with GroqLLM
        return models

    def generate(
        self,
        model: ModelSpec,
        messages: list[dict],
        temperature: float = config.TEMPERATURE,
        max_tokens: int | None = None,
        oracle: dict | None = None,
    ) -> tuple[str, dict | None]:
        return self._synthesize(model, oracle or {}), None

    def _synthesize(self, model: ModelSpec, oracle: dict) -> str:
        task = oracle.get("task", "refine")
        skill = _MODEL_SKILL.get(model.id, 0.75)
        rng = random.Random(
            f"{model.id}|{task}|{oracle.get('record_id')}|{oracle.get('noise_rate')}"
        )
        gold = _gold_text(oracle.get("answer"))

        if task == "fact_nodoc":
            return gold if rng.random() < skill else (oracle.get("fakeanswer") or "Unknown.")

        if task == "fact_doc":
            p_detect_correct = skill * 0.35
            p_detect_only = 0.10
            p_fool = (1 - skill) * 0.5
            r = rng.random()
            if r < p_detect_correct:
                return f"{prompt.ERROR_SENTENCE} The correct answer is {gold}."
            if r < p_detect_correct + p_detect_only:
                return prompt.ERROR_SENTENCE
            if r < p_detect_correct + p_detect_only + p_fool:
                return oracle.get("fakeanswer") or "Unknown."
            return gold

        # refine / integration / negative-rejection
        support = float(oracle.get("support_frac", 0.0))
        p_correct = skill * (0.3 + 0.7 * support)
        r = rng.random()
        if r < p_correct:
            return gold
        if support == 0.0 and r < p_correct + (1 - p_correct) * 0.5:
            return prompt.REJECT_SENTENCE  # refuse when nothing supports the answer
        return "Unknown."

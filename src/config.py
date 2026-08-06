"""Central configuration: models, sweep settings, paths.

Everything an experiment needs to be reproducible lives here. Values follow the
capstone plan; where the plan and the reference repo differ, the choice is
documented inline.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # populate GROQ_API_KEY etc. from a local .env if present


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ModelSpec:
    id: str                      # Groq model id (sent to the API)
    family: str                  # provider family, for the report
    tier: str                    # "production" | "preview"
    reasoning: bool = False      # emits chain-of-thought that must be hidden
    reasoning_effort: str | None = None  # gpt-oss supports low/medium/high
    max_tokens: int = 512        # max_completion_tokens

    @property
    def slug(self) -> str:
        """Filesystem-safe id for cache/result filenames."""
        return self.id.replace("/", "__").replace(".", "-")


# The three core models (plan section 3) + the optional 4th (Qwen).
# All ids verified against https://console.groq.com/docs/models and the
# reasoning-model list on 2026-08-06. Groq rotates its catalog, so `verify`
# in groq_client.py drops any id the live /models endpoint no longer serves.
MODELS: list[ModelSpec] = [
    ModelSpec("llama-3.3-70b-versatile", family="Meta (Llama)", tier="production",
              reasoning=False, max_tokens=512),
    ModelSpec("openai/gpt-oss-120b", family="OpenAI (open-weight)", tier="production",
              reasoning=True, reasoning_effort="low", max_tokens=2048),
    ModelSpec("llama-3.1-8b-instant", family="Meta (Llama)", tier="production",
              reasoning=False, max_tokens=512),
    # Optional 4th. Preview tier -> may be rotated out; the runner skips it
    # gracefully if the API rejects it. It is a reasoning ("hybrid thinking")
    # model, so we hide the chain-of-thought like gpt-oss.
    ModelSpec("qwen/qwen3.6-27b", family="Qwen", tier="preview",
              reasoning=True, reasoning_effort=None, max_tokens=2048),
]

# The core set used unless --models overrides it.
CORE_MODEL_IDS = [m.id for m in MODELS[:3]]


def get_models(ids: list[str] | None = None) -> list[ModelSpec]:
    """Return the ModelSpecs for the given ids (default: all configured)."""
    if ids is None:
        return list(MODELS)
    by_id = {m.id: m for m in MODELS}
    out: list[ModelSpec] = []
    for i in ids:
        if i in by_id:
            out.append(by_id[i])
        else:  # allow ad-hoc ids not in the table (treated as non-reasoning)
            out.append(ModelSpec(i, family="(custom)", tier="unknown"))
    return out


# --------------------------------------------------------------------------- #
# Generation / sweep settings
# --------------------------------------------------------------------------- #
TEMPERATURE: float = 0.2
PASSAGE_NUM: int = 5
SEED: int = 42  # plan section 7.1. Affects only doc *ordering* + fact sampling;
                # the reference repo used 2333. Selection of refine/int docs is
                # deterministic (first-N), so the seed choice does not change
                # which evidence is shown, only its order.

# Noise sweeps per task (fractions of the 5 passages that are pure noise).
NOISE_RATIOS_ROBUSTNESS: list[float] = [0.0, 0.2, 0.4, 0.6, 0.8]
NEGATIVE_REJECTION_NOISE: float = 1.0          # all passages are noise
NOISE_RATIOS_INTEGRATION: list[float] = [0.0, 0.2, 0.4]

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
GEN_DIR = OUTPUT_DIR / "generations"
RESULTS_DIR = OUTPUT_DIR / "results"

# task key -> data file
DATASET_FILES: dict[str, str] = {
    "refine": "en_refine.json",   # noise robustness + negative rejection
    "int": "en_int.json",         # information integration
    "fact": "en_fact.json",       # counterfactual robustness
}


def data_path(task_key: str) -> Path:
    return DATA_DIR / DATASET_FILES[task_key]


def ensure_dirs() -> None:
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def get_api_keys() -> list[str]:
    """All Groq keys available for rotation.

    Prefers ``GROQ_API_KEYS`` (comma/space/newline-separated -- lets you spread a
    large sweep across several keys to dodge per-key rate limits), falling back
    to a single ``GROQ_API_KEY``.
    """
    multi = os.getenv("GROQ_API_KEYS")
    if multi:
        keys = [k for k in re.split(r"[,\s]+", multi.strip()) if k]
        if keys:
            return keys
    single = os.getenv("GROQ_API_KEY")
    return [single] if single else []


GROQ_API_KEYS = get_api_keys()
GROQ_API_KEY = GROQ_API_KEYS[0] if GROQ_API_KEYS else None  # backward compat
GROQ_BASE_URL = os.getenv("GROQ_BASE_URL")  # optional override

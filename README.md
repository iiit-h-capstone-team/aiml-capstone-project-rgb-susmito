# RGB Task-RAG evaluation on Groq LLMs (English)

Reproduces the four **RAG abilities** from the RGB benchmark
([Chen et al., 2023](https://arxiv.org/abs/2309.01431)) on the **English**
testbeds, for several Groq-hosted LLMs:

| Ability | Data file | Metric |
| --- | --- | --- |
| Noise robustness | `en_refine.json` | Accuracy vs noise ratio |
| Negative rejection | `en_refine.json` (all-noise) | Rejection rate (Rej) |
| Information integration | `en_int.json` | Accuracy (all sub-answers) |
| Counterfactual robustness | `en_fact.json` | ACC, ACC_doc, ED, CR |

All metrics are **deterministic exact-match** (no LLM judge). Every generation is
cached to disk, so runs are resumable and metrics recompute without re-calling
the API. The code is original; the reference repo (`chen700564/RGB`) was read
only to understand the data schema + noise composition — its data files are
downloaded, none of its code is copied.

---

## Quick start (spin up)

Requires **Python 3.12** and a **Groq API key** (free tier works). From the
project root:

```bash
# 1. Create an isolated environment and install deps
python3.12 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Download the 3 English RGB data files into data/
python -m src.download_data

# 3. Add your Groq key(s)  (see "Configure keys" below)
cp .env.example .env                 # then edit .env

# 4. Smoke-test the whole pipeline with NO API calls
python -m src.main --task all --mock --limit 5

# 5. (optional) confirm your key + which models are live
python -m src.main --list-models

# 6. Run the real evaluation (start small, then scale up)
python -m src.main --task all --core --limit 20     # quick live sample
python -m src.main --task all                        # full sweep (~6-7k calls)
```

Get a key at <https://console.groq.com/keys>. No GPU needed — all model compute
is remote on Groq.

### Configure keys

Put your key(s) in `.env` (git-ignored). Two options:

```bash
# single key
GROQ_API_KEY=gsk_xxx

# ...or several keys to ROTATE across (comma / space / newline separated).
# The runner round-robins requests over them and fails over on rate limits —
# strongly recommended for the full sweep on free tier. Takes precedence.
GROQ_API_KEYS=gsk_key1,gsk_key2,gsk_key3
```

---

## Usage

Single entry point: `python -m src.main`.

```bash
python -m src.main --task all          # run all four abilities (default)
python -m src.main --task noise        # one ability: noise|reject|integration|counterfactual
python -m src.main --core              # only the 3 core models (skip the 4th/preview)
python -m src.main --models llama-3.1-8b-instant,openai/gpt-oss-120b
python -m src.main --limit 20          # first N records per condition (sampling)
python -m src.main --workers 3         # concurrent requests per model
python -m src.main --mock              # offline; canned client, no API key needed
python -m src.main --list-models       # print the live Groq catalog and exit
python -m src.main --run-tag exp1      # isolate this run's cache/result files
```

**Offline dry run** (validate everything before spending quota):

```bash
python -m src.main --task all --mock --limit 5
```
Mock outputs are tagged `MOCK`, kept separate from real results, and git-ignored.
They are illustrative only — not real measurements.

### What you get

- `outputs/results/summary.md` — all four tables (paper format) + run metadata.
- `outputs/results/<task>.csv` / `.md` — one table per ability.
- `outputs/results/usage.md` — **token accounting** for live runs: actual tokens
  spent + a projection of the full sweep (per model and total).
- `outputs/generations/*.jsonl` — cached raw responses, one file per
  model/task/noise-ratio (traceability). Produced at runtime; git-ignored.

Re-running **skips already-cached records**, so an interrupted run resumes for
free and metrics never re-call the API.

### Running on the free tier (practical notes)

- The full 4-model sweep is ~9k calls / ~11M tokens (3 models ≈ ~8.3M); usage is
  **input-dominated** (5 documents/prompt), and even reasoning models add little
  output (chain-of-thought is hidden with `reasoning_effort=low`).
- The binding constraint is **throughput / per-day caps, not total cost**. Spread
  keys via `GROQ_API_KEYS` and keep concurrency modest — for the large model
  (`llama-3.3-70b`) high `--workers` triggers rate-limit stalls; `--workers 2-4`
  is a good default. If a model hits its daily cap, just re-run later — it resumes.

---

## Tests

```bash
pytest -q
```
Covers metric semantics (AND-match, rejection override, ED/CR denominator),
context invariants (`nr=0`→all-positive, `nr=1`→all-noise, determinism), and
**prompt fidelity** (system prompt asserted character-for-character vs RGB Fig 3).

---

## Configuration

Everything reproducible lives in `src/config.py`: the model list (below),
`PASSAGE_NUM=5`, `TEMPERATURE=0.2`, `SEED=42`, the noise-ratio sweeps, and paths.

| Model | Family | Tier | Notes |
| --- | --- | --- | --- |
| `llama-3.3-70b-versatile` | Meta | production | large, strong |
| `openai/gpt-oss-120b` | OpenAI (open-weight) | production | reasoning (CoT hidden) |
| `llama-3.1-8b-instant` | Meta | production | small / fast |
| `qwen/qwen3.6-27b` | Qwen | preview | reasoning; auto-skipped if rotated out |

## Layout

```
src/
  config.py            models, sweep settings, key loading, paths
  download_data.py     fetch the 3 EN data files
  data_loader.py       JSONL -> uniform Record
  context_builder.py   noise composition (refine / int / fact)
  prompt.py            RGB Figure 3 prompt (byte-exact)
  groq_client.py       Groq wrapper (multi-key rotation, retries, CoT hiding) + mock
  runner.py            generate + cache (checkpointed, resumable) + usage logging
  metrics.py           exact-match: accuracy, Rej, ED, CR
  usage.py             token accounting + full-sweep projection
  tasks/               one driver per ability
  tables.py            CSV + Markdown table writers
  main.py              CLI entry point
tests/                 unit tests
outputs/results/       metric tables (csv + md) + summary.md + usage.md
outputs/generations/   cached raw responses (git-ignored, produced at runtime)
report.md              findings write-up (methodology, decisions, results)
```

## Notes / key decisions

See `report.md` for the full methodology and the reconciliations between the
plan, the RGB paper, and the reference repo (prompt fidelity, the AND match
convention, the CR denominator, seed choice, reasoning-model handling), plus the
live-sample results and token/free-tier analysis.

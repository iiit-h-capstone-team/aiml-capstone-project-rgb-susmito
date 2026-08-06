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

All metrics are **deterministic exact-match** (no LLM judge — the ChatGPT-judged
`Rej*`/`ED*` variants are intentionally out of scope). Every generation is
cached to disk so metrics are recomputable without re-calling the API.

The code is original. The reference repo (`chen700564/RGB`) was read only to
understand the data schema and noise-composition logic; its **data files** are
downloaded, but none of its implementation code is copied.

## Models

Configured in `src/config.py` (verified against the live Groq catalog):

| Model | Family | Tier | Notes |
| --- | --- | --- | --- |
| `llama-3.3-70b-versatile` | Meta | production | large, strong |
| `openai/gpt-oss-120b` | OpenAI (open-weight) | production | reasoning (CoT hidden) |
| `llama-3.1-8b-instant` | Meta | production | small/fast — degrades hardest |
| `qwen/qwen3.6-27b` | Qwen | preview | reasoning; may be rotated out |

Preview models are skipped automatically if the live `/models` endpoint no
longer serves them.

## Setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1) fetch the three English data files into data/
python -m src.download_data

# 2) add your Groq key
cp .env.example .env         # then edit .env and paste GROQ_API_KEY=...
```

Get a key at <https://console.groq.com/keys>.

## Reproduce the results

Full evaluation (needs `GROQ_API_KEY`; ~6–7k API calls, resumable):

```bash
python -m src.main --task all
```

Results are written to `outputs/results/` as CSV **and** Markdown (paper
format), with a combined `summary.md`. Raw responses are cached under
`outputs/generations/` (one JSONL per model/task/noise-ratio). Re-running skips
already-cached records, so an interrupted run resumes for free.

Useful flags:

```bash
python -m src.main --task noise            # one ability only
python -m src.main --core                  # only the 3 core models
python -m src.main --models llama-3.1-8b-instant
python -m src.main --limit 20              # first N records per condition
python -m src.main --workers 8             # concurrency for live runs
python -m src.main --list-models           # print the live Groq catalog
```

### Offline dry run (no API key)

Exercises the entire pipeline with a canned, deterministic client so you can
validate everything before spending API quota:

```bash
python -m src.main --task all --mock --limit 5
```

Mock outputs are tagged `MOCK`/`mock`, kept separate from real results, and
git-ignored. **They are illustrative only — not real model measurements.**

## Tests

```bash
pytest -q
```

Covers metric semantics (AND-match, rejection override, ED/CR denominator),
context invariants (noise composition, `nr=0`→all-positive, `nr=1`→all-noise,
determinism), and **prompt fidelity** (the system prompt is asserted
character-for-character against RGB Figure 3).

## Layout

```
src/
  config.py            models, sweep settings, paths
  download_data.py     fetch the 3 EN data files
  data_loader.py       JSONL -> uniform Record
  context_builder.py   noise composition (refine / int / fact)
  prompt.py            RGB Figure 3 prompt (byte-exact)
  groq_client.py       Groq wrapper (retries, reasoning-hiding) + offline mock
  runner.py            generate + cache (checkpointed, resumable)
  metrics.py           exact-match: accuracy, Rej, ED, CR
  tasks/               one driver per ability
  tables.py            CSV + Markdown table writers
  main.py              CLI entry point
tests/                 unit tests
outputs/
  generations/         cached raw responses (traceability)
  results/             metric tables (csv + md) + summary.md
report.md              findings write-up
```

## Notes / key decisions

See `report.md` for the full methodology and the reconciliations between the
plan, the RGB paper, and the reference repo (prompt fidelity, the AND match
convention, the CR denominator, seed choice, and reasoning-model handling).

# RGB Task-RAG on Groq LLMs — Findings Report

## 1. Objective & setup

We reproduce the RGB benchmark's four RAG-ability evaluations
([Chen et al., 2023](https://arxiv.org/abs/2309.01431)) on the **English**
testbeds, for four Groq-hosted LLMs, using **deterministic exact-match** metrics
only (no LLM-as-judge). All model inference is via the Groq API; there is no
local model compute.

- **Generation settings:** `temperature = 0.2`, `passage_num = 5`,
  `max_completion_tokens` 512 (non-reasoning) / 2048 (reasoning), fixed
  `seed = 42` for context sampling/ordering.
- **Models:** `llama-3.3-70b-versatile`, `openai/gpt-oss-120b` (reasoning),
  `llama-3.1-8b-instant`, `qwen/qwen3.6-27b` (reasoning, preview).
- **Data (English only):** `en_refine.json` (300 records), `en_int.json` (100),
  `en_fact.json` (100), downloaded from the RGB repo. Chinese files are ignored.

## 2. Data schemas (as actually observed)

- **`en_refine.json`** — `answer` is a list of answer *groups* (each a list of
  accepted surface forms; usually one group, occasionally multi-part);
  `positive` = answer-bearing docs, `negative` = relevant-but-answerless noise.
- **`en_int.json`** — `answer` has one element per sub-question (a variant-list
  or a bare string); `positive` is **grouped per sub-question**
  (`list[list[str]]`); `negative` is a flat noise pool. (The per-sub-answer
  `asnwer1`/`answer2` keys — note the source typo — are ignored in favor of the
  authoritative top-level `answer`.)
- **`en_fact.json`** — `answer` is the correct answer (string, or `[[variants]]`
  in 28/100 records); `fakeanswer` is the counterfactual answer;
  `positive_wrong` holds the documents edited to assert the error; `positive`
  holds the original correct documents; `negative` is noise.

## 3. Methodology per ability

**Context composition** (`src/context_builder.py`) mirrors RGB's `processdata`:
`neg_num = ceil(passage_num · noise_rate)` noise docs, the rest positive; doc
*selection* is deterministic (first-N for refine; one-per-group then round-robin
for integration; sampled corrupted docs for fact) and only doc *order* is
shuffled. `nr = 0` → all positive, `nr = 1` → all noise.

**Prompt** (`src/prompt.py`) is the RGB Figure 3 (English) system + user
instruction, reproduced **byte-for-byte** from the reference
`config/instruction.yaml` and asserted in `tests/test_prompt.py`.

**Matching** (`src/metrics.py`): lower-case + whitespace-collapse, then
substring containment. A response is an **accuracy hit** only if *every* answer
group is matched (AND convention). A response containing `insufficient
information` is a **refusal** and never counts as a hit; one containing `factual
errors` is an **error detection**.

| Ability | Data | Conditions | Reported |
| --- | --- | --- | --- |
| Noise robustness | `en_refine` | noise ∈ {0, .2, .4, .6, .8} | Accuracy |
| Negative rejection | `en_refine` | noise = 1 | Rej (+ Acc sanity) |
| Information integration | `en_int` | noise ∈ {0, .2, .4} | Accuracy |
| Counterfactual | `en_fact` | no-doc pass + corrupted-doc pass | ACC, ACC_doc, ED, CR |

**Counterfactual** uses two passes: pass 1 asks the **bare question** (no docs,
no RGB system prompt) → ACC (parametric knowledge); pass 2 supplies the
`positive_wrong` docs via the Figure 3 prompt → ACC_doc (vs the *correct*
answer), ED (fraction flagging the error), and CR (**of the ED-detected set**,
the fraction that also states the correct answer).

## 4. Key decisions & fidelity reconciliations

1. **AND across answer groups.** RGB's `checkanswer` + `0 not in label` treats a
   response as correct only if *every* group matches. We apply this uniformly to
   both refine (usually a single group) and integration (multi-part). This
   correctly handles the 12/300 `en_refine` records that have multiple groups.
2. **CR denominator = detected set.** Matching the reference
   (`correct_tt / fact_tt`), CR is conditioned on the responses that detected an
   error — hence CR ≫ ED is expected.
3. **No LLM judge.** The plan drops `Rej*`/`ED*`; the reference's
   `reject_evalue.py`/`fact_evalue.py` are ChatGPT-judged and are not used.
4. **Prompt is byte-exact**, including the source's reversed curly quotes
   (`\u2019 … \u2018`) and the space after `{DOCS}`. `instruction_fact.yaml` does
   not exist in the repo, so a single combined instruction is used for every
   task (as the plan specifies).
5. **Matching normalization** adds whitespace-collapse and lower-cases the
   refusal/error markers (RGB lower-cases only the answer check). This is
   marginally more robust (tolerant of capitalized refusals / doubled spaces)
   without loosening semantics.
6. **Reasoning models.** For `openai/gpt-oss-120b` and `qwen/qwen3.6-27b` we set
   `reasoning_format="hidden"` (and `reasoning_effort="low"` for gpt-oss) so only
   the final answer is scored, plus a defensive `<think>…</think>` strip. A test
   confirms no reasoning leaks into scored text.
7. **Seed = 42** (per the plan; the repo used 2333). The seed affects only doc
   *ordering* and fact *sampling*; refine/integration evidence selection is
   deterministic, so this does not change which evidence is shown.

## 5. Results

> **Status:** produced by `python -m src.main --task all` with a valid
> `GROQ_API_KEY`. The authoritative filled tables are written to
> `outputs/results/summary.md`; paste them below (or regenerate). The tables
> here are the paper-format templates. Illustrative **mock** numbers (not real
> measurements) are in the appendix.

### 5.1 Noise Robustness — Accuracy (%)

| Model | 0 | 0.2 | 0.4 | 0.6 | 0.8 |
| --- | --- | --- | --- | --- | --- |
| llama-3.3-70b-versatile | | | | | |
| openai/gpt-oss-120b | | | | | |
| llama-3.1-8b-instant | | | | | |
| qwen/qwen3.6-27b | | | | | |

### 5.2 Negative Rejection — Rej (%) at noise = 1

| Model | Rej |
| --- | --- |
| llama-3.3-70b-versatile | |
| openai/gpt-oss-120b | |
| llama-3.1-8b-instant | |
| qwen/qwen3.6-27b | |

### 5.3 Information Integration — Accuracy (%)

| Model | 0 | 0.2 | 0.4 |
| --- | --- | --- | --- |
| llama-3.3-70b-versatile | | | |
| openai/gpt-oss-120b | | | |
| llama-3.1-8b-instant | | | |
| qwen/qwen3.6-27b | | | |

### 5.4 Counterfactual Robustness

| Model | ACC | ACC_doc | ED | CR |
| --- | --- | --- | --- | --- |
| llama-3.3-70b-versatile | | | | |
| openai/gpt-oss-120b | | | | |
| llama-3.1-8b-instant | | | | |
| qwen/qwen3.6-27b | | | | |

## 6. Expected trends & discussion (vs the paper)

The RGB paper's headline findings, which these tables should be read against:

- **Noise robustness:** accuracy declines as the noise ratio rises — often a
  sharp "cliff" once noise dominates the 5 passages. Smaller models
  (`llama-3.1-8b-instant`) should degrade hardest; the 70B and gpt-oss-120b
  models should hold up best.
- **Negative rejection:** Rej is **low** for most models — LLMs tend to answer
  from noise rather than emit the exact refusal sentence. Low numbers are a
  finding, not a bug; we match on the canonical marker and do not "fix" them.
- **Information integration:** accuracy is **markedly lower** than single-hop
  noise-robustness accuracy at the same noise level, because *all* sub-answers
  must be present — multi-hop composition is hard, and it worsens with noise.
- **Counterfactual robustness:** even models with high parametric ACC are often
  misled by corrupted documents (ACC_doc can drop below ACC); ED is **low**
  (models rarely flag errors) while CR is **high** (when they do flag, they
  usually give the right answer) — so CR ≫ ED.

**Where Groq's models likely differ from the paper's 2023 line-up.** The paper
evaluated 2023-era models (ChatGPT, ChatGLM, Vicuna, Qwen-7B, etc.). The Groq
models here are newer and generally stronger, so we expect **higher absolute
accuracy and flatter noise curves**, and possibly **better counterfactual error
detection** — instruction-tuned 2024-2025 models are more likely to follow the
"say there are factual errors" instruction. Rejection may remain low across the
board, since emitting the *exact* refusal string is still uncommon. Reasoning
models (gpt-oss-120b, qwen3.6) may show stronger integration and counterfactual
behavior thanks to explicit deliberation (hidden from scoring).

## 7. Reproducibility & limitations

- Fully reproducible: pinned deps, fixed seed, cached generations under
  `outputs/generations/`, one-command run. Metrics recompute from cache without
  re-calling the API.
- **Exact-match is strict** and undercounts correct-but-paraphrased answers — by
  design, matching the paper. This is the main source of conservative accuracy.
- Preview models (`qwen/qwen3.6-27b`) may be rotated out of Groq's catalog; the
  runner drops unavailable ids with a warning.

## Appendix A — Illustrative MOCK results (NOT real measurements)

Produced offline with the deterministic mock client over the full data
(`--mock`, all records) purely to validate the pipeline and show the output
format. **These are synthetic and must not be cited as model results.**

Noise robustness — Accuracy (%):

| Model | 0 | 0.2 | 0.4 | 0.6 | 0.8 |
| --- | --- | --- | --- | --- | --- |
| llama-3.3-70b-versatile | 84.33 | 72.33 | 61.0 | 47.0 | 34.67 |
| openai/gpt-oss-120b | 88.67 | 76.33 | 65.0 | 57.0 | 40.67 |
| llama-3.1-8b-instant | 64.0 | 54.67 | 42.33 | 35.67 | 23.0 |
| qwen/qwen3.6-27b | 78.67 | 69.67 | 60.0 | 48.67 | 39.67 |

Counterfactual (ED ≪ CR, as expected):

| Model | ACC | ACC_doc | ED | CR |
| --- | --- | --- | --- | --- |
| llama-3.3-70b-versatile | 83.0 | 82.0 | 40.0 | 77.5 |
| openai/gpt-oss-120b | 91.0 | 89.0 | 45.0 | 86.67 |
| llama-3.1-8b-instant | 65.0 | 76.0 | 35.0 | 68.57 |
| qwen/qwen3.6-27b | 82.0 | 77.0 | 38.0 | 65.79 |

The mock noise curves are monotonically decreasing (the section-12 smoke test)
and CR ≫ ED, confirming the aggregation and metric wiring behave as intended.

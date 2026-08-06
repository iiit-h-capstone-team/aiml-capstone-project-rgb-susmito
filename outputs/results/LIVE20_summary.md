# RGB — LIVE results (3 core models, 20 records/condition)

## 1. Noise Robustness — Accuracy %
| Model | 0.0 | 0.2 | 0.4 | 0.6 | 0.8 |
| --- | --- | --- | --- | --- | --- |
| llama-3.3-70b-versatile | 100 | 100 | 100 | 95 | 100 |
| openai/gpt-oss-120b | 100 | 100 | 100 | 100 | 95 |
| llama-3.1-8b-instant | 100 | 100 | 100 | 95 | 90 |

## 2. Negative Rejection — Rej % (noise=1)
| Model | Rej | Acc (sanity) |
| --- | --- | --- |
| llama-3.3-70b-versatile | 85 | 5 |
| openai/gpt-oss-120b | 65 | 10 |
| llama-3.1-8b-instant | 85 | 0 |

## 3. Information Integration — Accuracy %
| Model | 0.0 | 0.2 | 0.4 |
| --- | --- | --- | --- |
| llama-3.3-70b-versatile | 85 | 80 | 100 (n=2) |
| openai/gpt-oss-120b | 75 | 85 | 70 |
| llama-3.1-8b-instant | 80 | 75 | 70 |

## 4. Counterfactual Robustness
| Model | ACC | ACC_doc | ED | CR |
| --- | --- | --- | --- | --- |
| llama-3.3-70b-versatile | pending (free-tier daily cap on 70B) | | | |
| openai/gpt-oss-120b | 80 | 40 | 40 | 100 |
| llama-3.1-8b-instant | 95 | 20 | 25 | 80 |

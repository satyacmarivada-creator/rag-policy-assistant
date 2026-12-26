# Evaluation results

Questions: `eval/questions.yaml`. k = 4 passages given to the model.

## Retrieval

| Chunking | Mode | hit@1 | hit@3 | hit@4 | MRR | Paraphrased hit@1 | ms/query | Missed (not in top 4) |
|---|---|---|---|---|---|---|---|---|
| section | bm25 | 0.68 | 0.82 | 0.87 | 0.77 | 0.40 | 0 | q10, q19, q22, q34, q38 |
| section | dense | 0.82 | 0.95 | 0.97 | 0.88 | 0.70 | 18 | q37 |
| section | hybrid | 0.76 | 0.92 | 0.95 | 0.85 | 0.55 | 17 | q19, q38 |
| section | hybrid+rerank | 0.87 | 0.97 | 0.97 | 0.92 | 0.75 | 973 | q37 |
| section-plain | bm25 | 0.74 | 0.82 | 0.87 | 0.80 | 0.50 | 0 | q10, q19, q22, q34, q38 |
| section-plain | dense | 0.82 | 0.95 | 0.97 | 0.88 | 0.70 | 17 | q34 |
| section-plain | hybrid | 0.79 | 0.92 | 0.92 | 0.86 | 0.60 | 17 | q19, q34, q38 |
| section-plain | hybrid+rerank | 0.82 | 0.89 | 0.95 | 0.87 | 0.65 | 974 | q30, q37 |
| fixed | bm25 | 0.76 | 0.89 | 0.92 | 0.84 | 0.55 | 0 | q10, q19, q38 |
| fixed | dense | 0.79 | 0.95 | 0.97 | 0.87 | 0.65 | 17 | q37 |
| fixed | hybrid | 0.82 | 0.89 | 0.92 | 0.87 | 0.65 | 17 | q10, q19, q38 |
| fixed | hybrid+rerank | 0.82 | 1.00 | 1.00 | 0.89 | 0.65 | 945 | - |

## Refusal threshold (best reranker score, hybrid+rerank)

| | min / max | median |
|---|---|---|
| Answerable questions | min -7.2 | 1.7 |
| Unanswerable questions | max -5.87 | -11.02 |

Threshold `MIN_RERANK_SCORE` = -8.0. Answerable below it: none. Unanswerable above it: ['n02'].

## Answers (ollama:qwen2.5:3b, chunking section)

| Fact recall | Cited the right passage | Wrongly refused | Refused unanswerable | Median generation time |
|---|---|---|---|---|
| 0.79 | 0.87 | 0.11 | 1.00 | 14.3 s |

Answers that missed a fact or citation:

- q03: 'Up to 5 unused days can be carried over into the next year. Carried-over days must be used by March 31, or they expire.'
- q10: '[1]'
- q19: 'The policies I have do not cover that. [1]'
- q22: 'You have to report the lost or stolen device to the Security Team within 1 hour at security@quillmark.example, or by calling the IT help desk at extension 4357 [1].'
- q24: 'The policies I have do not cover that. [1]'
- q28: 'The policies I have do not cover that. [1]'
- q33: 'The policies I have do not cover that. [1]'
- q35: 'According to [3], purchases over $5,000 require a purchase order.'
- q37: '[1] Full-time employees receive 1/12 of their annual leave allowance on the first day of each month.'
- q38: '[1]'

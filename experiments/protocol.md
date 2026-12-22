# Retrieval experiment protocol

## Questions and hypotheses

1. Does dense search return plausible passages from the wrong issuer when the
   application has a company scope that is not encoded in the search text?
2. Does applying that known scope improve relevant evidence retrieval?
3. Does combining lexical BM25 and dense embeddings improve exact-term questions?
4. What happens on paraphrases and numeric questions? Hybrid may regress.

Do not tune the parameters or remove questions to obtain the desired conclusion.
This is an exploratory pilot, not a held-out benchmark or a universal proof.

## Controls

- A full 2x2 comparison: dense/hybrid crossed with filtered/unfiltered.
- Identical strings, document chunks, normalized embeddings and top-k in each arm.
- Prefilter both hybrid branches before candidate selection. Global BM25 corpus
  statistics remain fixed so filtering changes eligibility, not the lexical model.
- RRF uses one-based ranks with `1/(60+rank)`, not mixed raw similarity scores.
- No reranking or generation. Dense model runs on CPU; seed and revision recorded.
- Variant order randomized per question. Timings exclude embeddings and model load;
  single-run timings are descriptive, not a production latency benchmark.
- Questions and labels written from source passages before first retrieval run.

## Measures

| Measure | Meaning |
|---|---|
| Precision@k | Labeled relevant retrieved chunks / k; missing slots count against it |
| Recall@k | Retrieved known relevant IDs / all known relevant IDs |
| nDCG@k | Discounted binary relevance divided by the best possible ordering |
| MRR@k | Reciprocal rank of first known relevant result, or zero |
| Scope violation rate | Out-of-scope returned chunks / returned chunks |
| Fill rate | Returned chunks / k |
| Empty result | Whether no chunks were returned |
| DeepEval contextual precision | LLM-judged ordering of useful evidence |
| DeepEval contextual recall | LLM-judged support for reference answer facts |
| DeepEval contextual relevancy | LLM-judged relevance of retrieved context |

Scope compliance alone does not establish relevance. Empty retrieval has an
undefined scope-violation rate, not a perfect score. Known-ID metrics treat
unlabeled results as nonrelevant, so incomplete judgments can penalize valid hits.

Paired bootstrap intervals resample questions with replacement and estimate the
mean difference between variants on the same questions. Intervals crossing zero
do not support a directional claim. Related questions, especially paired scope
prompts, are correlated; these exploratory query-level intervals can understate
uncertainty. They do not measure uncertainty in the labels or the LLM judge.

## Next validation stage

Obtain independent human relevance judgments, including pooled results from all
variants and a sample of unseen passages. Add more issuers and fiscal years,
broader query types, intentionally wrong filters and no-answer queries. Separate
development from held-out questions before parameter tuning. Use topic-cluster
bootstrap intervals and repeated runs when reporting production conclusions.
Repeat judge scoring with fixed model/settings to estimate judge variability.

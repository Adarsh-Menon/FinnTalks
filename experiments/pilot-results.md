# Initial public-filing pilot

Run: `20261222T135530139120Z`. See the local
[HTML report](../artifacts/runs/20261222T135530139120Z/report.html).

16 source-inspected, agent-authored questions; 1,155 chunks from Apple and GE
Aerospace FY2024 filings. MiniLM cosine versus BM25 + dense RRF; k=5.

| Variant | Precision@5 | Recall@5 | nDCG@5 | Out of scope |
|---|---:|---:|---:|---:|
| Dense, unfiltered | 0.200 | 0.610 | 0.564 | 32.5% |
| Dense, filtered | 0.225 | 0.642 | 0.638 | 0.0% |
| Hybrid, unfiltered | 0.225 | 0.702 | 0.633 | 30.0% |
| Hybrid, filtered | 0.275 | 0.777 | 0.749 | 0.0% |

All variants returned five results per query. Filtering removed wrong-company
evidence in this pilot and improved ranking quality. Hybrid alone did not enforce
scope: it still returned 30% out-of-scope passages.

Filtered hybrid had the highest average nDCG@5. Its paired gain over filtered dense
was +0.111, but the exploratory 95% query-bootstrap interval was [-0.017, +0.277].
That interval includes zero: this pilot does not establish a reliable general
hybrid advantage. Dense filtering improved nDCG@5 by +0.074, with an exploratory
interval of [+0.004, +0.160]. Correlated questions and incomplete qrels limit these
intervals; see the protocol before interpreting them.

The relevance labels are not exhaustive or independently human-reviewed. Known-ID
precision can penalize relevant but unlabeled passages. These results concern
retrieval on this purposive two-issuer sample, not generated answer correctness.
## Completed OpenAI / DeepEval evaluation

All 64 query/variant cases and 192 metric measurements completed with
`gpt-4.1-mini` and DeepEval 4.1.5. Every cell below averages 16 scored cases.

| Variant | Contextual precision | Contextual recall | Contextual relevancy |
|---|---:|---:|---:|
| Dense, unfiltered | 0.748 | 0.875 | 0.608 |
| Dense, filtered | 0.934 | 0.938 | 0.695 |
| Hybrid, unfiltered | 0.782 | 1.000 | 0.636 |
| Hybrid, filtered | 0.914 | 1.000 | 0.671 |

Filtering increased judged precision in both retrieval families. Filtered dense
had higher judged precision and relevancy than filtered hybrid; hybrid had higher
judged recall. The results support a retrieval tradeoff, not a universal hybrid win.
These are single judge-run descriptive averages, not statistical significance claims.

The judge metrics also disagree in some cases. For `aapl-scope-cyber`, both unfiltered
variants received contextual precision 0 but recall 1. Generic reference-answer
coverage can score highly even when company attribution is wrong. Keep the exact
metadata scope checks alongside LLM judging; no individual judge metric is proof
of correct evidence selection.

Recorded successful-measurement cost: approximately **$0.45**. This is the SDK's
recorded estimate, excluding failed calls and provider billing adjustments.
One successful score from the initial interrupted attempt was reused; failed
measurements were retried. The initial attempt is retained separately for audit.

See `deepeval_summary.csv`, `deepeval.jsonl`, `judge_status.json` and the updated HTML
report for coverage, scores, per-case explanations and the DeepEval PNG/SVG graph.

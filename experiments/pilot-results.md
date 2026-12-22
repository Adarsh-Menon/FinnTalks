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
DeepEval scores are separate; consult `judge_status.json` in the run directory for
whether OpenAI judging has actually completed.

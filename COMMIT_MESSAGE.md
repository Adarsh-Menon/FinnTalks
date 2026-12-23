# feat: add Streamlit retrieval dashboard and search simulation

Add a local interface for testing retrieval queries and exploring saved experiment results. Users can compare keyword matching, semantic search, hybrid ranking, and metadata filtering using real filing passages.

## Changes

- Add a Streamlit dashboard with experiment overview, query lab, evidence viewer, and run details.
- Visualize retrieval quality, scope violations, DeepEval scores, and per-query results.
- Add a step-by-step search simulation explaining BM25, dense similarity, reciprocal rank fusion, and filtering before candidate selection.
- Show ranked passages, company scope, and known relevance labels at each simulation stage.
- Support live comparisons with configurable company, fiscal year, top-k, and hybrid candidate depth.
- Reuse saved corpus embeddings after verifying the corpus fingerprint.
- Save exploratory comparisons separately from benchmark runs.
- Allow explicit OpenAI-backed DeepEval evaluation of live comparisons with an expected answer.
- Add UI dependencies, local server configuration, documentation, and dashboard tests.

## Validation

- Dashboard implementation: 18 tests passed.
- Real-model query check returned five passages from each of the four retrieval variants.
- Search simulation passed a Streamlit rendering smoke test.
- Ruff checks passed after the simulation change.

## Notes

- BM25 is keyword matching, not strict exact-phrase matching.
- Custom questions without matching benchmark labels do not receive invented precision, recall, or nDCG scores.
- Browsing results and running retrieval do not trigger paid OpenAI calls.
- The dashboard is intended for local experimentation and binds to localhost.

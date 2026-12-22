# FinnTalks — retrieval experimentation

Measure when unfiltered semantic search returns the wrong company's evidence, and
whether dense + BM25 hybrid retrieval improves relevance over dense retrieval.
The experiment reports what happened, including ties and regressions.

## Quick start (PowerShell, Python 3.11+)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[eval,dev]" -c requirements/validated-constraints.txt
.\.venv\Scripts\python.exe -m finntalks download
.\.venv\Scripts\python.exe -m finntalks ingest
.\.venv\Scripts\python.exe -m finntalks run
```

Open the printed `artifacts/runs/<run-id>/report.html` path. Each run contains
self-contained HTML, PNG and SVG graphs, CSV metrics, raw retrieved passages,
paired bootstrap comparisons, model embeddings and a reproducibility manifest.
The first run downloads the MiniLM embedding model; later runs can use its cache.
Run commands from the repository root.

## OpenAI + DeepEval

Copy `.env.example` to `.env` and set `OPENAI_API_KEY` locally. Never commit or
paste the key into chat. Then judge the completed retrieval run:

```powershell
.\.venv\Scripts\python.exe -m finntalks judge artifacts/runs/<run-id>
```

This makes paid OpenAI API calls with the public filing passages and reference
answers. The default is `gpt-4.1-mini`, configurable in `configs/experiment.json`
or with `judge --model`. It measures DeepEval **Contextual Precision, Contextual
Recall and Contextual Relevancy**, saving scores, reasons, errors and available
costs, then regenerates the report with a DeepEval graph. A full pilot has 64
query/variant cases and 192 metric measurements; a measurement can use multiple
model calls. Without credentials, retrieval metrics and graphs still work and
the report explicitly marks DeepEval as not run.

No answer generator is evaluated. `actual_output` is an explicit placeholder
required by the DeepEval test-case schema; all selected metrics evaluate context.
Do not interpret these as answer faithfulness or answer correctness scores.

## Project layout

```text
configs/                 Versioned corpus sources and experiment parameters
data/
  raw/                   Cached original public PDFs (ignored)
  processed/             Page-local chunks and source checksums (ignored)
  evaluation/            Versioned queries, expected answers and relevant IDs
  reference/             Other downloaded source formats, not in this pilot
src/finntalks/
  ingestion.py           Source validation, extraction, metadata, chunking
  retrieval.py           Exact cosine, BM25 and reciprocal rank fusion
  metrics.py             Precision, recall, nDCG, MRR, scope and paired effects
  evaluation.py          OpenAI-backed DeepEval adapter
  experiment.py          Controlled runner and run provenance
  reporting.py           PNG/SVG, CSV and self-contained HTML reports
  cli.py                 download / ingest / run / judge / report
tests/                   Metric math, prefilters, labels and judge contract
experiments/             Protocol and hypotheses
docs/                    Architecture, labeling and source notes
artifacts/runs/           Immutable retrieval runs and appended judge artifacts
archive/prototype/       Original scripts preserved verbatim as .py.txt
```

## The experiment

| Variant | Retrieval | Scope |
|---|---|---|
| `dense_unfiltered` | MiniLM cosine | Entire corpus |
| `dense_filtered` | MiniLM cosine | Target company and fiscal year |
| `hybrid_unfiltered` | Dense + BM25, RRF | Entire corpus |
| `hybrid_filtered` | Dense + BM25, RRF | Identical prefilter on both branches |

All variants share the same corpus, query text, embedding model and `k=5`.
Hybrid uses 30 candidates per branch and RRF constant 60. The local exact-search
backend makes the small experiment runnable without a database service and avoids
ANN approximation as a confound. The old destructive Qdrant prototype is archived;
it is not used by the new runner.

**Pilot scope:** 16 agent-authored questions over Apple and GE Aerospace FY2024
public filings. Microsoft and Honeywell remain in `configs/filings.extended.json`
for future expansion; their PDF download endpoints were inaccessible during setup.
The default source manifest uses only the two successfully downloaded filings.

The pilot includes scope-sensitive, exact-term, paraphrase and numeric questions.
The application supplies company/year scope separately from the search string.
Filters are known context, not an intent-classification model. See
[experiment protocol](experiments/protocol.md) and
[labeling notes](data/evaluation/README.md) before making claims from the results.

## Validation

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\ruff.exe check src tests
.\.venv\Scripts\ruff.exe format --check src tests
```

DeepEval adapter tests mock the judge to verify input wiring; they are not actual
LLM evaluations. Real judge status is recorded separately in every report.

API references: [DeepEval contextual precision](https://deepeval.com/docs/metrics-contextual-precision),
[contextual recall](https://deepeval.com/docs/metrics-contextual-recall),
[contextual relevancy](https://deepeval.com/docs/metrics-contextual-relevancy).

# Architecture and reproducibility

The CLI composes pure retrieval/metric functions with explicit ingestion, model
loading and artifact writes. Importing a module never downloads models, reads
credentials or mutates a vector collection. Dense encoding uses SentenceTransformers;
lexical ranking uses `rank-bm25` BM25Okapi. No external vector service is required.

`download` caches PDFs and writes source receipts with SHA-256 checksums.
`ingest` records source checksums, chunk sizes and the corpus checksum. It preserves
page locators and carries detected Item headings forward between pages; table of
contents pages do not reset section state. Section heuristics need review before
enabling section-based filtering, especially for GE's annual report layout.

`run` creates a unique UTC timestamp directory, freezes config and queries, saves
all ranked passages, metric rows, comparisons, embeddings and source-code hashes.
The manifest records Python, relevant package versions, model revision, corpus and
query fingerprints, platform and Git revision. Source hashes also capture uncommitted
code; a Git commit ID alone would not. PDF inputs and output files are local and
ignored by Git; query labels and configs are versioned.

`judge` is separate so deterministic retrieval remains inspectable if credentials
or a remote model are unavailable. It calls DeepEval's documented `measure()` API,
supplies scope in the judge input and issuer/year/page labels in the context, and
saves each case progressively. It never reports failed calls as zero scores.
Existing judge output is protected against accidental overwrite. `judge --resume`
reuses successful metric scores and retries only missing or failed measurements;
the model, threshold and retrieval fingerprint must match. Four independent cases
run concurrently by default (`--workers` controls this), with atomic progress saves.
To obtain fresh scores for every case, create a new experiment run. Partial judge
failures are visible in the report and return a failing CLI status. There is no
external experiment upload.

The original Qdrant/fastembed snippets remain in `archive/prototype`. A future
Qdrant adapter should preserve the same prefilter and candidate-depth semantics
and pass the retrieval contract tests before comparing production ANN results.

## Streamlit workbench

`streamlit_app.py` starts the local dashboard. `dashboard.py` renders interactive
Altair charts and controls; `dashboard_data.py` handles saved runs and live query
comparisons independently of the UI. Browsing artifacts does not load the embedding
model. The query lab caches the index/model and verifies the corpus fingerprint
before reusing a benchmark's saved embeddings.

New comparisons are written to separate timestamped `artifacts/playground/`
directories. They never overwrite benchmark artifacts. Known relevance metrics
are calculated only when the submitted query and metadata scope match a labeled
benchmark question. Paid OpenAI judging requires an explicit button click and a
reference answer; opening the dashboard or submitting a search does not call it.
The server binds to localhost. It is a local research UI, not an authenticated
multi-user deployment.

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
Existing judge output is protected against accidental overwrite. To repeat a judge
run, create a fresh experiment run. Partial judge failures are visible in the report
and return a failing CLI status. There is no external experiment upload.

The original Qdrant/fastembed snippets remain in `archive/prototype`. A future
Qdrant adapter should preserve the same prefilter and candidate-depth semantics
and pass the retrieval contract tests before comparing production ANN results.

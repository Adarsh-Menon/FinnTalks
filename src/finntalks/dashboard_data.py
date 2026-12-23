"""Data and query operations for the UI, independent of Streamlit rendering."""

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from finntalks.io import fingerprint, read_jsonl, write_json, write_jsonl
from finntalks.metrics import retrieval_metrics
from finntalks.retrieval import VARIANTS, Retriever, scope_matches

ROOT = Path(__file__).resolve().parents[2]
NAMES = {
    "dense_unfiltered": "Dense · unfiltered",
    "dense_filtered": "Dense · filtered",
    "hybrid_unfiltered": "Hybrid · unfiltered",
    "hybrid_filtered": "Hybrid · filtered",
}
COLORS = ["#7886A1", "#3467C9", "#E4A34B", "#128A7D"]


def available_runs(root=ROOT):
    directory = Path(root) / "artifacts/runs"
    required = [
        "manifest.json",
        "config.json",
        "metrics.jsonl",
        "retrievals.jsonl",
        "queries.jsonl",
    ]
    return sorted(
        (
            p
            for p in directory.glob("*")
            if p.is_dir() and all((p / name).is_file() for name in required)
        ),
        reverse=True,
    )


def load_run(run_dir):
    run_dir = Path(run_dir)
    bundle = {
        name: json.loads((run_dir / f"{name}.json").read_text(encoding="utf-8"))
        for name in ["manifest", "config"]
    }
    for name in ["metrics", "queries", "retrievals"]:
        bundle[name] = read_jsonl(run_dir / f"{name}.jsonl")
    bundle["deepeval"] = (
        read_jsonl(run_dir / "deepeval.jsonl") if (run_dir / "deepeval.jsonl").exists() else []
    )
    bundle["judge_status"] = (
        json.loads((run_dir / "judge_status.json").read_text())
        if (run_dir / "judge_status.json").exists()
        else {"status": "not_run"}
    )
    bundle["comparisons"] = (
        json.loads((run_dir / "comparisons.json").read_text())
        if (run_dir / "comparisons.json").exists()
        else []
    )
    return bundle


def prepare_index(run_dir, root=ROOT):
    run_dir = Path(run_dir)
    bundle = load_run(run_dir)
    corpus = Path(bundle["config"]["corpus"])
    if not corpus.is_absolute():
        corpus = Path(root) / corpus
    if not corpus.exists():
        raise ValueError(
            "The source corpus is missing. Run finntalks ingest before testing queries."
        )
    if fingerprint(corpus) != bundle["manifest"]["corpus_sha256"]:
        raise ValueError(
            "The corpus changed since this run. Create a new benchmark before testing."
        )
    chunks = read_jsonl(corpus)
    with np.load(run_dir / "embeddings.npz", allow_pickle=False) as stored:
        vectors = stored["corpus"].copy()
    if not np.isfinite(vectors).all():
        raise ValueError("Saved embeddings contain invalid values")
    return Retriever(chunks, vectors)


def compare_query(
    retriever,
    encoder,
    query,
    filters,
    top_k,
    candidate_k,
    rrf_constant,
    reference="",
    known_queries=(),
):
    query = query.strip()
    if not query:
        raise ValueError("Enter a question before searching")
    if not 0 < top_k <= candidate_k:
        raise ValueError("Candidate depth must be at least top-k")
    started = time.perf_counter()
    vector = encoder.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
    encode_ms = (time.perf_counter() - started) * 1000
    matched = next(
        (q for q in known_queries if q["query"].strip() == query and q["filters"] == filters), None
    )
    rows, retrievals = [], []
    for variant in VARIANTS:
        started = time.perf_counter()
        hits = retriever.search(query, vector, filters, variant, top_k, candidate_k, rrf_constant)
        ms = (time.perf_counter() - started) * 1000
        row = {
            "variant": variant,
            "search_ms": ms,
            "returned": len(hits),
            "scope_violation_rate": (
                sum(not scope_matches(h, filters) for h in hits) / len(hits) if hits else None
            ),
            "fill_rate": len(hits) / top_k,
        }
        if matched:
            row.update(retrieval_metrics(hits, matched["relevant_ids"], filters, top_k))
        rows.append(row)
        retrievals.append(
            {
                "query_id": "playground",
                "variant": variant,
                "query": query,
                "filters": filters,
                "expected_output": reference.strip(),
                "hits": hits,
            }
        )
    return {
        "query": query,
        "filters": filters,
        "top_k": top_k,
        "candidate_k": candidate_k,
        "rrf_constant": rrf_constant,
        "encoding_ms": encode_ms,
        "known_query_id": matched["id"] if matched else None,
        "reference": reference.strip(),
        "metrics": rows,
        "retrievals": retrievals,
    }


def save_playground(result, source_run, root=ROOT):
    path = (
        Path(root)
        / "artifacts/playground"
        / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    )
    path.mkdir(parents=True, exist_ok=False)
    write_json(path / "query.json", {**result, "source_run": str(source_run)})
    write_jsonl(path / "retrievals.jsonl", result["retrievals"])
    write_jsonl(path / "metrics.jsonl", result["metrics"])
    write_json(path / "judge_status.json", {"status": "not_run"})
    return path

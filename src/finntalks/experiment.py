"""Run a paired 2x2 experiment; freeze inputs and save every retrieved passage."""

import importlib.metadata
import json
import platform
import random
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from finntalks.io import fingerprint, read_jsonl, validate_dataset, write_json, write_jsonl
from finntalks.metrics import paired_bootstrap, retrieval_metrics
from finntalks.retrieval import VARIANTS, Retriever


def run_experiment(config_path):
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    if not 0 < config["top_k"] <= config["candidate_k"]:
        raise ValueError("Require 0 < top_k <= candidate_k")
    chunks, queries = read_jsonl(config["corpus"]), read_jsonl(config["queries"])
    validate_dataset(chunks, queries)
    from sentence_transformers import SentenceTransformer

    random.seed(config["seed"])
    np.random.seed(config["seed"])
    import torch

    torch.manual_seed(config["seed"])
    model = SentenceTransformer(
        config["dense_model"], revision=config.get("dense_revision"), device="cpu"
    )
    # Use a fixed CPU setup; dense and hybrid share the very same vectors and query strings.
    vectors = model.encode(
        [c["text"] for c in chunks],
        batch_size=64,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    query_vectors = model.encode([q["query"] for q in queries], normalize_embeddings=True)
    retriever = Retriever(chunks, vectors)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = Path(config["output_dir"]) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    write_json(run_dir / "config.json", config)
    shutil.copyfile(config["queries"], run_dir / "queries.jsonl")
    np.savez_compressed(run_dir / "embeddings.npz", corpus=vectors, queries=query_vectors)
    rows, retrievals = [], []
    for query, vector in zip(queries, query_vectors, strict=True):
        variants = list(VARIANTS)
        random.shuffle(variants)
        for variant in variants:
            start = time.perf_counter()
            hits = retriever.search(
                query["query"],
                vector,
                query["filters"],
                variant,
                config["top_k"],
                config["candidate_k"],
                config["rrf_constant"],
            )
            latency = (time.perf_counter() - start) * 1000
            rows.append(
                {
                    "query_id": query["id"],
                    "category": query["category"],
                    "variant": variant,
                    "search_ms": latency,
                    **retrieval_metrics(
                        hits, query["relevant_ids"], query["filters"], config["top_k"]
                    ),
                }
            )
            retrievals.append(
                {
                    "query_id": query["id"],
                    "variant": variant,
                    "query": query["query"],
                    "filters": query["filters"],
                    "expected_output": query["expected_output"],
                    "hits": hits,
                }
            )
    write_jsonl(run_dir / "metrics.jsonl", rows)
    write_jsonl(run_dir / "retrievals.jsonl", retrievals)
    pairs = [
        ("dense_unfiltered", "dense_filtered"),
        ("hybrid_unfiltered", "hybrid_filtered"),
        ("dense_unfiltered", "hybrid_unfiltered"),
        ("dense_filtered", "hybrid_filtered"),
    ]
    comparisons = []
    lookup = {(r["query_id"], r["variant"]): r for r in rows}
    for left, right in pairs:
        for metric in ("precision_at_k", "recall_at_k", "ndcg_at_k", "scope_violation_rate"):
            paired = [
                (lookup[q["id"], left][metric], lookup[q["id"], right][metric]) for q in queries
            ]
            paired = [(a, b) for a, b in paired if a is not None and b is not None]
            if paired:
                comparisons.append(
                    {
                        "left": left,
                        "right": right,
                        "metric": metric,
                        **paired_bootstrap(
                            [a for a, _ in paired],
                            [b for _, b in paired],
                            config["bootstrap_samples"],
                            config["seed"],
                        ),
                    }
                )
    write_json(run_dir / "comparisons.json", comparisons)
    packages = [
        "numpy",
        "torch",
        "sentence-transformers",
        "transformers",
        "huggingface-hub",
        "rank-bm25",
        "pypdf",
        "matplotlib",
        "deepeval",
    ]
    versions = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not installed"
    revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    source_hashes = {str(p): fingerprint(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    write_json(
        run_dir / "manifest.json",
        {
            "run_id": run_id,
            "name": config["name"],
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": versions,
            "git_revision": revision.stdout.strip(),
            "source_sha256": source_hashes,
            "corpus_sha256": fingerprint(config["corpus"]),
            "queries_sha256": fingerprint(config["queries"]),
            "chunks": len(chunks),
            "queries": len(queries),
            "variants": list(VARIANTS),
            "retriever": "CPU exact cosine + BM25Okapi, reciprocal rank fusion",
            "latency_scope": "Search only; excludes model loading and embedding",
            "label_status": "Agent-authored pilot judgments; not independently human-reviewed",
        },
    )
    write_json(run_dir / "judge_status.json", {"status": "not_run", "model": config["judge_model"]})
    from finntalks.reporting import build_report

    build_report(run_dir)
    return run_dir

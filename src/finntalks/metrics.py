"""Reference-based metrics, distinct from metadata compliance and LLM judging."""

import math

import numpy as np

from finntalks.retrieval import scope_matches


def retrieval_metrics(hits, relevant_ids, filters, k):
    if k < 1 or not relevant_ids:
        raise ValueError("Positive k and nonempty relevance judgments are required")
    hits = hits[:k]
    ids = [hit["id"] for hit in hits]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate retrieved IDs")
    gold = set(relevant_ids)
    flags = [int(cid in gold) for cid in ids]
    dcg = sum(flag / math.log2(rank + 2) for rank, flag in enumerate(flags))
    ideal = sum(1 / math.log2(rank + 2) for rank in range(min(k, len(gold))))
    return {
        "precision_at_k": sum(flags) / k,
        "recall_at_k": sum(flags) / len(gold),
        "mrr_at_k": next((1 / (i + 1) for i, flag in enumerate(flags) if flag), 0.0),
        "ndcg_at_k": dcg / ideal,
        "scope_violation_rate": (
            sum(not scope_matches(h, filters) for h in hits) / len(hits) if hits else None
        ),
        "fill_rate": len(hits) / k,
        "empty_result": float(not hits),
    }


def paired_bootstrap(left, right, samples=2000, seed=42):
    """95% percentile CI of mean(right-left), resampling paired queries."""
    if len(left) != len(right) or not left or samples < 1:
        raise ValueError("Nonempty paired samples are required")
    delta = np.asarray(right) - np.asarray(left)
    rng = np.random.default_rng(seed)
    means = delta[rng.integers(0, len(delta), (samples, len(delta)))].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "mean_delta": float(delta.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_queries": len(delta),
    }

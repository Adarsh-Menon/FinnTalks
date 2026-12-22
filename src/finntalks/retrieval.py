"""Exact cosine + BM25, with the same prefilter applied to both RRF branches."""

import re

import numpy as np
from rank_bm25 import BM25Okapi

VARIANTS = ("dense_unfiltered", "dense_filtered", "hybrid_unfiltered", "hybrid_filtered")


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def scope_matches(chunk, filters):
    return all(chunk.get(key) == value for key, value in filters.items())


def reciprocal_rank_fusion(rankings, constant=60):
    if constant <= 0:
        raise ValueError("RRF constant must be positive")
    scores = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(dict.fromkeys(ranking), 1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (constant + rank)
    return sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id)), scores


class Retriever:
    def __init__(self, chunks, dense_vectors):
        self.chunks = chunks
        self.vectors = np.asarray(dense_vectors, dtype=np.float32)
        if self.vectors.ndim != 2 or len(chunks) != len(self.vectors):
            raise ValueError("One dense vector is required per chunk")
        self.vectors /= np.maximum(np.linalg.norm(self.vectors, axis=1, keepdims=True), 1e-12)
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])

    def search(self, query, vector, filters, variant, top_k, candidate_k, rrf_constant):
        if variant not in VARIANTS or not 0 < top_k <= candidate_k:
            raise ValueError("Invalid variant or candidate depth")
        eligible = [
            i
            for i, c in enumerate(self.chunks)
            if not variant.endswith("_filtered") or scope_matches(c, filters)
        ]
        if not eligible:
            return []
        vector = np.asarray(vector, dtype=np.float32)
        vector = vector / max(float(np.linalg.norm(vector)), 1e-12)
        dense_scores = self.vectors[eligible] @ vector
        dense = sorted(zip(eligible, dense_scores), key=lambda x: (-x[1], x[0]))
        if variant.startswith("hybrid"):
            sparse_scores = self.bm25.get_scores(tokenize(query))
            sparse = sorted(
                (i for i in eligible if sparse_scores[i] > 0), key=lambda i: (-sparse_scores[i], i)
            )
            ranking, scores = reciprocal_rank_fusion(
                [[i for i, _ in dense[:candidate_k]], sparse[:candidate_k]],
                rrf_constant,
            )
        else:
            ranking = [i for i, _ in dense]
            scores = dict(dense)
        return [{**self.chunks[i], "score": float(scores[i])} for i in ranking[:top_k]]

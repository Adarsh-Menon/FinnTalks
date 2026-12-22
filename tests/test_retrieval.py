import numpy as np
import pytest

from finntalks.retrieval import VARIANTS, Retriever, reciprocal_rank_fusion


def test_rrf_uses_ranks_not_incompatible_raw_scores():
    ranked, scores = reciprocal_rank_fusion([["a", "b"], ["b", "c"]], constant=60)
    assert ranked == ["b", "a", "c"]
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)


@pytest.mark.parametrize("variant", VARIANTS)
def test_filter_before_candidate_selection_in_both_branches(variant):
    chunks = [
        {"id": "wrong", "ticker": "B", "text": "unique code GE9X"},
        {"id": "right", "ticker": "A", "text": "aviation service engine"},
        {"id": "noise", "ticker": "C", "text": "fruit apples pears"},
    ]
    retriever = Retriever(chunks, np.array([[1.0, 0.0], [0.6, 0.8], [0.0, 1.0]]))
    hits = retriever.search("GE9X", [1.0, 0.0], {"ticker": "A"}, variant, 1, 1, 60)
    assert hits[0]["id"] == ("right" if variant.endswith("_filtered") else "wrong")


def test_missing_scope_returns_empty():
    retriever = Retriever([{"id": "a", "text": "test", "ticker": "A"}], [[1.0, 0.0]])
    assert retriever.search("test", [1.0, 0.0], {"ticker": "Z"}, "hybrid_filtered", 1, 1, 60) == []

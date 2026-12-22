import math

import pytest

from finntalks.metrics import paired_bootstrap, retrieval_metrics


def test_rank_metrics_hand_calculated():
    hits = [{"id": "a", "ticker": "A"}, {"id": "b", "ticker": "B"}, {"id": "c", "ticker": "A"}]
    result = retrieval_metrics(hits, ["a", "c", "d"], {"ticker": "A"}, 3)
    assert result["precision_at_k"] == pytest.approx(2 / 3)
    assert result["recall_at_k"] == pytest.approx(2 / 3)
    assert result["mrr_at_k"] == 1
    assert result["ndcg_at_k"] == pytest.approx(1.5 / (1 + 1 / math.log2(3) + 0.5))
    assert result["scope_violation_rate"] == pytest.approx(1 / 3)


def test_empty_results_do_not_claim_scope_success():
    result = retrieval_metrics([], ["a"], {"ticker": "A"}, 5)
    assert result["scope_violation_rate"] is None
    assert result["fill_rate"] == result["precision_at_k"] == 0
    assert result["empty_result"] == 1


def test_short_results_keep_precision_denominator_k():
    assert retrieval_metrics([{"id": "a"}], ["a"], {}, 5)["precision_at_k"] == 0.2


def test_duplicate_hits_rejected():
    with pytest.raises(ValueError, match="Duplicate"):
        retrieval_metrics([{"id": "a"}, {"id": "a"}], ["a"], {}, 2)


def test_paired_bootstrap_constant_effect_and_reproducibility():
    result = paired_bootstrap([0, 0.25, 0.5], [0.25, 0.5, 0.75], samples=200)
    assert result["mean_delta"] == result["ci_low"] == result["ci_high"] == 0.25
    assert paired_bootstrap([0, 1], [0.5, 0.2]) == paired_bootstrap([0, 1], [0.5, 0.2])

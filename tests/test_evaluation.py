import sys
from types import ModuleType

from finntalks.evaluation import judge_run
from finntalks.io import read_jsonl, write_jsonl


def test_deepeval_receives_scope_reference_and_ordered_context(tmp_path, monkeypatch):
    """Adapter contract test, not evidence of real LLM evaluation quality."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-only")
    observed = []
    metrics = ModuleType("deepeval.metrics")
    test_case = ModuleType("deepeval.test_case")

    class FakeMetric:
        def __init__(self, **kwargs):
            self.score, self.reason, self.evaluation_cost = 0.5, "test", 0

        def measure(self, case):
            observed.append(case)

        def is_successful(self):
            return False

    for name in [
        "ContextualPrecisionMetric",
        "ContextualRecallMetric",
        "ContextualRelevancyMetric",
    ]:
        setattr(metrics, name, FakeMetric)
    test_case.LLMTestCase = lambda **kwargs: kwargs
    monkeypatch.setitem(sys.modules, "deepeval.metrics", metrics)
    monkeypatch.setitem(sys.modules, "deepeval.test_case", test_case)
    write_jsonl(
        tmp_path / "retrievals.jsonl",
        [
            {
                "query_id": "q",
                "variant": "dense_filtered",
                "query": "question",
                "filters": {"ticker": "A"},
                "expected_output": "reference",
                "hits": [{"ticker": "A", "fiscal_year": "FY2024", "page": 1, "text": "passage"}],
            }
        ],
    )
    assert judge_run(tmp_path)
    assert len(observed) == 3
    assert observed[0]["input"] == "Scope: ticker=A. Question: question"
    assert observed[0]["expected_output"] == "reference"
    assert observed[0]["retrieval_context"] == ["[A FY2024; PDF page 1] passage"]
    assert (
        read_jsonl(tmp_path / "deepeval.jsonl")[0]["metrics"]["contextual_recall"]["score"] == 0.5
    )

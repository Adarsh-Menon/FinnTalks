import json

import numpy as np
import pytest

from finntalks.dashboard_data import compare_query, prepare_index, save_playground
from finntalks.io import fingerprint, write_json, write_jsonl
from finntalks.retrieval import Retriever


class Encoder:
    def encode(self, texts, **kwargs):
        return np.array([[1.0, 0.0] for _ in texts])


@pytest.fixture
def saved_run(tmp_path):
    chunks = [
        {
            "id": "a",
            "text": "engine supply chain",
            "ticker": "A",
            "fiscal_year": "FY2024",
            "page": 1,
            "document_section": "Unknown",
        },
        {
            "id": "b",
            "text": "supplier engine production",
            "ticker": "B",
            "fiscal_year": "FY2024",
            "page": 2,
            "document_section": "Unknown",
        },
        {
            "id": "c",
            "text": "fruit farming markets",
            "ticker": "A",
            "fiscal_year": "FY2024",
            "page": 3,
            "document_section": "Unknown",
        },
    ]
    vectors = np.array([[0.8, 0.2], [1.0, 0.0], [0.0, 1.0]])
    query = {
        "id": "q",
        "category": "scope_sensitive",
        "query": "engine supply",
        "filters": {"ticker": "A", "fiscal_year": "FY2024"},
        "expected_output": "engine supply chain",
        "relevant_ids": ["a"],
    }
    corpus = tmp_path / "chunks.jsonl"
    write_jsonl(corpus, chunks)
    path = tmp_path / "run"
    path.mkdir()
    config = {
        "corpus": str(corpus),
        "dense_model": "test",
        "dense_revision": "test",
        "top_k": 1,
        "candidate_k": 5,
        "rrf_constant": 60,
        "judge_model": "gpt-4.1-mini",
        "judge_threshold": 0.7,
    }
    write_json(path / "config.json", config)
    write_json(
        path / "manifest.json",
        {"corpus_sha256": fingerprint(corpus), "chunks": 3, "queries": 1, "run_id": "test"},
    )
    write_jsonl(path / "queries.jsonl", [query])
    np.savez(path / "embeddings.npz", corpus=vectors)
    result = compare_query(
        Retriever(chunks, vectors),
        Encoder(),
        query["query"],
        query["filters"],
        1,
        5,
        60,
        query["expected_output"],
        [query],
    )
    write_jsonl(
        path / "metrics.jsonl",
        [{**r, "query_id": "q", "category": "scope_sensitive"} for r in result["metrics"]],
    )
    write_jsonl(path / "retrievals.jsonl", [{**r, "query_id": "q"} for r in result["retrievals"]])
    return path, query


def test_live_queries_do_not_invent_relevance_scores(saved_run):
    path, query = saved_run
    index = prepare_index(path)
    custom = compare_query(
        index, Encoder(), "new question", query["filters"], 1, 5, 60, known_queries=[query]
    )
    assert custom["known_query_id"] is None
    assert all("precision_at_k" not in r for r in custom["metrics"])
    known = compare_query(
        index, Encoder(), query["query"], query["filters"], 1, 5, 60, known_queries=[query]
    )
    assert known["known_query_id"] == "q"
    assert all("ndcg_at_k" in r for r in known["metrics"])
    assert all(
        r["scope_violation_rate"] == 0
        for r in known["metrics"]
        if r["variant"].endswith("_filtered")
    )


def test_live_query_rejects_stale_corpus(saved_run):
    path, _ = saved_run
    corpus = path.parent / "chunks.jsonl"
    corpus.write_text(corpus.read_text() + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="corpus changed"):
        prepare_index(path)


def test_dashboard_navigation_and_query_submission(saved_run, tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    from finntalks import dashboard

    path, _ = saved_run
    monkeypatch.setattr(dashboard, "available_runs", lambda: [path])
    monkeypatch.setattr(dashboard, "cached_index", lambda *args: prepare_index(path))
    monkeypatch.setattr(dashboard, "cached_model", lambda *args: Encoder())
    monkeypatch.setattr(
        dashboard,
        "save_playground",
        lambda result, run: save_playground(result, run, root=tmp_path),
    )
    app = AppTest.from_file("streamlit_app.py", default_timeout=30).run()
    assert not app.exception
    assert len(app.metric) == 4
    app.sidebar.radio[0].set_value("Evidence & judges").run()
    assert not app.exception
    app.sidebar.radio[0].set_value("Run details").run()
    assert not app.exception
    app.sidebar.radio[0].set_value("Query lab").run()
    assert not app.exception
    app.selectbox(key="example_run").set_value("q").run()
    submit = next(button for button in app.button if button.label == "Compare all four methods")
    submit.click().run()
    assert not app.exception
    assert not app.error
    assert "result_run" in app.session_state
    saved = list((tmp_path / "artifacts/playground").glob("*/query.json"))
    assert len(saved) == 1
    assert len(json.loads(saved[0].read_text())["retrievals"]) == 4
    # Rendering and searching must never make paid judge requests automatically.
    assert not list((tmp_path / "artifacts/playground").glob("*/deepeval.jsonl"))

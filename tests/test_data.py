import json
from pathlib import Path

import pytest

from finntalks.ingestion import split_words
from finntalks.io import read_jsonl, validate_dataset


def test_chunk_overlap_preserves_tail():
    assert list(split_words("one two three four five six seven", 4, 1)) == [
        "one two three four",
        "four five six seven",
    ]
    with pytest.raises(ValueError):
        list(split_words("text", 4, 4))


def test_labels_cannot_reference_wrong_scope_or_unknown_documents():
    chunks = [{"id": "a", "text": "text", "ticker": "A"}]
    query = {
        "id": "q",
        "query": "query",
        "expected_output": "answer",
        "filters": {"ticker": "B"},
        "relevant_ids": ["a"],
    }
    with pytest.raises(ValueError, match="violates"):
        validate_dataset(chunks, [query])
    query["relevant_ids"] = ["missing"]
    with pytest.raises(ValueError, match="unknown"):
        validate_dataset(chunks, [query])


def test_pilot_schema_and_actual_corpus_when_available():
    root = Path(__file__).resolve().parents[1]
    queries = read_jsonl(root / "data/evaluation/queries.jsonl")
    assert len(queries) == len({q["id"] for q in queries}) == 16
    assert {q["category"] for q in queries} == {
        "scope_sensitive",
        "exact_terms",
        "paraphrase",
        "numeric",
    }
    corpus = root / "data/processed/chunks.jsonl"
    if corpus.exists():
        validate_dataset(read_jsonl(corpus), queries)
    config = json.loads((root / "configs/experiment.json").read_text())
    assert config["candidate_k"] >= config["top_k"]

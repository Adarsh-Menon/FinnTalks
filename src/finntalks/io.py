"""Small, explicit artifact formats; no hidden experiment state."""

import hashlib
import json
from pathlib import Path


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_dataset(chunks, queries):
    if not chunks or not queries:
        raise ValueError("Corpus and evaluation set must both be nonempty")
    ids = {c["id"] for c in chunks}
    if len(ids) != len(chunks) or len({q["id"] for q in queries}) != len(queries):
        raise ValueError("Duplicate chunk or query IDs")
    by_id = {c["id"]: c for c in chunks}
    for chunk in chunks:
        if not chunk["text"].strip():
            raise ValueError(f"Empty text: {chunk['id']}")
    for query in queries:
        if not query["query"].strip() or not query["expected_output"].strip():
            raise ValueError(f"Missing query/reference: {query['id']}")
        if not query["relevant_ids"] or not set(query["relevant_ids"]) <= ids:
            raise ValueError(f"Missing or unknown relevance IDs: {query['id']}")
        filters = query["filters"]
        if not filters or not set(filters) <= {"ticker", "fiscal_year", "document_section"}:
            raise ValueError(f"Invalid metadata filters: {query['id']}")
        for cid in query["relevant_ids"]:
            if not all(by_id[cid].get(k) == v for k, v in filters.items()):
                raise ValueError(f"Reference violates query scope: {query['id']} / {cid}")

"""Optional OpenAI-backed DeepEval judging over saved retrieval results."""

import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from finntalks.io import fingerprint, read_jsonl, write_json, write_jsonl


def judge_run(run_dir, model="gpt-4.1-mini", threshold=0.7, workers=4, resume=False):
    if workers < 1:
        raise ValueError("workers must be positive")
    load_dotenv()
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("Set OPENAI_API_KEY in your environment or local .env, then rerun judge")
    os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
    os.environ.setdefault("CONFIDENT_AI_TELEMETRY_OPT_OUT", "YES")
    from deepeval.metrics import (
        ContextualPrecisionMetric,
        ContextualRecallMetric,
        ContextualRelevancyMetric,
    )
    from deepeval.test_case import LLMTestCase

    run_dir = Path(run_dir)
    output = run_dir / "deepeval.jsonl"
    status_path = run_dir / "judge_status.json"
    existing = {}
    if output.exists():
        if not resume:
            raise FileExistsError(f"Judge results already exist: {output}; use --resume")
        old_status = json.loads(status_path.read_text(encoding="utf-8"))
        if old_status.get("model") != model or old_status.get("threshold", threshold) != threshold:
            raise ValueError("Resume requires the same judge model and threshold")
        old_hash = old_status.get("retrievals_sha256")
        if old_hash and old_hash != fingerprint(run_dir / "retrievals.jsonl"):
            raise ValueError("Cannot resume after retrieval inputs changed")
        existing = {(r["query_id"], r["variant"]): r for r in read_jsonl(output)}
        if any(row["model"] != model for row in existing.values()):
            raise ValueError("Saved judge model differs from requested model")
    retrievals = read_jsonl(run_dir / "retrievals.jsonl")
    keys = {(r["query_id"], r["variant"]) for r in retrievals}
    if len(keys) != len(retrievals) or not set(existing) <= keys:
        raise ValueError("Duplicate or mismatched retrieval cases")
    rows = dict(existing)
    classes = {
        "contextual_precision": ContextualPrecisionMetric,
        "contextual_recall": ContextualRecallMetric,
        "contextual_relevancy": ContextualRelevancyMetric,
    }
    status = {
        "status": "running",
        "model": model,
        "threshold": threshold,
        "workers": workers,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "expected_metric_calls": len(retrievals) * len(classes),
        "retrievals_sha256": fingerprint(run_dir / "retrievals.jsonl"),
        "evaluation_source_sha256": fingerprint(__file__),
        "actual_output": "Placeholder; no answer-quality metrics are calculated",
    }
    write_json(status_path, status)

    # Standalone measure() is DeepEval's documented API. Fresh metrics isolate each case.
    def judge_case(retrieval):
        scope = ", ".join(f"{k}={v}" for k, v in retrieval["filters"].items())
        contexts = [
            f"[{h['ticker']} {h['fiscal_year']}; PDF page {h['page']}] {h['text']}"
            for h in retrieval["hits"]
        ]
        case = LLMTestCase(
            input=f"Scope: {scope}. Question: {retrieval['query']}",
            # No generator is evaluated. This explicit placeholder meets the SDK schema.
            actual_output="Retrieval-only evaluation; no answer generated.",
            expected_output=retrieval["expected_output"],
            retrieval_context=contexts,
        )
        row = {
            "query_id": retrieval["query_id"],
            "variant": retrieval["variant"],
            "model": model,
            "metrics": dict(
                existing.get((retrieval["query_id"], retrieval["variant"]), {}).get("metrics", {})
            ),
        }
        for name, metric_class in classes.items():
            if row["metrics"].get(name, {}).get("score") is not None:
                continue
            if not contexts:
                row["metrics"][name] = {"score": None, "error": "Empty retrieval context"}
                continue
            try:
                metric = metric_class(
                    model=model, threshold=threshold, include_reason=True, async_mode=False
                )
                metric.measure(case)
                row["metrics"][name] = {
                    "score": metric.score,
                    "reason": metric.reason,
                    "passed": metric.is_successful(),
                    "cost_usd": metric.evaluation_cost,
                }
            except Exception as exc:
                # Keep failed calls out of score averages; retain errors for audit.
                row["metrics"][name] = {"score": None, "error": type(exc).__name__}
        return row

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(judge_case, retrieval) for retrieval in retrievals]
        for number, future in enumerate(as_completed(futures), 1):
            row = future.result()
            rows[row["query_id"], row["variant"]] = row
            pending = output.with_suffix(".tmp")
            write_jsonl(pending, [rows[key] for key in sorted(rows)])
            pending.replace(output)
            print(
                f"Judged {number}/{len(retrievals)}: {row['query_id']} / {row['variant']}",
                flush=True,
            )
    succeeded = sum(
        m.get("score") is not None for row in rows.values() for m in row["metrics"].values()
    )
    write_json(
        run_dir / "judge_status.json",
        {
            **status,
            "status": "complete" if succeeded == len(rows) * len(classes) else "partial_failure",
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "successful_metric_calls": succeeded,
            "expected_metric_calls": len(rows) * len(classes),
            "actual_output": "Placeholder; no answer-quality metrics are calculated",
        },
    )
    return succeeded == len(rows) * len(classes)

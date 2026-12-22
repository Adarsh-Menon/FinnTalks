"""CLI commands are deliberately separate so judge calls can be rerun independently."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="FinnTalks retrieval experimentation")
    sub = parser.add_subparsers(dest="command", required=True)
    download = sub.add_parser("download", help="Download/cache public filing PDFs")
    download.add_argument("--manifest", default="configs/filings.json")
    ingest = sub.add_parser("ingest", help="Extract and chunk filings")
    ingest.add_argument("--manifest", default="configs/filings.json")
    ingest.add_argument("--output", default="data/processed/chunks.jsonl")
    ingest.add_argument("--chunk-words", type=int, default=150)
    ingest.add_argument("--overlap-words", type=int, default=30)
    run = sub.add_parser("run", help="Run all four retrieval variants and build graphs")
    run.add_argument("--config", default="configs/experiment.json")
    judge = sub.add_parser("judge", help="Use OpenAI through DeepEval (paid API calls)")
    judge.add_argument("run_dir", type=Path)
    judge.add_argument("--model", default=None)
    judge.add_argument("--workers", type=int, default=4)
    judge.add_argument("--resume", action="store_true", help="Reuse successful saved judge scores")
    report = sub.add_parser("report", help="Rebuild graphs and HTML from a saved run")
    report.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    if args.command == "download":
        from finntalks.ingestion import download as download_filings

        download_filings(args.manifest)
    elif args.command == "ingest":
        from finntalks.ingestion import ingest as ingest_filings

        chunks = ingest_filings(args.manifest, args.output, args.chunk_words, args.overlap_words)
        print(f"Wrote {len(chunks)} chunks to {args.output}")
    elif args.command == "run":
        from finntalks.experiment import run_experiment

        print(f"Report: {run_experiment(args.config) / 'report.html'}")
    elif args.command == "judge":
        from finntalks.evaluation import judge_run
        from finntalks.reporting import build_report

        config = json.loads((args.run_dir / "config.json").read_text(encoding="utf-8"))
        complete = judge_run(
            args.run_dir,
            args.model or config["judge_model"],
            config["judge_threshold"],
            workers=args.workers,
            resume=args.resume,
        )
        build_report(args.run_dir)
        if not complete:
            raise SystemExit("Some judge metrics failed; see deepeval.jsonl and judge_status.json")
    else:
        from finntalks.reporting import build_report

        build_report(args.run_dir)

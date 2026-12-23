"""Publication-friendly PNG/SVG plots plus a self-contained HTML audit report."""

import base64
import csv
import html
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from finntalks.io import read_jsonl
from finntalks.retrieval import VARIANTS

LABELS = ["Dense\nunfiltered", "Dense\nfiltered", "Hybrid\nunfiltered", "Hybrid\nfiltered"]
COLORS = ["#7886a1", "#3467c9", "#e4a34b", "#128a7d"]


def average(rows, variant, metric):
    values = [r[metric] for r in rows if r["variant"] == variant and r.get(metric) is not None]
    return float(np.mean(values)) if values else float("nan")


def build_report(run_dir):
    run_dir = Path(run_dir)
    rows = read_jsonl(run_dir / "metrics.jsonl")
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    comparisons = json.loads((run_dir / "comparisons.json").read_text(encoding="utf-8"))
    judge_status = json.loads((run_dir / "judge_status.json").read_text(encoding="utf-8"))
    graphs = run_dir / "figures"
    graphs.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "#ffffff",
            "axes.titleweight": "bold",
        }
    )
    figures = []

    def save(fig, name):
        fig.savefig(graphs / f"{name}.png", dpi=160, bbox_inches="tight")
        fig.savefig(graphs / f"{name}.svg", bbox_inches="tight")
        plt.close(fig)
        figures.append(name)

    k = config["top_k"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    for ax, metric, title in zip(
        axes,
        ["precision_at_k", "recall_at_k", "ndcg_at_k"],
        [f"Precision@{k}", f"Recall@{k}", f"nDCG@{k}"],
        strict=True,
    ):
        values = [average(rows, v, metric) for v in VARIANTS]
        bars = ax.bar(LABELS, values, color=COLORS, width=0.65)
        ax.bar_label(bars, fmt="%.2f", padding=3)
        ax.set(ylim=(0, 1.12), title=title)
    fig.suptitle("Retrieval quality | agent-authored pilot relevance labels", fontsize=14)
    save(fig, "retrieval_quality")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for ax, metric, title in zip(
        axes,
        ["scope_violation_rate", "fill_rate"],
        ["Out-of-scope results (lower is better)", "Top-k fill rate"],
        strict=True,
    ):
        bars = ax.bar(LABELS, [average(rows, v, metric) for v in VARIANTS], color=COLORS)
        ax.bar_label(bars, fmt="%.2f", padding=3)
        ax.set(ylim=(0, 1.12), title=title)
    save(fig, "scope_and_coverage")

    selected = [c for c in comparisons if c["metric"] == "ndcg_at_k"]
    fig, ax = plt.subplots(figsize=(11, 4), constrained_layout=True)
    for i, pair in enumerate(selected):
        ax.plot([pair["ci_low"], pair["ci_high"]], [i, i], color=COLORS[i], lw=4)
        ax.scatter([pair["mean_delta"]], [i], color=COLORS[i], s=80, zorder=3)
    ax.axvline(0, color="#555555", ls="--", lw=1)
    ax.set(
        yticks=range(len(selected)),
        yticklabels=[f"{c['right']} minus {c['left']}" for c in selected],
        xlabel=f"Mean nDCG@{k} difference; 95% paired query bootstrap interval",
        title="Paired effects on this pilot set",
    )
    save(fig, "paired_effects")

    ids = sorted({r["query_id"] for r in rows})
    lookup = {(r["query_id"], r["variant"]): r["ndcg_at_k"] for r in rows}
    matrix = np.array([[lookup[q, v] for v in VARIANTS] for q in ids])
    fig, ax = plt.subplots(figsize=(8, max(4, len(ids) * 0.31)), constrained_layout=True)
    im = ax.imshow(matrix, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    for i in range(len(ids)):
        for j in range(4):
            ax.text(
                j,
                i,
                f"{matrix[i, j]:.2f}",
                ha="center",
                va="center",
                color="white" if matrix[i, j] > 0.55 else "#172235",
                fontsize=8,
            )
    ax.set(
        xticks=range(4),
        xticklabels=LABELS,
        yticks=range(len(ids)),
        yticklabels=ids,
        title=f"Per-query nDCG@{k}: inspect improvements and regressions",
    )
    fig.colorbar(im, ax=ax, shrink=0.7)
    save(fig, "query_heatmap")

    categories = sorted({r["category"] for r in rows})
    fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
    x = np.arange(len(categories))
    for i, variant in enumerate(VARIANTS):
        values = [
            average([r for r in rows if r["category"] == c], variant, "ndcg_at_k")
            for c in categories
        ]
        ax.bar(x + (i - 1.5) * 0.2, values, width=0.2, color=COLORS[i], label=variant)
    ax.set(
        xticks=x,
        xticklabels=categories,
        ylim=(0, 1.2),
        ylabel=f"nDCG@{k}",
        title="Results by query category",
    )
    ax.legend(fontsize=8, ncol=2)
    save(fig, "query_categories")

    judge_html = (
        "<p>DeepEval has not run. No LLM judge scores are claimed. "
        "Configure OPENAI_API_KEY and run the judge command.</p>"
    )
    if (run_dir / "deepeval.jsonl").exists():
        judge_rows = read_jsonl(run_dir / "deepeval.jsonl")
        metrics = ["contextual_precision", "contextual_recall", "contextual_relevancy"]
        fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
        for ax, metric in zip(axes, metrics, strict=True):
            flattened = [
                {"variant": row["variant"], metric: row["metrics"][metric]["score"]}
                for row in judge_rows
            ]
            bars = ax.bar(LABELS, [average(flattened, v, metric) for v in VARIANTS], color=COLORS)
            ax.bar_label(bars, fmt="%.2f", padding=3)
            ax.set(ylim=(0, 1.1), title=metric.replace("_", " ").title())
        fig.suptitle(f"DeepEval | {judge_status['model']} | {judge_status['status']}")
        save(fig, "deepeval")
        judge_html = f"<p>Judge status: {html.escape(judge_status['status'])}. "
        judge_html += (
            "Failed calls are excluded from means; inspect deepeval.jsonl for reasons.</p>"
        )
        judge_summary = []
        for variant in VARIANTS:
            variant_rows = [r for r in judge_rows if r["variant"] == variant]
            for metric in metrics:
                scored = [
                    r["metrics"][metric]
                    for r in variant_rows
                    if r["metrics"][metric].get("score") is not None
                ]
                judge_summary.append(
                    {
                        "variant": variant,
                        "metric": metric,
                        "mean_score": float(np.mean([m["score"] for m in scored]))
                        if scored
                        else None,
                        "scored_cases": len(scored),
                        "expected_cases": manifest["queries"],
                        "passed_cases": sum(m.get("passed", False) for m in scored),
                        "recorded_cost_usd": sum(m.get("cost_usd") or 0 for m in scored),
                    }
                )
        with (run_dir / "deepeval_summary.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(judge_summary[0]))
            writer.writeheader()
            writer.writerows(judge_summary)
        judge_html += (
            "<table><tr><th>Variant</th><th>Metric</th><th>Mean</th><th>Coverage</th></tr>"
        )
        for row in judge_summary:
            score = f"{row['mean_score']:.3f}" if row["mean_score"] is not None else "n/a"
            judge_html += (
                f"<tr><td>{row['variant']}</td><td>{row['metric']}</td>"
                f"<td>{score}</td><td>{row['scored_cases']}/{row['expected_cases']}</td></tr>"
            )
        judge_html += (
            "</table><p>Recorded costs exclude failed calls and provider billing adjustments.</p>"
        )
        judge_html += "<details><summary>Read the judge's scores and explanations</summary>"
        for row in judge_rows:
            title = html.escape(f"{row['query_id']} / {row['variant']}")
            judge_html += f"<details><summary>{title}</summary>"
            for metric, result in row["metrics"].items():
                reason = html.escape(result.get("reason") or result.get("error") or "No reason")
                judge_html += f"<p><b>{metric}: {result.get('score')}</b><br>{reason}</p>"
            judge_html += "</details>"
        judge_html += "</details>"

    with (run_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metrics = [
        "precision_at_k",
        "recall_at_k",
        "ndcg_at_k",
        "mrr_at_k",
        "scope_violation_rate",
        "fill_rate",
        "search_ms",
    ]
    summary = [
        {"variant": variant, **{m: average(rows, variant, m) for m in metrics}}
        for variant in VARIANTS
    ]
    with (run_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    table = "<table><tr><th>Variant</th>" + "".join(f"<th>{m}</th>" for m in metrics) + "</tr>"
    for row in summary:
        table += (
            f"<tr><td>{row['variant']}</td>"
            + "".join(f"<td>{row[m]:.3f}</td>" for m in metrics)
            + "</tr>"
        )
    table += "</table>"
    images = "".join(
        '<img alt="'
        + name.replace("_", " ")
        + '" src="data:image/png;base64,'
        + base64.b64encode((graphs / f"{name}.png").read_bytes()).decode()
        + '">'
        for name in figures
    )
    evidence = ""
    for row in sorted(
        read_jsonl(run_dir / "retrievals.jsonl"), key=lambda r: (r["query_id"], r["variant"])
    ):
        title = f"{row['query_id']} / {row['variant']} - {row['query']}"
        evidence += f"<details><summary>{html.escape(title)}</summary>"
        evidence += f"<p>Scope: {html.escape(json.dumps(row['filters']))}</p><ol>"
        for hit in row["hits"]:
            evidence += f"<li><b>{html.escape(hit['id'])}</b> {html.escape(hit['text'])}</li>"
        evidence += "</ol></details>"
    document = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<title>FinnTalks retrieval experiment</title><style>
body{{font:16px system-ui,sans-serif;color:#172235;background:#f3f6fa;margin:0}}
main{{max-width:1180px;margin:auto;padding:40px}} h1{{font-size:36px;margin-bottom:8px}}
.note{{background:#fff3d8;padding:18px;border-left:4px solid #d99b2b}}
img{{width:100%;background:white;margin:20px 0;border-radius:10px}}
table{{border-collapse:collapse;font-size:12px;display:block;overflow:auto;background:white}}
td,th{{padding:10px;text-align:left;border-bottom:1px solid #dbe2ed}}
details{{padding:12px;background:white;margin:8px 0}}li{{margin:12px 0;line-height:1.5}}
summary{{cursor:pointer}} .meta{{color:#56657a}} code{{background:#e5eaf2;padding:3px}}
</style><main><p class="meta">FINNTALKS / RETRIEVAL LAB</p>
<h1>Does scope change the answer?</h1>
<p>{manifest["queries"]} pilot queries · {manifest["chunks"]} chunks
· 4 retrieval variants · k={k}</p>
<p class="note">Real public filings. Agent-authored relevance labels require independent review.
This is a small, purposively selected pilot, not universal proof that one search method is better.
Recall is relative to known labeled passages; judgments are not exhaustive.</p>
<h2>Summary</h2>{table}<h2>DeepEval</h2>{judge_html}
<p>Scope compliance is not relevance. Filters encode known application context.
Search timings exclude embedding and model loading. Bootstrap intervals describe these paired
queries, not the population of all finance questions; related queries are not independent.</p>
{images}<h2>Inspect retrieved evidence</h2>{evidence}
<p class="meta">Run {html.escape(manifest["run_id"])}
· Model: {html.escape(config["dense_model"])}</p>
</main></html>"""
    (run_dir / "report.html").write_text(document, encoding="utf-8")
    return run_dir / "report.html"

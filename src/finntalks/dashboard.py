"""Interactive Streamlit workbench for saved experiments and live query comparisons."""

import json
import os
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from finntalks.dashboard_data import (
    COLORS,
    NAMES,
    ROOT,
    available_runs,
    compare_query,
    load_run,
    prepare_index,
    save_playground,
)
from finntalks.io import read_jsonl
from finntalks.retrieval import VARIANTS, scope_matches


@st.cache_resource(show_spinner=False, max_entries=3)
def cached_index(run_dir, corpus_stamp, embedding_stamp):
    return prepare_index(run_dir)


@st.cache_resource(show_spinner=False, max_entries=2)
def cached_model(name, revision):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name, revision=revision, device="cpu")


def bars(rows, metric, title, bounded=True):
    frame = pd.DataFrame(rows)
    if frame.empty or metric not in frame or frame[metric].notna().sum() == 0:
        st.info(f"No scores available for {title.lower()}.")
        return
    frame = frame.dropna(subset=[metric]).copy()
    frame["Method"] = frame["variant"].map(NAMES)
    chart = (
        alt.Chart(frame)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X(
                "Method:N", sort=list(NAMES.values()), axis=alt.Axis(labelAngle=-15), title=None
            ),
            y=alt.Y(
                f"mean({metric}):Q",
                title=title,
                scale=alt.Scale(domain=[0, 1]) if bounded else alt.Undefined,
            ),
            color=alt.Color(
                "Method:N", scale=alt.Scale(domain=list(NAMES.values()), range=COLORS), legend=None
            ),
            tooltip=[
                alt.Tooltip("Method:N"),
                alt.Tooltip(f"mean({metric}):Q", title=title, format=".3f"),
                alt.Tooltip(f"count({metric}):Q", title="Scored cases"),
            ],
        )
        .properties(height=245, title=title)
    )
    st.altair_chart(chart, use_container_width=True)


def judge_charts(judge_rows):
    flat = [
        {"variant": row["variant"], **{k: m.get("score") for k, m in row["metrics"].items()}}
        for row in judge_rows
    ]
    for col, metric, title in zip(
        st.columns(3),
        ["contextual_precision", "contextual_recall", "contextual_relevancy"],
        ["Contextual precision", "Contextual recall", "Contextual relevancy"],
        strict=True,
    ):
        with col:
            bars(flat, metric, title)
    successful = sum(m.get("score") is not None for r in judge_rows for m in r["metrics"].values())
    st.caption(
        f"{successful} successful metric scores in the selected cases. "
        "Missing/failed scores are excluded, not counted as zero."
    )


def show_hits(hits, filters, gold_ids=()):
    if not hits:
        st.info("No passages matched this scope.")
    for rank, hit in enumerate(hits, 1):
        scope = "IN SCOPE" if scope_matches(hit, filters) else "OUT OF SCOPE"
        label = " · labeled relevant" if hit["id"] in gold_ids else ""
        with st.expander(
            f"{rank}. {hit['ticker']} · PDF p.{hit['page']} · {scope}{label}", expanded=rank == 1
        ):
            st.caption(
                f"{hit['id']} · {hit.get('document_section', 'Unknown')} "
                f"· retrieval score {hit['score']:.4f}"
            )
            st.text(hit["text"])
            if hit.get("source", "").startswith("https://"):
                st.markdown(f"[Open source PDF]({hit['source']}#page={hit['page']})")


def overview(bundle, run_dir):
    st.header("Experiment overview")
    manifest, config = bundle["manifest"], bundle["config"]
    counts = st.columns(4)
    for col, label, value in zip(
        counts,
        ["Queries", "Document chunks", "Retrieval methods", "Top-k"],
        [manifest["queries"], manifest["chunks"], 4, config["top_k"]],
        strict=True,
    ):
        col.metric(label, value)
    st.caption("Public-filing pilot · agent-authored relevance labels · not a held-out benchmark")
    categories = sorted({r["category"] for r in bundle["metrics"]})
    selected = st.multiselect("Query categories", categories, default=categories)
    rows = [r for r in bundle["metrics"] if r["category"] in selected]
    ids = {r["query_id"] for r in rows}
    if not rows:
        st.info("Select at least one category to see results.")
        return
    st.subheader("Retrieval quality")
    for col, metric, title in zip(
        st.columns(3),
        ["precision_at_k", "recall_at_k", "ndcg_at_k"],
        ["Precision@k", "Recall@k", "nDCG@k"],
        strict=True,
    ):
        with col:
            bars(rows, metric, title)
    a, b = st.columns(2)
    with a:
        bars(rows, "scope_violation_rate", "Out-of-scope rate ↓")
    with b:
        bars(rows, "fill_rate", "Top-k fill rate")
    st.caption(
        "Scope compliance is not relevance. Recall uses known labeled passages; "
        "unlabeled relevant passages may be missed by these reference metrics."
    )
    st.subheader("DeepEval · OpenAI judge")
    st.caption(
        f"Run status: {bundle['judge_status']['status']} · "
        f"Judge: {bundle['judge_status'].get('model', config['judge_model'])}"
    )
    judge_rows = [r for r in bundle["deepeval"] if r["query_id"] in ids]
    if judge_rows:
        judge_charts(judge_rows)
    else:
        st.info("No DeepEval scores saved for this selection.")
    st.subheader("Where methods improve or regress")
    frame = pd.DataFrame(rows)
    frame["Method"] = frame["variant"].map(NAMES)
    chart = (
        alt.Chart(frame)
        .mark_rect()
        .encode(
            x=alt.X("Method:N", sort=list(NAMES.values()), title=None),
            y=alt.Y("query_id:N", title=None),
            color=alt.Color(
                "ndcg_at_k:Q", scale=alt.Scale(domain=[0, 1], scheme="tealblues"), title="nDCG@k"
            ),
            tooltip=["query_id", "Method", alt.Tooltip("ndcg_at_k", format=".3f")],
        )
        .properties(height=max(180, 28 * len(ids)))
    )
    st.altair_chart(chart, use_container_width=True)
    with st.expander("Paired effects and uncertainty — full benchmark"):
        st.caption(
            "95% paired query-bootstrap intervals; related queries may understate uncertainty. "
            "These full-run comparisons do not change with the category selection above."
        )
        st.dataframe(pd.DataFrame(bundle["comparisons"]), use_container_width=True, hide_index=True)
    st.subheader("Export results")
    for col, name, label in zip(
        st.columns(3),
        ["report.html", "metrics.csv", "deepeval_summary.csv"],
        ["Download full report", "Retrieval CSV", "DeepEval CSV"],
        strict=True,
    ):
        path = Path(run_dir) / name
        if path.exists():
            col.download_button(
                label,
                path.read_bytes(),
                file_name=name,
                mime="text/html" if name.endswith("html") else "text/csv",
            )


def query_lab(bundle, run_dir):
    st.header("Query lab")
    st.write("Ask one question. Compare dense and hybrid retrieval with and without your scope.")
    config = bundle["config"]
    corpus = Path(config["corpus"])
    if not corpus.is_absolute():
        corpus = ROOT / corpus
    embedding = Path(run_dir) / "embeddings.npz"
    try:
        index = cached_index(str(run_dir), corpus.stat().st_mtime_ns, embedding.stat().st_mtime_ns)
    except (OSError, ValueError, KeyError) as exc:
        st.error(str(exc))
        return
    examples = {q["id"]: q for q in bundle["queries"]}
    example = st.selectbox(
        "Start from a benchmark question",
        ["Custom question", *examples],
        key=f"example_{Path(run_dir).name}",
    )
    seed = examples.get(example, {})
    prefix = f"{Path(run_dir).name}_{example}"
    tickers = sorted({c["ticker"] for c in index.chunks})
    years = sorted({c["fiscal_year"] for c in index.chunks})
    with st.form(f"search_{prefix}"):
        query = st.text_area(
            "Question",
            value=seed.get("query", ""),
            height=85,
            placeholder="How can supplier shortages affect operations?",
        )
        a, b = st.columns(2)
        ticker = a.selectbox(
            "Target company",
            tickers,
            index=tickers.index(seed.get("filters", {}).get("ticker", tickers[0])),
        )
        year = b.selectbox(
            "Fiscal year",
            years,
            index=years.index(seed.get("filters", {}).get("fiscal_year", years[0])),
        )
        top_k = a.slider("Results per method (top-k)", 1, 20, config["top_k"])
        candidates = b.slider("Candidates per hybrid branch", 5, 100, config["candidate_k"], 5)
        reference = st.text_area(
            "Expected answer (optional; required for DeepEval)",
            value=seed.get("expected_output", ""),
            height=90,
        )
        submitted = st.form_submit_button("Compare all four methods", type="primary")
    result_key = f"result_{Path(run_dir).name}"
    if submitted:
        if not query.strip() or candidates < top_k:
            st.error("Enter a question and use a candidate depth at least as large as top-k.")
        else:
            try:
                with st.spinner("Loading the embedding model and comparing retrieval methods…"):
                    model = cached_model(config["dense_model"], config.get("dense_revision"))
                    result = compare_query(
                        index,
                        model,
                        query,
                        {"ticker": ticker, "fiscal_year": year},
                        top_k,
                        candidates,
                        config["rrf_constant"],
                        reference,
                        bundle["queries"],
                    )
                    saved = save_playground(result, run_dir)
                    st.session_state[result_key] = {"result": result, "path": str(saved)}
            except Exception as exc:
                st.error(
                    f"Search could not complete ({type(exc).__name__}). "
                    "Check the corpus, saved embeddings and local model availability."
                )
    current = st.session_state.get(result_key)
    if not current:
        st.info("Choose an example or enter your own question, then compare methods.")
        return
    result = current["result"]
    st.subheader("Last submitted comparison")
    st.write(result["query"])
    st.caption(
        f"Scope: {result['filters']['ticker']} / {result['filters']['fiscal_year']} · "
        f"k={result['top_k']} · candidates={result['candidate_k']} · "
        f"query encoding {result['encoding_ms']:.0f} ms"
    )
    a, b = st.columns(2)
    with a:
        bars(result["metrics"], "scope_violation_rate", "Out-of-scope rate ↓")
    with b:
        bars(result["metrics"], "search_ms", "Search time (ms)", bounded=False)
    if result["known_query_id"]:
        st.caption(f"Known relevance labels: {result['known_query_id']}")
        bars(result["metrics"], "ndcg_at_k", "nDCG@k")
    else:
        st.info(
            "This custom question has no relevance labels. Scope and timing are measured; "
            "precision/recall/nDCG are not inferred."
        )
    st.caption("Search time excludes embedding. Cosine and RRF scores use different scales.")
    for col, family in zip(st.columns(2), ["dense", "hybrid"], strict=True):
        with col:
            st.subheader(family.title())
            for row in result["retrievals"]:
                if row["variant"].startswith(family):
                    st.markdown(f"**{NAMES[row['variant']]}**")
                    show_hits(row["hits"], row["filters"])
    st.download_button(
        "Download this comparison",
        json.dumps(result, indent=2),
        file_name="query-comparison.json",
        mime="application/json",
    )
    st.subheader("Evaluate this question with DeepEval")
    st.caption(
        "Uses OpenAI and incurs API charges: 4 cases × 3 metrics. "
        "Your question, expected answer and retrieved public passages are sent to the judge."
    )
    load_dotenv(ROOT / ".env")
    key_present = bool(os.getenv("OPENAI_API_KEY"))
    path = Path(current["path"])
    status = json.loads((path / "judge_status.json").read_text())
    if not result["reference"]:
        st.info("Add an expected answer and submit the comparison to enable DeepEval.")
    if not key_present:
        st.info("Configure OPENAI_API_KEY in the local .env file to enable judging.")
    if st.button(
        "Run DeepEval on this comparison",
        type="primary",
        disabled=not (key_present and result["reference"]) or status["status"] == "complete",
    ):
        try:
            from finntalks.evaluation import judge_run

            with st.spinner("Judging four retrieval methods. Scores are saved as they complete…"):
                # The exported Windows trust store is local and retains certificate verification.
                ca_file = ROOT / ".venv/system-ca.pem"
                if os.name == "nt" and ca_file.exists():
                    os.environ.setdefault("SSL_CERT_FILE", str(ca_file))
                complete = judge_run(
                    path,
                    model=config["judge_model"],
                    threshold=config["judge_threshold"],
                    workers=4,
                    resume=(path / "deepeval.jsonl").exists(),
                )
            if complete:
                st.success("All 12 DeepEval measurements completed.")
            else:
                st.warning("Some measurements failed. Click again to retry only failed scores.")
        except Exception as exc:
            st.error(
                f"DeepEval could not complete ({type(exc).__name__}). "
                "Check the API configuration and connection, then retry."
            )
    if (path / "deepeval.jsonl").exists():
        judge_rows = read_jsonl(path / "deepeval.jsonl")
        judge_charts(judge_rows)
        show_judge_reasons(judge_rows)


def show_judge_reasons(rows):
    for row in rows:
        with st.expander(f"Judge explanations · {NAMES[row['variant']]}"):
            for name, metric in row["metrics"].items():
                st.markdown(f"**{name.replace('_', ' ').title()}: {metric.get('score')}**")
                st.write(metric.get("reason") or metric.get("error") or "No explanation saved")


def evidence(bundle):
    st.header("Evidence & judge explanations")
    queries = {q["id"]: q for q in bundle["queries"]}
    query_id = st.selectbox("Benchmark question", list(queries))
    query = queries[query_id]
    st.write(query["query"])
    st.caption(f"Scope: {json.dumps(query['filters'])}")
    with st.expander("Expected answer and labeled passages"):
        st.write(query["expected_output"])
        st.code("\n".join(query["relevant_ids"]))
    variants = st.multiselect(
        "Methods to inspect", list(VARIANTS), default=list(VARIANTS), format_func=lambda v: NAMES[v]
    )
    for variant in variants:
        st.subheader(NAMES[variant])
        retrieval = next(
            (
                r
                for r in bundle["retrievals"]
                if r["query_id"] == query_id and r["variant"] == variant
            ),
            None,
        )
        if retrieval:
            show_hits(retrieval["hits"], query["filters"], query["relevant_ids"])
        show_judge_reasons(
            [r for r in bundle["deepeval"] if r["query_id"] == query_id and r["variant"] == variant]
        )


def simulation(bundle, run_dir):
    import numpy as np

    from finntalks.retrieval import tokenize

    st.header("How search works — step by step")
    st.write(
        "Follow the same question through keyword search, semantic search, hybrid search, "
        "and company filtering. These are real rankings from your filing corpus."
    )
    examples = {q["id"]: q for q in bundle["queries"]}
    chosen = st.selectbox("Question to simulate", list(examples))
    question = examples[chosen]
    st.info(f"Question: {question['query']}\n\nTarget scope: {question['filters']}")
    config = bundle["config"]
    try:
        corpus = ROOT / config["corpus"]
        index = cached_index(
            str(run_dir),
            corpus.stat().st_mtime_ns,
            (Path(run_dir) / "embeddings.npz").stat().st_mtime_ns,
        )
        with np.load(Path(run_dir) / "embeddings.npz", allow_pickle=False) as stored:
            vector = stored["queries"][list(examples).index(chosen)]
    except (OSError, ValueError, KeyError) as exc:
        st.error(str(exc))
        return
    scores = index.bm25.get_scores(tokenize(question["query"]))
    ordered = sorted(
        (i for i, score in enumerate(scores) if score > 0), key=lambda i: (-scores[i], i)
    )[: config["top_k"]]
    keyword = [{**index.chunks[i], "score": float(scores[i])} for i in ordered]
    results = [keyword]
    for variant in ["dense_unfiltered", "hybrid_unfiltered", "hybrid_filtered"]:
        results.append(
            index.search(
                question["query"],
                vector,
                question["filters"],
                variant,
                config["top_k"],
                config["candidate_k"],
                config["rrf_constant"],
            )
        )
    labels = ["1 · Keywords", "2 · Semantic", "3 · Both (hybrid)", "4 · Filtered hybrid"]
    stage = st.radio("Simulation stage", labels, horizontal=True)
    number = labels.index(stage)
    explanations = [
        "Keyword search (BM25) rewards matching words and identifiers. It is lexical matching, "
        "not a strict exact-phrase search. It can miss a passage that uses different words.",
        "Semantic search ranks passages by embedding similarity. It can find related meaning "
        "without the same words, but a similar passage may belong to the wrong company.",
        "Hybrid search combines the keyword and semantic candidate rankings using reciprocal "
        "rank fusion (RRF). A passage appearing high in both lists gets contributions from both. "
        "Raw BM25 and cosine scores are not added together.",
        "The scope filter removes ineligible companies/years BEFORE either branch selects its "
        "candidates. Both eligible rankings are then fused again. This can surface passages "
        "that were absent from the unfiltered top results; it is not just deleting visible rows.",
    ]
    st.subheader(stage)
    st.write(explanations[number])
    if number == 0:
        st.caption("Query tokens: " + " · ".join(tokenize(question["query"])))
    if number == 2:
        st.code(
            f"RRF score = 1 / ({config['rrf_constant']} + keyword rank)"
            f" + 1 / ({config['rrf_constant']} + semantic rank)"
        )
        st.caption("A branch contributes only when the passage is in that branch's candidate list.")
    selected = results[number]
    wrong = sum(not scope_matches(h, question["filters"]) for h in selected)
    a, b = st.columns(2)
    a.metric("Returned passages", len(selected))
    b.metric("Out-of-scope passages", wrong)
    show_hits(selected, question["filters"], question["relevant_ids"])
    st.subheader("Compare the stages")
    comparison = []
    for label, hits in zip(labels, results, strict=True):
        for rank, hit in enumerate(hits, 1):
            comparison.append(
                {
                    "Stage": label,
                    "Rank": rank,
                    "Passage": hit["id"],
                    "Company": hit["ticker"],
                    "In scope": scope_matches(hit, question["filters"]),
                    "Labeled relevant": hit["id"] in question["relevant_ids"],
                }
            )
    st.dataframe(pd.DataFrame(comparison), use_container_width=True, hide_index=True)
    st.caption(
        "Being in scope does not guarantee relevance. Labels are the pilot's known "
        "relevant passages; they are not exhaustive. No OpenAI calls are made here."
    )


def main():
    st.set_page_config(page_title="FinnTalks · Retrieval Lab", page_icon="📊", layout="wide")
    st.title("FinnTalks / Retrieval Lab")
    st.caption("Explore the evidence behind filtered, dense and hybrid search.")
    runs = available_runs()
    if not runs:
        st.info(
            "No completed retrieval runs found. Create the first experiment to populate the UI."
        )
        st.code("python -m finntalks download\npython -m finntalks ingest\npython -m finntalks run")
        return
    with st.sidebar:
        st.header("Workspace")
        run_dir = st.selectbox("Experiment run", runs, format_func=lambda p: p.name)
        page = st.radio(
            "Explore",
            ["Overview", "Search simulation", "Query lab", "Evidence & judges", "Run details"],
        )
        st.button("Refresh saved results")
        st.caption(
            "Browsing saved results is free. Query search runs locally. "
            "OpenAI is used only when you click the DeepEval button."
        )
    try:
        bundle = load_run(run_dir)
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Could not read this run: {exc}")
        return
    if page == "Overview":
        overview(bundle, run_dir)
    elif page == "Search simulation":
        simulation(bundle, run_dir)
    elif page == "Query lab":
        query_lab(bundle, run_dir)
    elif page == "Evidence & judges":
        evidence(bundle)
    else:
        st.header("Run details")
        st.write("Use these saved settings and fingerprints to trace the experiment.")
        with st.expander("Experiment settings", expanded=True):
            st.json(bundle["config"])
        with st.expander("Source and environment manifest"):
            st.json(bundle["manifest"])
        with st.expander("DeepEval execution status", expanded=True):
            st.json(bundle["judge_status"])
        st.info(
            "Pilot labels require independent review. A high judge score does not guarantee "
            "correct company attribution; compare it with the scope violation rate."
        )

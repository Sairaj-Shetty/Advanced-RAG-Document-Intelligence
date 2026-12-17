"""Evaluation Dashboard: execute the labelled evaluation and browse results."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import get_client, page_header, render_error, ui_setup  # noqa: E402

ui_setup("Evaluation Dashboard — RAG Document Intel")

CONFIGS = [
    ("fixed_dense", "Fixed chunking + dense retrieval"),
    ("recursive_hybrid", "Recursive chunking + hybrid fusion"),
    ("recursive_hybrid_rerank", "Recursive chunking + hybrid + reranker"),
    ("structure_hybrid_rerank", "Structure-aware chunking + hybrid + reranker"),
]


def render() -> None:
    page_header(
        "Evaluation Dashboard",
        "Executes the labelled dataset (data/eval/dataset) against multiple "
        "retrieval/chunking configurations. Every displayed number is measured "
        "at run time — no pre-recorded scores.",
    )
    client = get_client()

    with st.expander("What is measured", expanded=False):
        st.markdown(
            """
- **P@k / R@k (anchors)** – precision and recall of retrieved chunks against
  document/page/anchor labels.
- **Hit@k / doc recall** – whether any relevant chunk appears / how many
  expected documents are covered.
- **Faithfulness** – share of answer sentences that are grounded in the cited
  evidence text.
- **Answer relevance** – embedding cosine between question and answer.
- **Citation correctness** – citations must resolve to supporting evidence.
- **Abstention accuracy** – unanswerable questions must be refused, answerable
  ones must not.
- **Latency p50/p95** – wall-clock end-to-end per question.

Answer-level metrics in this deployment use the offline extractive engine
(provider = `extractive`); an LLM judge is optional and is documented in
docs/EVALUATION.md together with its limitations.
            """
        )

    st.subheader("Run evaluation")
    selected = []
    cols = st.columns(2)
    for i, (name, desc) in enumerate(CONFIGS):
        with cols[i % 2]:
            if st.checkbox(desc, value=True, key=f"cfg_{name}"):
                selected.append(name)
    run_name = st.text_input("Run name (optional)", placeholder="my-run")
    if st.button("▶ Run evaluation", type="primary", disabled=not selected):
        try:
            with st.spinner(
                "Re-indexing per chunking strategy and executing all questions "
                "(this can take a few minutes)..."
            ):
                run = client.eval_start(run_name or None, selected)
            st.success(f"Run `{run['name']}` completed with status **{run['status']}**.")
            st.session_state["selected_run"] = run["id"]
        except Exception as exc:  # noqa: BLE001
            render_error(exc)

    st.divider()
    st.subheader("Runs")
    try:
        runs = client.eval_runs()["items"]
    except Exception as exc:  # noqa: BLE001
        render_error(exc)
        return
    if not runs:
        st.info("No evaluation runs yet.")
        return

    labels = [f"{r['name']}  ({r['status']}, {r['created_at'][:19]})" for r in runs]
    default_idx = 0
    if st.session_state.get("selected_run"):
        for i, r in enumerate(runs):
            if r["id"] == st.session_state["selected_run"]:
                default_idx = i
    choice = st.selectbox("Run", labels, index=default_idx)
    run = runs[labels.index(choice)]

    if run["status"] != "completed":
        st.warning(f"Run status: {run['status']} — {run.get('error_message') or ''}")
        return

    try:
        report = client.eval_report(run["id"])["markdown"]
    except Exception as exc:  # noqa: BLE001
        render_error(exc)
        return

    st.markdown(report)

    with st.expander("Per-question results", expanded=False):
        config_name = st.selectbox(
            "Configuration",
            [c["name"] for c in (run.get("config") or {}).get("configs", [])],
        )
        try:
            results = client.eval_results(run["id"], config_name)["items"]
        except Exception as exc:  # noqa: BLE001
            render_error(exc)
            return
        rows = []
        for r in results:
            rows.append(
                {
                    "id": r["question_id"],
                    "type": r.get("type"),
                    "answerable": r.get("answerable"),
                    "P@k": r.get("retrieval", {}).get("precision_at_k"),
                    "R@k": r.get("retrieval", {}).get("recall_at_k"),
                    "faith": r.get("answer_metrics", {}).get("faithfulness"),
                    "abstained": r.get("insufficient"),
                    "abstain_ok": r.get("answer_metrics", {}).get("abstention_correct"),
                    "latency_ms": r.get("latency_ms"),
                    "answer": (r.get("answer") or "")[:160],
                }
            )
        st.dataframe(rows, use_container_width=True, hide_index=True)

        worst = sorted(
            [r for r in results if r.get("answerable")],
            key=lambda r: r.get("retrieval", {}).get("recall_at_k", 0),
        )[:5]
        if worst:
            st.markdown("**Lowest-recall answerable questions**")
            for r in worst:
                st.markdown(
                    f"- `{r['question_id']}` R@k={r['retrieval']['recall_at_k']:.2f} — {r['question']}"
                )


if __name__ == "__main__":
    render()

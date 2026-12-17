"""Markdown report generation for evaluation runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _fmt(value: float) -> str:
    return f"{value:.3f}"


def render_report(run_data: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append(f"# Evaluation report: {run_data.get('run_name', 'unnamed')}")
    lines.append("")
    lines.append(f"* Dataset: `{run_data.get('dataset_path', '')}` "
                 f"({run_data.get('dataset_size', 0)} questions)")
    lines.append(f"* Provider: `{run_data.get('provider', 'extractive')}`")
    lines.append(f"* Generated: {run_data.get('generated_at', '')}")
    lines.append("")
    lines.append(
        "All numbers below were produced by executing the pipeline on the labelled "
        "dataset; retrieval metrics are computed against document/anchor labels, "
        "faithfulness is measured by grounding answer sentences in the cited "
        "evidence text, and latencies are wall-clock measurements."
    )
    lines.append("")

    rows = run_data.get("results", [])
    if not rows:
        lines.append("_No results._")
        return "\n".join(lines)

    header = (
        "| Config | Chunking | Retrieval | P@k | R@k (anchors) | Hit@k | Doc recall | "
        "Faithfulness | Ans. relevance | Query coverage | Citation corr. | "
        "Abstention acc. | Latency p50 (ms) | Latency p95 (ms) |"
    )
    sep = "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"
    lines.append(header)
    lines.append(sep)
    for row in rows:
        s = row["summary"]
        m = s["metrics"]
        chunking = s["chunking"]["strategy"]
        lines.append(
            f"| {s['config']} | {chunking} | {s['retrieval_config']} "
            f"| {_fmt(m['precision_at_k'])} | {_fmt(m['recall_at_k'])} "
            f"| {_fmt(m['hit_at_k'])} | {_fmt(m['doc_recall_at_k'])} "
            f"| {_fmt(m['faithfulness'])} | {_fmt(m['answer_relevance'])} "
            f"| {_fmt(m['query_term_coverage'])} | {_fmt(m['citation_correctness'])} "
            f"| {_fmt(s['abstention_accuracy'])} "
            f"| {_fmt(s['latency_ms']['p50'])} | {_fmt(s['latency_ms']['p95'])} |"
        )
    lines.append("")

    # per-question-type breakdown
    lines.append("## Retrieval recall by question type")
    lines.append("")
    types = sorted({pq["type"] for row in rows for pq in row["per_question"]})
    lines.append("| Config | " + " | ".join(types) + " |")
    lines.append("|---" * (len(types) + 1) + "|")
    for row in rows:
        cells = []
        for t in types:
            vals = [
                pq["retrieval"]["recall_at_k"]
                for pq in row["per_question"]
                if pq["type"] == t
            ]
            cells.append(_fmt(sum(vals) / len(vals)) if vals else "-")
        lines.append(f"| {row['summary']['config']} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append(
        "_Metric definitions: see `docs/EVALUATION.md`. LLM-as-judge scores are "
        "not included; deterministic metrics only._"
    )
    return "\n".join(lines)


def save_run_files(run_data: dict[str, Any], results_dir: str | Path) -> dict[str, Path]:
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    name = run_data.get("run_name") or "run"
    json_path = results_dir / f"{name}.json"
    md_path = results_dir / f"{name}.md"
    json_path.write_text(json.dumps(run_data, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(render_report(run_data), encoding="utf-8")
    return {"json": json_path, "markdown": md_path}

"""RAG Document Intelligence Platform - Streamlit entry point (Overview page).

Run with:  streamlit run frontend/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import get_client, page_header, render_error, ui_setup  # noqa: E402

ui_setup("RAG Document Intelligence — Overview")


def render() -> None:
    page_header(
        "Document Intelligence Platform",
        "Upload documents, index them, ask grounded questions with citations, "
        "compare documents and run the reproducible evaluation.",
    )
    client = get_client()

    try:
        health = client.health()
    except Exception as exc:  # noqa: BLE001
        render_error(exc)
        st.info(
            "Start the backend first:\n\n"
            "`uvicorn ragdoc.api.app:app --host 0.0.0.0 --port 8000`"
        )
        return

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Backend", health["status"])
    c2.metric("Indexed documents", health.get("corpus_documents", "—"))
    c3.metric("Vector index size", health.get("vector_store_count", "—"))
    c4.metric("Embedding model", "ready" if health.get("embedding_model_ready") else "missing")
    c5.metric("LLM provider", health.get("llm_provider", "—"))

    if health.get("llm_provider") == "extractive":
        st.info(
            "Running with the **offline extractive answer engine** (no API key configured). "
            "Set `OPENAI_API_KEY` (or any OpenAI-compatible endpoint) to enable LLM answers — "
            "see Settings."
        )

    left, right = st.columns(2)
    with left:
        st.subheader("Pipeline")
        st.markdown(
            """
1. **Ingest** – PDF / DOCX / TXT / CSV validation, magic-byte checks, SHA-256
   de-duplication, metadata and page-level extraction.
2. **Chunk** – fixed-size, recursive or structure-aware strategies with overlap;
   every chunk keeps document, page, section and offsets.
3. **Embed** – all-MiniLM-L6-v2 (ONNX, local) → persisted in **ChromaDB**;
   metadata lives in **PostgreSQL**.
4. **Retrieve** – hybrid of dense vector search and PostgreSQL full-text search,
   fused with Reciprocal Rank Fusion.
5. **Rerank** – cross-encoder (ms-marco-MiniLM-L-6-v2, ONNX) with a relevance
   threshold.
6. **Answer** – evidence blocks `[E1…]` with validated citations, or an explicit
   `INSUFFICIENT EVIDENCE` abstention.
            """
        )
    with right:
        st.subheader("Where to start")
        st.markdown(
            """
- **Upload & Index** – add your own PDFs/DOCX/TXT/CSV files.
- **Ask Documents** – grounded Q&A with citations, excerpts and page numbers;
  supports multi-turn conversations and document filtering.
- **Document Comparison** – shared topics, key points per document, potential
  conflicts, summarisation and entity/date extraction.
- **Evaluation Dashboard** – executes the labelled dataset against multiple
  retrieval/chunking configurations and shows the measured metrics.
- **Settings** – backend URL, owner id (data isolation) and effective config.
            """
        )
        try:
            settings = client.settings()
            st.caption(
                f"Chunking: `{settings['chunking_strategy']} ({settings['chunk_size']}/"
                f"{settings['chunk_overlap']})` · top_k={settings['top_k']} · "
                f"rerank={'on' if settings['rerank_enabled'] else 'off'}"
            )
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    render()

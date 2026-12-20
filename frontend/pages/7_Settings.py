"""Settings page: backend URL, owner id (data isolation), API key, config."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import get_client, page_header, render_error, ui_setup  # noqa: E402

ui_setup("Settings — RAG Document Intel")


def render() -> None:
    page_header(
        "Settings",
        "Connection and isolation settings. Owner id scopes every document, "
        "conversation and query — different owners cannot see each other's data.",
    )

    with st.form("settings_form"):
        api_base = st.text_input(
            "Backend base URL",
            value=st.session_state.get("api_base", "http://127.0.0.1:8000"),
            help="Local default: http://127.0.0.1:8000",
        )
        owner_id = st.text_input(
            "Owner id (tenant)",
            value=st.session_state.get("owner_id", "default-user"),
            help="All documents/conversations are isolated per owner id.",
        )
        api_key = st.text_input(
            "API key (only if the backend has API_KEY set)",
            value=st.session_state.get("api_key", ""),
            type="password",
        )
        saved = st.form_submit_button("Save settings")
    if saved:
        st.session_state.api_base = api_base.rstrip("/")
        st.session_state.owner_id = owner_id.strip() or "default-user"
        st.session_state.api_key = api_key
        st.success("Saved. All pages now use these settings.")

    st.divider()
    client = get_client()
    try:
        health = client.health()
        st.subheader("Backend health")
        hcols = st.columns(3)
        hcols[0].metric("Status", health["status"])
        hcols[1].metric("Version", health["version"])
        hcols[2].metric("LLM provider", health["llm_provider"])
        st.caption(
            f"database={'ok' if health['database'] else 'down'} · "
            f"vectors={health.get('vector_store_count')} · "
            f"embedding={'ready' if health['embedding_model_ready'] else 'MISSING'} · "
            f"reranker={'ready' if health['reranker_ready'] else 'MISSING'} · "
            f"indexed docs={health.get('corpus_documents')}"
        )
    except Exception as exc:  # noqa: BLE001
        render_error(exc)
        return

    try:
        settings = client.settings()
        st.subheader("Effective configuration")
        st.json(settings)
    except Exception as exc:  # noqa: BLE001
        render_error(exc)

    st.caption(
        "Secrets (OPENAI_API_KEY, DATABASE_URL, API_KEY) are configured via the "
        "backend environment (.env) and are never exposed by this endpoint."
    )


if __name__ == "__main__":
    render()

"""Shared UI helpers for the Streamlit pages."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from api_client import ApiClient, ApiError  # noqa: E402

CUSTOM_CSS = """
<style>
  .block-container { padding-top: 1.2rem; max-width: 1200px; }
  h1 { font-size: 1.6rem !important; font-weight: 650 !important; }
  h2 { font-size: 1.2rem !important; font-weight: 600 !important; }
  .stButton > button { border-radius: 6px; }
  .citation {
    border-left: 3px solid #4a7abb; background: #f5f8fc;
    padding: 8px 12px; margin: 6px 0; border-radius: 0 6px 6px 0; font-size: 0.9rem;
  }
  .evidence {
    border-left: 3px solid #7a8a99; background: #f7f7f7;
    padding: 8px 12px; margin: 6px 0; border-radius: 0 6px 6px 0; font-size: 0.88rem;
  }
  .warn-banner {
    background: #fff4e5; border: 1px solid #f0c36d; color: #7a4b00;
    padding: 10px 14px; border-radius: 6px; margin: 6px 0;
  }
  .ok-banner {
    background: #edf7ed; border: 1px solid #9fd39f; color: #1e5621;
    padding: 10px 14px; border-radius: 6px; margin: 6px 0;
  }
  .meta { color: #666; font-size: 0.82rem; }
</style>
"""


def ui_setup(page_title: str) -> None:
    st.set_page_config(page_title=page_title, page_icon="📄", layout="wide")
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def get_client() -> ApiClient:
    if "api_base" not in st.session_state:
        st.session_state.api_base = os.environ.get("RAGDOC_API_URL", "http://127.0.0.1:8000")
    if "owner_id" not in st.session_state:
        st.session_state.owner_id = os.environ.get("RAGDOC_OWNER", "default-user")
    if "api_key" not in st.session_state:
        st.session_state.api_key = os.environ.get("RAGDOC_API_KEY", "")
    return ApiClient(
        base_url=st.session_state.api_base,
        owner_id=st.session_state.owner_id,
        api_key=st.session_state.api_key or None,
    )


def render_error(exc: Exception) -> None:
    if isinstance(exc, ApiError):
        if exc.status_code == 0:
            st.error(f"Backend unreachable — {exc.message}")
        else:
            st.error(f"Request failed ({exc.status_code}): {exc.message}")
    else:
        st.error(f"Unexpected error: {exc}")


def page_header(title: str, subtitle: str = "") -> None:
    st.title(title)
    if subtitle:
        st.caption(subtitle)
    st.divider()


def location_label(page_start, page_end, section) -> str:  # type: ignore[no-untyped-def]
    parts: list[str] = []
    if page_start is not None:
        if page_end is not None and page_end != page_start:
            parts.append(f"pages {page_start}–{page_end}")
        else:
            parts.append(f"page {page_start}")
    if section:
        parts.append(f"section: {section}")
    return " · ".join(parts) if parts else "—"


def render_citation(cit: dict) -> None:
    loc = location_label(cit.get("page_start"), cit.get("page_end"), cit.get("section"))
    excerpt = (cit.get("excerpt") or "").strip()
    if len(excerpt) > 400:
        excerpt = excerpt[:400] + " …"
    st.markdown(
        f"<div class='citation'><b>[{cit.get('key')}]</b> "
        f"<b>{cit.get('filename')}</b> <span class='meta'>({loc})</span><br>"
        f"<span class='meta'>{excerpt}</span></div>",
        unsafe_allow_html=True,
    )

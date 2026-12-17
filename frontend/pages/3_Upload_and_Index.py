"""Upload & Index page: upload files and watch their indexing status."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import get_client, page_header, render_error, ui_setup  # noqa: E402

ui_setup("Upload & Index — RAG Document Intel")

ALLOWED = ["pdf", "docx", "txt", "csv"]


def render() -> None:
    page_header(
        "Upload & Index",
        "Supported: PDF, DOCX, TXT, CSV — validated by extension and magic bytes; "
        "duplicates (same SHA-256) are detected automatically.",
    )
    client = get_client()

    with st.form("upload_form", clear_on_submit=True):
        files = st.file_uploader(
            "Choose file(s)", type=ALLOWED, accept_multiple_files=True
        )
        source_url = st.text_input(
            "Optional source URL (recorded in metadata)", placeholder="https://…"
        )
        submitted = st.form_submit_button("Upload and index", type="primary")

    if submitted:
        if not files:
            st.warning("Select at least one file.")
            return
        for f in files:
            try:
                content = f.getvalue()
                result = client.upload(f.name, content, source_url=source_url or None)
                if result["duplicate"]:
                    st.info(f"**{f.name}** — duplicate of document `{result['document']['id']}` (already indexed).")
                else:
                    st.success(
                        f"**{f.name}** accepted → `{result['document']['id']}` "
                        f"({result['document']['byte_size']:,} bytes). Indexing started."
                    )
                    for w in result.get("warnings", []):
                        st.caption(f"warning: {w}")
            except Exception as exc:  # noqa: BLE001
                render_error(exc)

    st.divider()
    st.subheader("Recent uploads")
    try:
        data = client.documents(page=1, page_size=25)
    except Exception as exc:  # noqa: BLE001
        render_error(exc)
        return

    if not data["items"]:
        st.info("Nothing uploaded yet.")
        return

    # auto-refresh while anything is still processing
    pending = [d for d in data["items"] if d["status"] in ("uploaded", "processing")]
    rows = [
        {
            "filename": d["filename"],
            "status": d["status"],
            "chunks": d["chunk_count"],
            "pages": d["page_count"],
            "id": d["id"],
            "error": (d.get("error_message") or "")[:80],
        }
        for d in data["items"]
    ]
    st.dataframe(rows, use_container_width=True, hide_index=True)

    if pending:
        if st.button("Check status again"):
            time.sleep(1)
            st.rerun()
        st.caption("Indexing in progress — press the button to refresh.")

    failed = [d for d in data["items"] if d["status"] == "failed"]
    for d in failed:
        with st.expander(f"⚠ {d['filename']} failed"):
            st.code(d.get("error_message") or "unknown error")
            if st.button("Retry indexing", key=f"retry_{d['id']}"):
                try:
                    out = client.index_document(d["id"])
                    st.success(f"Re-indexed: {out['chunk_count']} chunks")
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    render_error(exc)


if __name__ == "__main__":
    render()

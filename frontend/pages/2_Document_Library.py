"""Document Library: list, inspect chunks, reindex and delete documents."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import get_client, location_label, page_header, render_error, ui_setup  # noqa: E402

ui_setup("Document Library — RAG Document Intel")


def render() -> None:
    page_header("Document Library", "All documents indexed for the current owner.")
    client = get_client()

    col_a, col_b = st.columns([3, 1])
    with col_a:
        search = st.text_input("Filter by filename / title", placeholder="e.g. rfc")
    with col_b:
        if st.button("↻ Refresh", use_container_width=True):
            st.rerun()

    try:
        data = client.documents(page=1, page_size=100, q=search or None)
    except Exception as exc:  # noqa: BLE001
        render_error(exc)
        return

    items = data["items"]
    st.caption(f"{data['total']} document(s)")
    if not items:
        st.info("No documents yet — upload some on the **Upload & Index** page.")
        return

    rows = [
        {
            "id": d["id"],
            "filename": d["filename"],
            "type": d["doc_type"],
            "status": d["status"],
            "pages": d["page_count"],
            "chunks": d["chunk_count"],
            "size_kb": round(d["byte_size"] / 1024, 1),
            "title": (d.get("title") or "")[:60],
        }
        for d in items
    ]
    st.dataframe(rows, use_container_width=True, hide_index=True)

    st.subheader("Document details")
    doc_ids = [d["id"] for d in items]
    label_map = {f"{d['filename']}  ({d['id']})": d["id"] for d in items}
    selected_label = st.selectbox("Document", list(label_map.keys()))
    document_id = label_map[selected_label]
    doc = next(d for d in items if d["id"] == document_id)

    info_cols = st.columns(4)
    info_cols[0].metric("Status", doc["status"])
    info_cols[1].metric("Chunks", doc["chunk_count"])
    info_cols[2].metric("Pages", doc["page_count"] or "—")
    info_cols[3].metric("SHA-256", doc["sha256"][:12] + "…")

    if doc.get("source_url"):
        st.caption(f"Source: {doc['source_url']}")
    if doc.get("error_message"):
        st.warning(f"Last error: {doc['error_message']}")
    meta = doc.get("metadata") or {}
    if meta.get("extraction_warnings"):
        st.caption(f"Extraction warnings: {', '.join(meta['extraction_warnings'])}")

    act1, act2, act3 = st.columns(3)
    with act1:
        if st.button("Re-index with current settings"):
            try:
                with st.spinner("Re-indexing..."):
                    out = client.index_document(document_id)
                st.success(f"Indexed {out['chunk_count']} chunks (status: {out['status']})")
            except Exception as exc:  # noqa: BLE001
                render_error(exc)
    with act2:
        if st.button("Delete document"):
            try:
                client.delete_document(document_id)
                st.success("Deleted.")
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                render_error(exc)

    with st.expander("Browse chunks (page / section / text)", expanded=False):
        page = st.number_input("Chunk page", min_value=1, value=1, step=1)
        try:
            chunk_data = client.chunks(document_id, page=int(page), page_size=25)
        except Exception as exc:  # noqa: BLE001
            render_error(exc)
            return
        st.caption(f"{chunk_data['total']} chunks total")
        for ch in chunk_data["items"]:
            loc = location_label(ch["page_start"], ch["page_end"], ch["section"])
            st.markdown(
                f"<div class='evidence'><b>#{ch['chunk_index']}</b> "
                f"<span class='meta'>{loc} · {ch['token_count']} tokens</span><br>"
                f"{ch['text'][:700]}{' …' if len(ch['text']) > 700 else ''}</div>",
                unsafe_allow_html=True,
            )


if __name__ == "__main__":
    render()

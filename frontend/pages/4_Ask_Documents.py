"""Ask Documents: grounded Q&A with citations, evidence and conversations."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import (  # noqa: E402
    get_client,
    location_label,
    page_header,
    render_citation,
    render_error,
    ui_setup,
)

ui_setup("Ask Documents — RAG Document Intel")

RETRIEVAL_OPTIONS = {
    "hybrid + rerank (default)": "hybrid_rerank",
    "hybrid (no rerank)": "hybrid",
    "dense only": "dense",
    "keyword only": "keyword",
}


def _load_conversations(client):  # type: ignore[no-untyped-def]
    try:
        return client.conversations()
    except Exception:  # noqa: BLE001
        return []


def render() -> None:
    page_header(
        "Ask Documents",
        "Answers are built only from retrieved evidence. Every factual claim "
        "carries an [E#] citation that links back to a real chunk, page and document.",
    )
    client = get_client()

    # ---------------- sidebar-ish controls ----------------
    left, right = st.columns([3, 2])
    with right:
        try:
            docs = client.documents(page=1, page_size=100)["items"]
            indexed = [d for d in docs if d["status"] == "indexed"]
            doc_labels = [f"{d['filename']}" for d in indexed]
            selected = st.multiselect(
                "Restrict to documents (empty = all)",
                doc_labels,
                help="Document-specific querying",
            )
            document_ids = [d["id"] for d in indexed if d["filename"] in selected]
        except Exception:  # noqa: BLE001
            document_ids = []
            indexed = []

        config_label = st.selectbox("Retrieval configuration", list(RETRIEVAL_OPTIONS.keys()))
        retrieval_config = RETRIEVAL_OPTIONS[config_label]
        top_k = st.slider("Top-K evidence blocks", 3, 15, 6)

    # ---------------- conversation ----------------
    conversations = _load_conversations(client)
    conv_options = ["(no conversation)"] + [
        f"{c['title']} — {c['id'][:8]}" for c in conversations
    ]
    conv_choice = st.selectbox("Conversation", conv_options, index=0)
    conversation_id = None
    if conv_choice != "(no conversation)":
        suffix = conv_choice.split("—")[-1].strip()
        conversation_id = next((c["id"] for c in conversations if c["id"].startswith(suffix)), None)
    new_col, del_col = st.columns([1, 1])
    with new_col:
        if st.button("➕ New conversation"):
            conv = client.create_conversation(title="Ask Documents")
            st.session_state["active_conv"] = conv["id"]
            st.rerun()
    with del_col:
        if conversation_id and st.button("🗑 Delete conversation"):
            client.delete_conversation(conversation_id)
            st.rerun()
    if "active_conv" in st.session_state and not conversation_id:
        conversation_id = st.session_state["active_conv"]

    # ---------------- history ----------------
    if conversation_id:
        try:
            msgs = client.conversation_messages(conversation_id)["items"]
        except Exception:  # noqa: BLE001
            msgs = []
        if msgs:
            with st.expander(f"Conversation history ({len(msgs)} messages)", expanded=False):
                for m in msgs:
                    who = "You" if m["role"] == "user" else "Assistant"
                    st.markdown(f"**{who}:** {m['content']}")
                    for cit in m.get("citations", [])[:5]:
                        st.caption(
                            f"  [{cit.get('key')}] {cit.get('filename')} "
                            f"({location_label(cit.get('page_start'), cit.get('page_end'), cit.get('section'))})"
                        )

    # ---------------- ask ----------------
    with st.form("ask_form"):
        question = st.text_area(
            "Your question", height=90, placeholder="e.g. What size datagram must all hosts accept?"
        )
        ask_clicked = st.form_submit_button("Ask", type="primary")

    if ask_clicked and question.strip():
        try:
            with st.spinner("Retrieving evidence and composing answer..."):
                result = client.ask(
                    question=question.strip(),
                    conversation_id=conversation_id,
                    document_ids=document_ids or None,
                    retrieval_config=retrieval_config,
                    top_k=top_k,
                )
        except Exception as exc:  # noqa: BLE001
            render_error(exc)
            return

        if result["insufficient_evidence"]:
            st.markdown(
                f"<div class='warn-banner'><b>Insufficient evidence</b><br>"
                f"{result['answer']}</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(f"<div class='ok-banner'><b>Answer</b> "
                        f"<span class='meta'>(provider: {result['provider']})</span></div>",
                        unsafe_allow_html=True)
            st.markdown(result["answer"])

        if result.get("rewritten_query"):
            st.caption(f"Query rewritten for retrieval → `{result['rewritten_query']}`")
        m1, m2, m3 = st.columns(3)
        m1.metric("Latency", f"{result['latency_ms']:.0f} ms")
        m2.metric("Evidence blocks", len(result["evidence"]))
        m3.metric("Citations", len(result["citations"]))
        for note in result.get("notes", []):
            st.caption(f"note: {note}")

        if result["citations"]:
            st.subheader("Citations")
            for cit in result["citations"]:
                render_citation(cit)

        with st.expander(f"Retrieved evidence ({len(result['evidence'])} blocks)", expanded=False):
            for ev in result["evidence"]:
                loc = location_label(ev["page_start"], ev["page_end"], ev["section"])
                st.markdown(
                    f"<div class='evidence'><b>[{ev['key']}] {ev['filename']}</b> "
                    f"<span class='meta'>{loc}</span><br>{ev['text'][:800]}"
                    f"{' …' if len(ev['text']) > 800 else ''}</div>",
                    unsafe_allow_html=True,
                )

        ret = result.get("retrieval", {})
        with st.expander("Retrieval diagnostics", expanded=False):
            st.caption(
                f"config={ret.get('config')} · candidates={ret.get('candidate_count')} · "
                f"dense hits={ret.get('dense_hits')} · keyword hits={ret.get('keyword_hits')} · "
                f"reranked={ret.get('reranked')} · timings={ret.get('timings_ms')}"
            )
            if ret.get("notes"):
                st.caption("retrieval notes: " + "; ".join(ret["notes"]))


if __name__ == "__main__":
    render()

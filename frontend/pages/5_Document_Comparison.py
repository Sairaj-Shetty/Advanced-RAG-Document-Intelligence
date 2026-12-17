"""Document Comparison: shared topics, key points, conflicts, summary, entities."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import get_client, location_label, page_header, render_error, ui_setup  # noqa: E402

ui_setup("Document Comparison — RAG Document Intel")


def _doc_map(client):  # type: ignore[no-untyped-def]
    docs = client.documents(page=1, page_size=100)["items"]
    indexed = [d for d in docs if d["status"] == "indexed"]
    return {f"{d['filename']}": d["id"] for d in indexed}


def render() -> None:
    page_header(
        "Document Comparison",
        "Extracted facts are quoted verbatim; inferences (embedding alignments, "
        "heuristic conflicts) are labelled as such.",
    )
    client = get_client()
    try:
        doc_map = _doc_map(client)
    except Exception as exc:  # noqa: BLE001
        render_error(exc)
        return
    if len(doc_map) < 2:
        st.info("Need at least two indexed documents to compare.")
        return

    c1, c2 = st.columns(2)
    with c1:
        a_label = st.selectbox("Document A", list(doc_map.keys()), index=0)
    with c2:
        b_options = [k for k in doc_map if k != a_label]
        b_label = st.selectbox("Document B", b_options, index=0)

    if st.button("Compare documents", type="primary"):
        try:
            with st.spinner("Aligning documents..."):
                result = client.compare(doc_map[a_label], doc_map[b_label])
        except Exception as exc:  # noqa: BLE001
            render_error(exc)
            return
        st.session_state["compare_result"] = result

    result = st.session_state.get("compare_result")
    if not result:
        return

    stats = st.columns(2)
    for col, key in zip(stats, ["document_a", "document_b"]):
        d = result[key]
        with col:
            st.markdown(f"**{d['filename']}**")
            st.caption(
                f"{d['chunk_count']} chunks · {d['page_count'] or '—'} pages · "
                f"{d['byte_size'] / 1024:.0f} KB · {d['distinct_sections']} sections"
            )

    inferred = result["inferred"]
    st.caption(
        f"Vocabulary overlap (inferred): {inferred['vocabulary_jaccard']} · "
        f"aligned chunk pairs: {inferred['aligned_chunk_pairs']} · "
        f"mean alignment similarity: {inferred['mean_alignment_similarity']}"
    )

    tab_shared, tab_a, tab_b, tab_conf = st.tabs(
        ["Shared topics (inferred)", "Key points A", "Key points B", "Potential conflicts"]
    )
    with tab_shared:
        if not result["shared_topics"]:
            st.caption("No strongly aligned passages (similarity ≥ 0.55).")
        for i, t in enumerate(result["shared_topics"], 1):
            st.markdown(
                f"<div class='evidence'><b>Pair {i}</b> · similarity {t['similarity']}<br>"
                f"<b>A:</b> {t['topic_excerpt_a']}<br>"
                f"<span class='meta'>{t['a_ref']['filename']} "
                f"{location_label(t['a_ref']['page_start'], t['a_ref']['page_end'], t['a_ref']['section'])}</span><br>"
                f"<b>B:</b> {t['topic_excerpt_b']}<br>"
                f"<span class='meta'>{t['b_ref']['filename']} "
                f"{location_label(t['b_ref']['page_start'], t['b_ref']['page_end'], t['b_ref']['section'])}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )
    for tab, key in [(tab_a, "key_points_a"), (tab_b, "key_points_b")]:
        with tab:
            for p in result[key]:
                loc = location_label(p["page_start"], p["page_end"], p["section"])
                st.markdown(
                    f"<div class='citation'>• {p['text']}<br>"
                    f"<span class='meta'>{p['filename']} · {loc}</span></div>",
                    unsafe_allow_html=True,
                )
    with tab_conf:
        if not result["potential_conflicts"]:
            st.caption("No heuristic conflict candidates found.")
        for f in result["potential_conflicts"]:
            st.markdown(
                f"<div class='warn-banner'><b>{f['reason']}</b> "
                f"<span class='meta'>· confidence {f['confidence']} · {f['detection']}</span><br>"
                f"<b>A:</b> {f['a_excerpt']}<br><span class='meta'>{f['a_ref']['filename']} "
                f"p{f['a_ref'].get('page_start')}</span><br>"
                f"<b>B:</b> {f['b_excerpt']}<br><span class='meta'>{f['b_ref']['filename']} "
                f"p{f['b_ref'].get('page_start')}</span></div>",
                unsafe_allow_html=True,
            )

    st.divider()
    st.subheader("Summarise & extract entities")
    s1, s2 = st.columns(2)
    with s1:
        target = st.selectbox("Document", list(doc_map.keys()))
        if st.button("Summarise document"):
            try:
                with st.spinner("Summarising..."):
                    summary = client.summarize(doc_map[target], max_sentences=8)
                st.markdown(f"**Method:** `{summary['method']}`")
                for s in summary.get("sentences", []):
                    loc = location_label(s.get("page_start"), s.get("page_end"), s.get("section"))
                    st.markdown(
                        f"<div class='citation'>{s['text']}<br>"
                        f"<span class='meta'>{s.get('filename', target)} · {loc}</span></div>",
                        unsafe_allow_html=True,
                    )
                if summary.get("summary") and not summary.get("sentences"):
                    st.write(summary["summary"])
                for n in summary.get("notes", []):
                    st.caption(n)
            except Exception as exc:  # noqa: BLE001
                render_error(exc)
    with s2:
        if st.button("Extract dates, years & acronyms"):
            try:
                with st.spinner("Extracting..."):
                    ent = client.entities(doc_map[target])
                ex = ent["extracted"]
                st.markdown("**Dates (extracted)**")
                for d in ex["dates"][:12]:
                    loc = location_label(d.get("page_start"), d.get("page_end"), d.get("section"))
                    st.markdown(
                        f"<div class='citation'>{d['value']} → <b>{d['iso']}</b><br>"
                        f"<span class='meta'>{d['excerpt'][:180]} · {loc}</span></div>",
                        unsafe_allow_html=True,
                    )
                if ent.get("inferred", {}).get("date_range"):
                    st.caption(
                        f"Date range (inferred): {ent['inferred']['date_range']['earliest']} "
                        f"→ {ent['inferred']['date_range']['latest']}"
                    )
                st.markdown("**Top years** · " + ", ".join(
                    f"{y['year']} ({y['count']})" for y in ex["years"][:10]
                ))
                st.markdown("**Acronyms** · " + ", ".join(
                    f"{a['acronym']} ({a['count']})" for a in ex["acronyms"][:12]
                ))
                st.markdown("**Name candidates (heuristic)** · " + ", ".join(
                    n["name"] for n in ex["name_candidates"][:10]
                ))
                for n in ent.get("notes", []):
                    st.caption(n)
            except Exception as exc:  # noqa: BLE001
                render_error(exc)


if __name__ == "__main__":
    render()

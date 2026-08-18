import streamlit as st
from src.ui.components import highlight_evidence_text, render_empty_state

def render_search_page(chat_db, index_manager):
    """Renders the global workspace search page to locate documents, conversations, and specific keywords."""
    st.markdown("<h2 style='margin-top:0px; margin-bottom: 2px;'>🔍 Search your workspace</h2>", unsafe_allow_html=True)
    st.markdown("<span style='color: #94a3b8; font-size: 0.9rem; margin-bottom: 15px; display: inline-block;'>Search across all conversations, indexed documents, and chunk knowledge bases.</span>", unsafe_allow_html=True)

    if "recent_searches" not in st.session_state:
        st.session_state.recent_searches = []

    # Search Bar
    query = st.text_input(
        "Search Workspace",
        placeholder="🔍 Search conversations, documents, and knowledge...",
        label_visibility="collapsed",
        key="global_search_input"
    )

    # Recent Searches Chips
    if st.session_state.recent_searches:
        st.caption("Recent Searches:")
        cols = st.columns(min(len(st.session_state.recent_searches), 5))
        for idx, s_term in enumerate(st.session_state.recent_searches[:5]):
            col = cols[idx]
            if col.button(f"🔍 {s_term[:15]}", key=f"rec_s_{idx}", use_container_width=True):
                st.session_state.global_search_input = s_term
                st.rerun()

    if not query.strip():
        render_empty_state(
            title="Search your workspace",
            description="Type a keyword, name, or document title above to query the offline workspace database.",
            icon="🔍",
            on_chip_selected=lambda p: None,
            key_prefix="search_empty"
        )
        return

    # Track search query
    clean_q = query.strip()
    if clean_q not in st.session_state.recent_searches:
        st.session_state.recent_searches.insert(0, clean_q)
        st.session_state.recent_searches = st.session_state.recent_searches[:5]

    st.markdown("---")

    # Filters
    st.markdown("**Filters:**")
    filter_mode = st.radio(
        "Filter results by type:",
        options=["All", "Documents & Chunks", "Conversations"],
        horizontal=True,
        label_visibility="collapsed",
        key="search_filter_radio"
    )
 
    # 1. Search Conversations & Messages
    conv_results = chat_db.search_conversations(clean_q)
 
    # 2. Search Document Filenames
    all_docs = index_manager.metadata_store.get_all_documents()
    pattern = clean_q.lower()
    doc_results = [d for d in all_docs if pattern in (d.get("file_name") or "").lower()]
 
    # 3. Search Document Chunk Contents
    chunk_results = index_manager.metadata_store.search_chunks_by_keyword(clean_q)
 
    st.markdown(f"### Results for \"{clean_q}\"")
 
    # Helper to calculate Jaccard-like keyword overlap match relevance score
    def get_relevance_score(text: str, query: str) -> float:
        import re
        q_words = set(re.findall(r"\w+", query.lower()))
        if not q_words:
            return 0.0
        t_words = set(re.findall(r"\w+", text.lower()))
        overlap = q_words.intersection(t_words)
        return min(1.0, len(overlap) / len(q_words))
 
    # Display Document & Chunk Results
    if filter_mode in ["All", "Documents & Chunks"]:
        st.markdown(f"#### 📄 Document & Knowledge Matches ({len(doc_results) + len(chunk_results)})")
        
        if not doc_results and not chunk_results:
            st.info("No matching document filenames or content chunks found.")
        else:
            # File title matches first
            if doc_results:
                st.markdown("##### 📁 Document File Name Matches")
                for d in doc_results:
                    fname = d["file_name"]
                    chunks = d["indexed_chunks"]
                    highlighted_fname = highlight_evidence_text(fname, clean_q)
                    col_doc1, col_doc2 = st.columns([4, 1])
                    with col_doc1:
                        st.markdown(f"📄 **{highlighted_fname}** ({chunks} chunks indexed)", unsafe_allow_html=True)
                    with col_doc2:
                        if st.button("Go to Hub", key=f"go_doc_{fname}", use_container_width=True):
                            st.session_state.current_page = "Documents"
                            st.rerun()
                            
            # Content matches second
            if chunk_results:
                st.markdown("##### 💡 Document Text & Excerpt Matches")
                for idx, c in enumerate(chunk_results):
                    fname = c["source_file"] or "Unknown Document"
                    ref = c["source_reference"] or "N/A"
                    text = c["chunk_text"] or ""
                    
                    score = get_relevance_score(text, clean_q)
                    highlighted_text = highlight_evidence_text(text, clean_q)
                    
                    with st.expander(f"📄 {fname} ({ref}) &nbsp;|&nbsp; 🎯 {score * 100:.0f}% Relevance Match", expanded=False):
                        st.markdown(
                            f"""
                            <div style="background: rgba(15, 23, 42, 0.4); border-radius: 8px; border: 1px solid rgba(255, 255, 255, 0.05); padding: 12px; margin-bottom: 4px;">
                                <div style="font-size: 0.76rem; color: #94a3b8; margin-bottom: 6px;">📍 Location Reference: <b>{ref}</b></div>
                                <div style="font-family: monospace; font-size: 0.8rem; color: #cbd5e1; background: rgba(0, 0, 0, 0.2); padding: 8px; border-radius: 4px; white-space: pre-wrap; line-height: 1.4; border-left: 2px solid #6366f1;">{highlighted_text}</div>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )
 
    # Display Conversation Results
    if filter_mode in ["All", "Conversations"]:
        st.markdown(f"#### 💬 Conversation Matches ({len(conv_results)})")
        if not conv_results:
            st.info("No matching conversation messages found.")
        else:
            for item in conv_results:
                cid = item["id"]
                title = item["title"]
                role = "👤 User" if item["role"] == "user" else "🤖 Assistant"
                content = item["content"]
                ts = item["timestamp"]
 
                display_content = content.split("\n\nSources:\n")[0] if "\n\nSources:\n" in content else content
                highlighted_content = highlight_evidence_text(display_content, clean_q)
 
                with st.expander(f"💬 {title} | {role} [{ts}]"):
                    st.markdown(f"**Snippet Preview:**")
                    st.markdown(f'<div style="background: rgba(30, 41, 59, 0.3); padding: 10px; border-radius: 6px; border-left: 3px solid #6366f1;">{highlighted_content}</div>', unsafe_allow_html=True)
                    st.markdown("")
                    if st.button(f"Open Conversation", key=f"open_conv_src_{cid}_{ts}", use_container_width=True):
                        st.session_state.active_conv_id = cid
                        st.session_state.current_page = "Chat"
                        st.rerun()

import streamlit as st
import time
from typing import List, Dict, Any
from src.database.chat_db import ChatDBManager

def render_sidebar(chat_db: ChatDBManager, index_manager, llm_manager) -> Dict[str, Any]:
    """Renders the streamlined sidebar focused purely on navigation and session management."""
    result = {
        "active_conv_id": st.session_state.get("active_conv_id", None),
        "doc_scope": st.session_state.get("doc_scope", "All Documents"),
        "selected_docs": st.session_state.get("selected_docs", [])
    }
    
    with st.sidebar:
        st.markdown("<h2 style='margin-top:0px; margin-bottom: 2px;'>🤖 AI Assistant</h2>", unsafe_allow_html=True)
        st.markdown("<span style='color: #94a3b8; font-size: 0.8rem;'>Offline Knowledge Workspace</span>", unsafe_allow_html=True)
        st.markdown("---")
        
        # 1. Primary New Chat Button
        if st.button("➕ New Chat", key="btn_sidebar_new_chat", type="primary", use_container_width=True):
            conv_id = chat_db.create_conversation(title="New Chat")
            st.session_state.active_conv_id = conv_id
            st.session_state.current_page = "Chat"
            st.session_state.retrieval_latencies = []
            st.session_state.llm_latencies = []
            st.rerun()

        st.markdown("---")

        # 2. Recent Chats Section
        st.markdown("### 💬 Recent Chats")
        conversations = chat_db.list_conversations()
        
        # Search/Filter chats
        conv_filter = st.text_input("Filter chats", placeholder="🔍 Filter conversations...", label_visibility="collapsed", key="conv_history_filter")
        if conv_filter.strip() and conversations:
            pat = conv_filter.strip().lower()
            conversations = [c for c in conversations if pat in c.get("title", "").lower()]
            
        if not conversations:
            st.info("No conversations found.")
        else:
            active_id = st.session_state.get("active_conv_id")
            if not active_id and conversations:
                st.session_state.active_conv_id = conversations[0]["id"]
                active_id = conversations[0]["id"]
                
            today_str = time.strftime("%Y-%m-%d")
            pinned_chats = [c for c in conversations if c.get("is_pinned")]
            today_chats = [c for c in conversations if not c.get("is_pinned") and c.get("updated_at", "").startswith(today_str)]
            older_chats = [c for c in conversations if not c.get("is_pinned") and not c.get("updated_at", "").startswith(today_str)]
            
            def render_conv_item(conv):
                cid = conv["id"]
                title = conv["title"]
                is_active = (cid == active_id)
                prefix = "📌 " if conv.get("is_pinned") else "💬 "
                
                col_btn, col_opt = st.columns([4, 1])
                button_type = "primary" if is_active else "secondary"
                
                if col_btn.button(f"{prefix}{title[:20]}", key=f"sel_conv_{cid}", type=button_type, use_container_width=True):
                    st.session_state.active_conv_id = cid
                    st.session_state.current_page = "Chat"
                    st.rerun()
                    
                with col_opt:
                    with st.popover("⚙️"):
                        st.markdown(f"**Manage:** {title[:20]}")
                        new_title = st.text_input("Rename", value=title, key=f"rename_in_{cid}")
                        if st.button("Save Title", key=f"save_title_{cid}"):
                            chat_db.rename_conversation(cid, new_title)
                            st.rerun()
                        
                        pin_label = "Unpin" if conv.get("is_pinned") else "Pin"
                        if st.button(pin_label, key=f"pin_btn_{cid}"):
                            chat_db.toggle_pin_conversation(cid)
                            st.rerun()
                            
                        if st.button("🗑️ Delete", key=f"del_conv_{cid}"):
                            chat_db.delete_conversation(cid)
                            if st.session_state.get("active_conv_id") == cid:
                                st.session_state.active_conv_id = None
                            st.rerun()
 
            if pinned_chats:
                st.caption("📌 Pinned")
                for c in pinned_chats:
                    render_conv_item(c)
                    
            if today_chats:
                st.caption("📅 Today")
                for c in today_chats:
                    render_conv_item(c)
                    
            if older_chats:
                st.caption("📜 Older")
                for c in older_chats:
                    render_conv_item(c)
 
        st.markdown("---")

        # 3. Document Search Scope Selector (Collapsible)
        with st.expander("🎯 Search Scope", expanded=False):
            scope_mode = st.radio(
                "Scope Mode:",
                options=["All Documents", "Current Chat Documents", "Selected Documents"],
                index=["All Documents", "Current Chat Documents", "Selected Documents"].index(
                    st.session_state.get("doc_scope", "All Documents")
                ),
                key="doc_scope_radio"
            )
            st.session_state.doc_scope = scope_mode
            result["doc_scope"] = scope_mode

            all_docs = index_manager.metadata_store.get_all_documents()
            doc_filenames = [d["file_name"] for d in all_docs if d.get("file_name")]

            if scope_mode == "Selected Documents":
                selected = []
                for fname in doc_filenames:
                    if st.checkbox(fname, value=(fname in st.session_state.get("selected_docs", [])), key=f"chk_doc_{fname}"):
                        selected.append(fname)
                st.session_state.selected_docs = selected
                result["selected_docs"] = selected
            elif scope_mode == "Current Chat Documents":
                active_cid = st.session_state.get("active_conv_id")
                active_conv = chat_db.get_conversation(active_cid) if active_cid else None
                chat_docs = active_conv.get("uploaded_docs", []) if active_conv else []
                st.session_state.selected_docs = chat_docs
                result["selected_docs"] = chat_docs
                if chat_docs:
                    st.caption(f"Linked: {', '.join(chat_docs)}")
                else:
                    st.caption("No files linked to active chat.")
            else:
                st.session_state.selected_docs = []
                result["selected_docs"] = []

        st.markdown("---")

        # 4. Bottom Page Navigation Grid
        st.markdown("### 📚 Navigation")
        col_nav1, col_nav2 = st.columns(2)
        with col_nav1:
            if st.button("📚 Documents", key="btn_nav_docs", use_container_width=True):
                st.session_state.current_page = "Documents"
                st.rerun()
            if st.button("📊 Analytics", key="btn_nav_dash", use_container_width=True):
                st.session_state.current_page = "Analytics"
                st.rerun()
        with col_nav2:
            if st.button("🔍 Search", key="btn_nav_search", use_container_width=True):
                st.session_state.current_page = "Search"
                st.rerun()
            if st.button("⚙️ Settings", key="btn_nav_settings", use_container_width=True):
                st.session_state.current_page = "Settings"
                st.rerun()
 
        st.markdown("---")
        # 5. System Status Info Indicators
        st.markdown("### 🖥️ System Status")
        all_docs = index_manager.metadata_store.get_all_documents()
        docs_count = len(all_docs)
        ollama_online = llm_manager.client.is_server_running()
        ollama_status = "Online 🟢" if ollama_online else "Offline 🔴"
        
        st.markdown(
            f"""
            <div style="font-size: 0.82rem; color: #94a3b8; line-height: 1.6;">
                ● <b>Connection:</b> Offline Ready<br>
                ● <b>Ollama:</b> {ollama_status}<br>
                ● <b>Knowledge:</b> {docs_count} Documents<br>
                ● <b>LLM Model:</b> {llm_manager.model_name}
            </div>
            """,
            unsafe_allow_html=True
        )

    return result

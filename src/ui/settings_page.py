import streamlit as st
from pathlib import Path
from src.config.settings import (
    UPLOAD_DIR, DATABASE_PATH, EMBEDDING_MODEL_NAME, LLM_MODEL_NAME, MODELS_DIR, OCR_EASYOCR_MODEL_DIR
)

def render_settings_page(index_manager, chat_db, llm_manager):
    """Renders application settings organized into logical tabs: General, Retrieval, Developer, and System."""
    st.markdown("<h2 style='margin-top:0px; margin-bottom: 2px;'>⚙️ Application Settings</h2>", unsafe_allow_html=True)
    st.markdown("<span style='color: #94a3b8; font-size: 0.9rem; margin-bottom: 15px; display: inline-block;'>Configure offline workspace parameters, indexing variables, and inspect system component health.</span>", unsafe_allow_html=True)

    # 4 distinct sections implemented via horizontal tabs
    tab_gen, tab_rag, tab_dev, tab_sys = st.tabs([
        "🎨 General Settings", 
        "🔍 RAG & Retrieval", 
        "🛠️ Developer Mode", 
        "🖥️ System Health & Info"
    ])

    # 1. GENERAL SETTINGS
    with tab_gen:
        st.markdown("### 🎨 UI & Language Preferences")
        theme = st.selectbox(
            "Application Theme:",
            options=["Dark (Default)", "Light", "System Default"],
            index=0,
            key="sett_ui_theme"
        )
        
        lang = st.selectbox(
            "Response Language:",
            options=["English", "Tamil (தமிழ்)"],
            index=0,
            key="sett_ui_language"
        )

    # 2. RAG & RETRIEVAL SETTINGS
    with tab_rag:
        st.markdown("### 🔍 RAG Engine Customization")
        mode_override = st.selectbox(
            "Retrieval Mode Override:",
            options=["Automatic", "Semantic Search", "Document Summary", "Overview", "Translation"],
            index=0,
            key="ui_retrieval_mode"
        )

        col_rag1, col_rag2 = st.columns(2)
        with col_rag1:
            top_k = st.slider(
                "Retrieval Top-K Chunks",
                min_value=1,
                max_value=10,
                value=st.session_state.get("qa_top_k", 5),
                step=1,
                key="sett_qa_top_k"
            )
            st.session_state.qa_top_k = top_k

            threshold = st.slider(
                "Similarity Threshold",
                min_value=0.0,
                max_value=1.0,
                value=st.session_state.get("qa_threshold", 0.70),
                step=0.05,
                key="sett_qa_threshold"
            )
            st.session_state.qa_threshold = threshold

        with col_rag2:
            chunk_size = st.slider(
                "Chunk Size (characters)",
                min_value=100,
                max_value=1000,
                value=st.session_state.get("ui_chunk_size", 500),
                step=50,
                key="sett_ui_chunk_size"
            )
            st.session_state.ui_chunk_size = chunk_size

            chunk_overlap = st.slider(
                "Chunk Overlap (characters)",
                min_value=0,
                max_value=300,
                value=st.session_state.get("ui_chunk_overlap", 100),
                step=10,
                key="sett_ui_chunk_overlap"
            )
            st.session_state.ui_chunk_overlap = chunk_overlap

        st.markdown("#### ⚙️ Vector Index Maintenance & Reset")
        col_m1, col_m2, col_m3 = st.columns(3)
        with col_m1:
            if st.button("🔄 Force Reload Index", key="sett_btn_reload", use_container_width=True):
                index_manager.reload_index()
                st.success("FAISS Index reloaded from disk.")
                st.rerun()
        with col_m2:
            if st.button("🧹 Clear Chat History", key="sett_btn_clear_chat", use_container_width=True):
                chat_db.clear_all_conversations()
                st.session_state.active_conv_id = None
                st.success("Chat history cleared.")
                st.rerun()
        with col_m3:
            if st.button("🗑️ Reset FAISS Index", key="sett_btn_reset_index", type="secondary", use_container_width=True):
                index_manager.clear_all()
                st.warning("Vector index cleared.")
                st.rerun()

    # 3. DEVELOPER SETTINGS
    with tab_dev:
        st.markdown("### 🛠️ Developer Mode & Telemetry Options")
        dev_mode = st.checkbox(
            "Enable Developer Mode (Shows detailed pipeline telemetry & vector ranking)",
            value=st.session_state.get("dev_mode", False),
            key="sett_dev_mode"
        )
        st.session_state.dev_mode = dev_mode

        detailed_telemetry = st.checkbox(
            "Show raw JSON execution telemetry",
            value=st.session_state.get("detailed_telemetry", False),
            key="sett_detailed_telemetry"
        )
        st.session_state.detailed_telemetry = detailed_telemetry

        retrieved_context = st.checkbox(
            "Highlight similarity and overlap scores in citations",
            value=st.session_state.get("retrieved_context", True),
            key="sett_retrieved_context"
        )
        st.session_state.retrieved_context = retrieved_context

    # 4. SYSTEM HEALTH & INFO
    with tab_sys:
        st.markdown("### 🟢 System Status & Health Indicators")
        
        # Check components status
        ollama_online = llm_manager.client.is_server_running()
        ollama_status = "Online 🟢" if ollama_online else "Offline 🔴"
        
        faiss_status = "Healthy 🟢" if (index_manager.engine is not None and index_manager.engine.index is not None) else "Uninitialized 🔴"
        
        sqlite_ok = False
        try:
            chat_db.get_stats()
            sqlite_ok = True
        except Exception:
            pass
        sqlite_status = "Healthy 🟢" if sqlite_ok else "Error 🔴"
        
        emb_exists = (MODELS_DIR / "embeddings").exists()
        emb_status = "Loaded 🟢" if emb_exists else "Missing 🔴"
        
        ocr_ready = (OCR_EASYOCR_MODEL_DIR / "craft_mlt_25k.pth").exists()
        ocr_status = "Ready 🟢" if ocr_ready else "Not Ready 🔴"
        
        whisper_folder = MODELS_DIR / "faster_whisper" / "models--Systran--faster-whisper-base"
        whisper_status = "Ready 🟢" if whisper_folder.exists() else "Not Ready 🔴"

        col_sys1, col_sys2 = st.columns(2)
        with col_sys1:
            st.markdown(f"**Runtime Statuses:**")
            st.markdown(f"- **Ollama Server:** `{ollama_status}`")
            st.markdown(f"- **FAISS Index Status:** `{faiss_status}`")
            st.markdown(f"- **SQLite Databases:** `{sqlite_status}`")
            st.markdown(f"- **Embedding Model:** `{emb_status}` (`{EMBEDDING_MODEL_NAME}`)")
            st.markdown(f"- **Ollama LLM Model:** `{LLM_MODEL_NAME}`")
            st.markdown(f"- **OCR Engine:** `{ocr_status}`")
            st.markdown(f"- **Whisper Engine:** `{whisper_status}`")

        with col_sys2:
            st.markdown(f"**Storage & Paths:**")
            st.markdown(f"- **Uploads Dir:** `{UPLOAD_DIR}`")
            st.markdown(f"- **Database Path:** `{DATABASE_PATH}`")
            st.markdown(f"- **Models cache:** `{MODELS_DIR}`")
            
            # Calculate directory sizes
            upload_files = list(UPLOAD_DIR.glob("*")) if UPLOAD_DIR.exists() else []
            total_upload_bytes = sum(f.stat().st_size for f in upload_files if f.is_file())
            total_upload_mb = total_upload_bytes / (1024 * 1024)
            st.markdown(f"- **Storage occupied:** `{total_upload_mb:.2f} MB`")

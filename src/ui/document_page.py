import streamlit as st
import time
from pathlib import Path
from typing import Dict, Any, List
from src.config.settings import (
    UPLOAD_DIR, MAX_PDF_SIZE_MB, MAX_DOCX_SIZE_MB,
    MAX_IMAGE_SIZE_MB, MAX_AUDIO_SIZE_MB
)
from src.utils.file_manager import FileManager
from src.ingestion.parser_factory import ParserFactory
from src.ui.components import render_file_badge, render_empty_state
from src.utils.logger import logger

def render_document_page(index_manager, chat_db):
    """Renders the Document Hub, multi-file queue processing, filter grid, document library, and previewer."""
    st.markdown("<div class='app-title'>📚 Document Hub & Ingestion</div>", unsafe_allow_html=True)
    st.markdown("<div class='app-subtitle'>Upload, manage, filter, re-index, and preview local document libraries.</div>", unsafe_allow_html=True)

    # 1. Multi-File Upload Dropzone
    st.markdown("### 📥 Upload New Documents")
    uploaded_files = st.file_uploader(
        "Choose PDF, DOCX, Image, or Audio files to extract text locally and build L2 FAISS index",
        type=["pdf", "docx", "png", "jpg", "jpeg", "bmp", "tiff", "mp3", "wav", "m4a", "flac"],
        accept_multiple_files=True,
        help="Files are validated locally and stored offline in data/uploads/",
        key="doc_hub_uploader"
    )

    existing_docs = index_manager.metadata_store.get_all_documents()
    existing_filenames = {d["file_name"] for d in existing_docs if d.get("file_name")}

    if uploaded_files:
        new_linked_docs = []
        
        # Build Multi-File Processing Queue List
        st.markdown("#### ⏳ Ingestion & Processing Queue")
        queue_container = st.container()

        for uploaded_file in uploaded_files:
            file_name = uploaded_file.name
            if file_name in existing_filenames:
                st.info(f"ℹ️ File **{file_name}** is already indexed.")
                continue

            file_bytes = uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else uploaded_file.read()
            ext = file_name.split(".")[-1].lower()

            with queue_container:
                st.markdown(f"📄 **Processing {file_name}** {render_file_badge(ext)}", unsafe_allow_html=True)
                file_progress = st.progress(0, text="Validating file...")
                start_time = time.time()

                # Stage 1: Validation & Saving
                saved_path, message = FileManager.save_upload(file_name, file_bytes)
                if not saved_path:
                    file_progress.empty()
                    st.error(f"❌ Validation Failed for {file_name}")
                    st.markdown(f"**Reason:** {message.get('reason', message) if isinstance(message, dict) else message}")
                    continue

                file_progress.progress(25, text="✓ File received | Extracting content...")

                try:
                    # Stage 2: Parsing / OCR / Transcription
                    parse_start = time.time()
                    parser = ParserFactory.get_parser(ext)
                    parsed_docs = parser.parse(str(saved_path))
                    parse_duration = time.time() - parse_start

                    file_progress.progress(55, text="✓ File received | ✓ Text extracted | ⏳ Generating vectors...")

                    # Stage 3: Conversion & Chunking
                    from src.text_processing import DocumentConverter, ChunkingEngine
                    from src.embedding import EmbeddingManager

                    category = "image" if ext in ["png", "jpg", "jpeg", "bmp", "tiff"] else (
                        "audio" if ext in ["mp3", "wav", "m4a", "flac"] else ext
                    )
                    unified_doc = DocumentConverter.convert(
                        documents=parsed_docs,
                        source_file=file_name,
                        source_type=category,
                        processing_time=parse_duration
                    )

                    chunk_size = st.session_state.get("ui_chunk_size", 500)
                    chunk_overlap = st.session_state.get("ui_chunk_overlap", 100)
                    chunks = ChunkingEngine.chunk_document(unified_doc, chunk_size, chunk_overlap)

                    # Stage 4: Embedding Generation
                    file_progress.progress(75, text="✓ File received | ✓ Text extracted | ⏳ Generating vectors...")
                    emb_manager = EmbeddingManager()
                    batch_size = st.session_state.get("ui_batch_size", 32)
                    vectors, updated_chunks = emb_manager.embed_chunks(chunks, batch_size=batch_size)

                    # Stage 5: Indexing in FAISS & Metadata Store
                    file_progress.progress(90, text="✓ File received | ✓ Text extracted | ✓ Vectors generated | ⏳ Updating FAISS...")
                    index_manager.add_vectors_and_metadata(vectors, updated_chunks)

                    total_elapsed = time.time() - start_time
                    file_progress.progress(100, text=f"✓ Document indexed | Indexed {len(updated_chunks)} chunks in {total_elapsed:.2f}s")
                    new_linked_docs.append(file_name)
                except Exception as e:
                    logger.error(f"Error ingesting {file_name}: {str(e)}")
                    st.error(f"Error parsing **{file_name}**: {str(e)}")

        if new_linked_docs:
            active_cid = st.session_state.get("active_conv_id")
            if active_cid:
                active_conv = chat_db.get_conversation(active_cid)
                curr_docs = active_conv.get("uploaded_docs", []) if active_conv else []
                updated_docs = list(set(curr_docs + new_linked_docs))
                chat_db.update_conversation_docs(active_cid, updated_docs)
            time.sleep(0.5)
            st.rerun()

    st.markdown("---")

    # 2. Document Library Grid & Filters
    st.markdown("### 🗂️ Document Library")
    docs = index_manager.metadata_store.get_all_documents()
    if not docs:
        render_empty_state(
            title="No Documents Uploaded",
            description="Upload PDF, DOCX, Image, or Audio files above to build your local knowledge base.",
            icon="📚",
            key_prefix="doc_empty"
        )
        return

    # Filter Bar
    filter_type = st.radio(
        "Filter Documents by Type:",
        options=["All", "PDF", "DOCX", "Image", "Audio"],
        horizontal=True,
        key="doc_filter_radio"
    )

    def filter_doc(d):
        fn = (d.get("file_name") or "").lower()
        ext = fn.split(".")[-1] if "." in fn else ""
        if filter_type == "All":
            return True
        if filter_type == "PDF":
            return ext == "pdf"
        if filter_type == "DOCX":
            return ext == "docx"
        if filter_type == "Image":
            return ext in ["png", "jpg", "jpeg", "bmp", "tiff"]
        if filter_type == "Audio":
            return ext in ["mp3", "wav", "m4a", "flac"]
        return True

    filtered_docs = [d for d in docs if filter_doc(d)]
    st.caption(f"Showing {len(filtered_docs)} of {len(docs)} indexed documents")

    # Render Grid Cards
    cols = st.columns(3)
    for idx, d in enumerate(filtered_docs):
        col = cols[idx % 3]
        doc_hash = d["document_hash"]
        file_name = d["file_name"] or "Unknown File"
        ext = file_name.split(".")[-1] if "." in file_name else "doc"
        chunks_count = d["indexed_chunks"]
        status = d["index_status"]
        last_indexed = d["last_indexed"]
        file_path = UPLOAD_DIR / file_name
        
        file_size_str = "N/A"
        if file_path.exists():
            file_size_kb = file_path.stat().st_size / 1024
            if file_size_kb > 1024:
                file_size_str = f"{file_size_kb / 1024:.1f} MB"
            else:
                file_size_str = f"{file_size_kb:.1f} KB"
                
        badge_html = render_file_badge(ext)
        
        with col:
            st.markdown(
                f"""
                <div style="background: rgba(30, 41, 59, 0.4); border-radius: 12px; border: 1px solid rgba(255, 255, 255, 0.06); padding: 15px; margin-bottom: 12px; backdrop-filter: blur(8px);">
                    <div style="font-size: 1.8rem; margin-bottom: 6px;">📄</div>
                    <h5 style="margin: 0; font-size: 0.95rem; text-overflow: ellipsis; overflow: hidden; white-space: nowrap; color: #f8fafc;" title="{file_name}">{file_name}</h5>
                    <div style="margin-top: 6px; margin-bottom: 10px;">
                        {badge_html} <span style="font-size: 0.76rem; color: #94a3b8; margin-left: 5px;">{file_size_str}</span>
                    </div>
                    <div style="font-size: 0.78rem; color: #cbd5e1; margin-bottom: 12px;">
                        🔢 <b>Chunks:</b> {chunks_count}<br>
                        ⏱ <b>Status:</b> Indexed ✓<br>
                        📅 <b>Date:</b> {last_indexed}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
            
            # Action triggers inside the card
            col_btn1, col_btn2 = st.columns(2)
            with col_btn1:
                if st.button("🗑️ Delete", key=f"del_doc_{doc_hash}", use_container_width=True):
                    index_manager.delete_document(doc_hash)
                    st.success(f"Deleted {file_name}")
                    time.sleep(0.5)
                    st.rerun()
            with col_btn2:
                if st.button("🔄 Re-index", key=f"re_doc_{doc_hash}", use_container_width=True):
                    if file_path.exists():
                        with st.spinner(f"Re-indexing {file_name}..."):
                            index_manager.delete_document(doc_hash)
                            parser = ParserFactory.get_parser(ext.lower())
                            parsed_docs = parser.parse(str(file_path))
                            from src.text_processing import DocumentConverter, ChunkingEngine
                            from src.embedding import EmbeddingManager
 
                            cat = "image" if ext in ["png", "jpg", "jpeg", "bmp", "tiff"] else (
                                "audio" if ext in ["mp3", "wav", "m4a", "flac"] else ext
                            )
                            ud = DocumentConverter.convert(parsed_docs, file_name, cat, 0.0)
                            chunks = ChunkingEngine.chunk_document(ud, st.session_state.get("ui_chunk_size", 500), st.session_state.get("ui_chunk_overlap", 100))
                            emb_manager = EmbeddingManager()
                            vectors, updated_chunks = emb_manager.embed_chunks(chunks)
                            index_manager.add_vectors_and_metadata(vectors, updated_chunks)
                            st.success(f"Re-indexed {file_name}!")
                            time.sleep(0.5)
                            st.rerun()
                    else:
                        st.error("Source file missing.")
                        
            # Media player / extracted text preview inside an expander
            if file_path.exists() and ext.lower() in ["png", "jpg", "jpeg", "bmp", "tiff", "mp3", "wav", "m4a", "flac"]:
                with st.expander("👁️ Preview File", expanded=False):
                    if ext.lower() in ["png", "jpg", "jpeg", "bmp", "tiff"]:
                        st.image(str(file_path), use_container_width=True)
                    elif ext.lower() in ["mp3", "wav", "m4a", "flac"]:
                        st.audio(str(file_path))

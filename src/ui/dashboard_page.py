import streamlit as st
import json
import datetime
import pandas as pd
from pathlib import Path
from src.config.settings import DATA_DIR, UPLOAD_DIR, MODELS_DIR, OCR_EASYOCR_MODEL_DIR, LLM_MODEL_NAME, EMBEDDING_MODEL_NAME

def render_dashboard_page(index_manager, llm_manager, chat_db):
    """Renders user-focused System Analytics & Overview Dashboard (Part 5)."""
    st.markdown("<h2 style='margin-top:0px; margin-bottom: 2px;'>📊 Analytics Dashboard</h2>", unsafe_allow_html=True)
    st.markdown("<span style='color: #94a3b8; font-size: 0.9rem; margin-bottom: 15px; display: inline-block;'>Real-time metrics, system health checks, document statistics, and response latency analytics.</span>", unsafe_allow_html=True)

    # 1. Fetch Real Database Telemetry
    all_docs = index_manager.metadata_store.get_all_documents()
    total_docs = len(all_docs)
    total_chunks = index_manager.metadata_store.get_index_stats().get("total_vectors", 0)

    user_messages = []
    assistant_messages = []
    total_conversations = 0

    try:
        with chat_db._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM messages WHERE role = 'user'")
            user_messages = [dict(row) for row in cursor.fetchall()]
            
            cursor.execute("SELECT * FROM messages WHERE role = 'assistant'")
            assistant_messages = [dict(row) for row in cursor.fetchall()]
            
            cursor.execute("SELECT COUNT(*) FROM conversations")
            total_conversations = cursor.fetchone()[0]
    except Exception as e:
        st.warning(f"Unable to read chat telemetry from database: {e}")

    # Fetch conversation documents map to support filtering
    conversations_map = {}
    try:
        with chat_db._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT id, uploaded_docs_json FROM conversations")
            for row in cursor.fetchall():
                docs = json.loads(row["uploaded_docs_json"]) if row["uploaded_docs_json"] else []
                conversations_map[row["id"]] = docs
    except Exception:
        pass

    # 2. Interactive Filters Row (Phase 9)
    st.markdown("### 🎛️ Filter Telemetry")
    col_f1, col_f2, col_f3 = st.columns(3)
    
    with col_f1:
        time_range = st.selectbox(
            "Time Range Filter:",
            options=["All Time", "Today", "Last 7 Days", "Last 30 Days"],
            key="dash_time_range"
        )
    with col_f2:
        doc_filenames = ["All Documents"] + [d["file_name"] for d in all_docs if d.get("file_name")]
        selected_doc = st.selectbox(
            "Filter by Target Document:",
            options=doc_filenames,
            key="dash_selected_doc"
        )
    with col_f3:
        all_intents = ["All Intents", "QUESTION", "SUMMARIZATION", "COMPARISON", "QUIZ", "NOTES", "ACTION_ITEMS", "TIMELINE", "PEOPLE", "ORGANIZATIONS", "CONTACTS", "FACT_LOOKUP", "GENERAL_QA"]
        selected_intent = st.selectbox(
            "Filter by Intent Type:",
            options=all_intents,
            key="dash_selected_intent"
        )

    # 3. Filter Telemetry Data Lists based on selections
    filtered_user = []
    filtered_asst = []
    today_date = datetime.date.today()

    def check_time_range(ts_str):
        if not ts_str:
            return True
        # Timestamp format: "2026-08-18 12:23:23"
        d_str = ts_str.split(" ")[0].split("T")[0]
        try:
            d = datetime.datetime.strptime(d_str, "%Y-%m-%d").date()
            if time_range == "Today":
                return d == today_date
            elif time_range == "Last 7 Days":
                return (today_date - d).days <= 7
            elif time_range == "Last 30 Days":
                return (today_date - d).days <= 30
            return True
        except ValueError:
            return True

    # Filter assistant responses
    for msg in assistant_messages:
        ts = msg.get("timestamp")
        cid = msg.get("conversation_id")
        intent = msg.get("intent") or "GENERAL_QA"
        sources = json.loads(msg["sources_json"]) if msg.get("sources_json") else []
        
        if not check_time_range(ts):
            continue
            
        if selected_doc != "All Documents":
            has_doc = any(selected_doc == s.get("file") for s in sources)
            if not has_doc and cid in conversations_map:
                has_doc = selected_doc in conversations_map[cid]
            if not has_doc:
                continue
                
        if selected_intent != "All Intents" and intent != selected_intent:
            continue
            
        filtered_asst.append(msg)

    # Filter user queries
    for msg in user_messages:
        ts = msg.get("timestamp")
        cid = msg.get("conversation_id")
        
        if not check_time_range(ts):
            continue
            
        if selected_doc != "All Documents" and cid in conversations_map:
            if selected_doc not in conversations_map[cid]:
                continue
                
        filtered_user.append(msg)

    # 4. Compute Metrics
    latencies = []
    similarities = []
    fallbacks = 0
    intents_dist = {}
    
    ret_times = []
    cb_times = []
    pb_times = []
    llm_times = []
    val_times = []
    
    for msg in filtered_asst:
        diag = json.loads(msg["diagnostics_json"]) if msg.get("diagnostics_json") else {}
        
        lat = diag.get("inference_time_ms") or diag.get("total_response_latency_ms") or 0.0
        if lat > 0:
            latencies.append(lat)
            
        sim = diag.get("average_similarity") or diag.get("highest_similarity") or 0.0
        if sim > 0:
            similarities.append(sim)
            
        if diag.get("fallback_trigger_stage", "NONE") != "NONE" or msg.get("content", "").startswith("The uploaded document contains limited information"):
            fallbacks += 1
            
        intent = msg.get("intent") or diag.get("intent_category") or "Other"
        intents_dist[intent] = intents_dist.get(intent, 0) + 1
        
        ret_t = diag.get("query_embedding_time_ms", 0) + diag.get("faiss_search_time_ms", 0) + diag.get("metadata_lookup_time_ms", 0)
        cb_t = diag.get("context_assembly_time_ms", 0)
        pb_t = diag.get("prompt_construction_time_ms", 0)
        llm_t = diag.get("inference_time_ms", 0)
        val_t = diag.get("total_response_latency_ms", 0) - (ret_t + cb_t + pb_t + llm_t)
        if val_t < 0: val_t = 0.0
        
        if lat > 0:
            ret_times.append(ret_t)
            cb_times.append(cb_t)
            pb_times.append(pb_t)
            llm_times.append(llm_t)
            val_times.append(val_t)

    upload_files = list(UPLOAD_DIR.glob("*")) if UPLOAD_DIR.exists() else []
    total_upload_bytes = sum(f.stat().st_size for f in upload_files if f.is_file())
    total_upload_mb = total_upload_bytes / (1024 * 1024)

    avg_response_ms = sum(latencies) / len(latencies) if latencies else 0.0
    avg_similarity_pct = (sum(similarities) / len(similarities)) if similarities else None
    fallback_rate_pct = (fallbacks / len(filtered_asst) * 100.0) if filtered_asst else 0.0

    # 5. Render Metric KPI Cards (Section 1)
    # 5. Helper function for Metric Cards
    def render_metric_card(icon: str, label: str, value: str, desc: str):
        st.markdown(
            f"""
            <div style="background: rgba(30, 41, 59, 0.4); border-radius: 12px; border: 1px solid rgba(255, 255, 255, 0.06); padding: 16px; min-height: 100px; display: flex; flex-direction: column; justify-content: space-between; backdrop-filter: blur(8px);">
                <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 4px;">
                    <span style="font-size: 0.78rem; color: #94a3b8; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px;">{label}</span>
                    <span style="font-size: 1.1rem;">{icon}</span>
                </div>
                <div>
                    <span style="font-size: 1.7rem; font-weight: 800; color: #f8fafc; line-height: 1.1;">{value}</span>
                    <div style="font-size: 0.7rem; color: #64748b; margin-top: 3px;">{desc}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    # Helper function for Health Cards
    def render_health_card(name: str, status: str, check_time: str, desc: str, is_healthy: bool):
        bg_color = "rgba(16, 185, 129, 0.08)" if is_healthy else "rgba(239, 68, 68, 0.08)"
        border_color = "rgba(16, 185, 129, 0.25)" if is_healthy else "rgba(239, 68, 68, 0.25)"
        text_color = "#34d399" if is_healthy else "#f87171"
        
        st.markdown(
            f"""
            <div style="background: {bg_color}; border: 1px solid {border_color}; border-radius: 10px; padding: 12px; min-height: 80px; display: flex; flex-direction: column; justify-content: space-between; margin-bottom: 8px;">
                <div>
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 2px;">
                        <span style="font-weight: 700; font-size: 0.82rem; color: #f8fafc;">{name}</span>
                        <span style="font-size: 0.7rem; font-weight: 700; color: {text_color}; text-transform: uppercase; letter-spacing: 0.5px;">{status}</span>
                    </div>
                    <p style="font-size: 0.7rem; color: #cbd5e1; margin: 0; line-height: 1.25;">{desc}</p>
                </div>
                <div style="font-size: 0.65rem; color: #94a3b8; margin-top: 4px;">
                    Checked: {check_time}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    # 🖥️ System Health Calculations
    ollama_online = llm_manager.client.is_server_running()
    faiss_ok = (index_manager.engine is not None and index_manager.engine.index is not None)
    
    sqlite_ok = False
    try:
        chat_db.get_stats()
        sqlite_ok = True
    except Exception:
        pass
        
    emb_ok = (MODELS_DIR / "embeddings").exists()
    ocr_ok = (OCR_EASYOCR_MODEL_DIR / "craft_mlt_25k.pth").exists()
    whisper_ok = (MODELS_DIR / "faster_whisper" / "models--Systran--faster-whisper-base").exists()
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # ==================== ROW 1: KPI cards: Documents, Chunks, Queries, Conversations ====================
    st.markdown("#### 🏆 Workspace KPIs")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_metric_card("📚", "Indexed Docs", f"{total_docs}", "Total documents in local vector index")
    with col2:
        render_metric_card("🗂️", "Total Chunks", f"{total_chunks}", "Total text chunks embedded")
    with col3:
        render_metric_card("💬", "Queries Filtered", f"{len(filtered_user)}", "Active search sessions")
    with col4:
        render_metric_card("🗣️", "Conversations", f"{total_conversations}", "Total conversation threads")
        
    st.markdown("<div style='margin-top: 10px;'></div>", unsafe_allow_html=True)

    # ==================== ROW 2: Performance KPIs: Avg response time, Avg retrieval similarity, Fallback rate, Storage ====================
    st.markdown("#### ⚡ Performance Metrics")
    col5, col6, col7, col8 = st.columns(4)
    with col5:
        time_str = f"{avg_response_ms/1000.0:.2f} s" if avg_response_ms > 0 else "N/A"
        render_metric_card("⚡", "Avg Response Time", time_str, "Average latency of offline LLM generation")
    with col6:
        sim_str = f"{avg_similarity_pct:.2f}" if avg_similarity_pct is not None else "N/A"
        sim_desc = "Cosine similarity score (0-1)" if avg_similarity_pct is not None else "No queries run or matched yet"
        render_metric_card("🎯", "Avg Similarity", sim_str, sim_desc)
    with col7:
        fb_str = f"{fallback_rate_pct:.1f}%" if filtered_asst else "N/A"
        render_metric_card("🛡️", "Fallback Rate", fb_str, "Queries redirected to grounded fallback")
    with col8:
        render_metric_card("💾", "Storage Used", f"{total_upload_mb:.2f} MB", "Disk space occupied by uploaded documents")

    st.markdown("<hr style='margin-top: 15px; margin-bottom: 15px;' />", unsafe_allow_html=True)

    # ==================== ROW 3: Main charts: Query activity over time, Response latency breakdown ====================
    col_r3_left, col_r3_right = st.columns(2)
    
    with col_r3_left:
        st.markdown("### 📈 Query Activity Trends")
        query_dates = {}
        for m in filtered_user:
            ts = m.get("timestamp", "")
            if ts:
                d_str = ts.split(" ")[0].split("T")[0]
                query_dates[d_str] = query_dates.get(d_str, 0) + 1

        if len(filtered_user) == 0:
            st.info("ℹ️ No historical query data available.")
        elif len(filtered_user) == 1:
            st.markdown(
                """
                <div style="background: rgba(30, 41, 59, 0.4); border-radius: 8px; padding: 25px; border: 1px solid rgba(255, 255, 255, 0.05); text-align: center; margin-top: 15px;">
                    <span style="font-size: 1.15rem; font-weight: 700; color: #818cf8;">📈 1 Query Recorded</span>
                    <p style="font-size: 0.82rem; color: #94a3b8; margin: 6px 0 0 0;">Activity Status: Active 🟢</p>
                </div>
                """,
                unsafe_allow_html=True
            )
        else:
            df_queries = pd.DataFrame(list(query_dates.items()), columns=["Date", "Queries"]).sort_values("Date")
            st.area_chart(df_queries.set_index("Date"), height=180)

    with col_r3_right:
        st.markdown("### ⚡ Pipeline Latency Breakdown")
        if not latencies:
            st.info("No performance latency timings recorded for selected filters.")
        else:
            avg_ret = sum(ret_times) / len(ret_times)
            avg_cb = sum(cb_times) / len(cb_times)
            avg_pb = sum(pb_times) / len(pb_times)
            avg_llm = sum(llm_times) / len(llm_times)
            avg_val = sum(val_times) / len(val_times)
            
            total_time = avg_ret + avg_cb + avg_pb + avg_llm + avg_val
            if total_time > 0:
                p_ret = max(1, int(avg_ret / total_time * 20))
                p_cb = max(1, int(avg_cb / total_time * 20))
                p_pb = max(1, int(avg_pb / total_time * 20))
                p_llm = max(1, int(avg_llm / total_time * 20))
                p_val = max(1, int(avg_val / total_time * 20))
                
                st.markdown(
                    f"""
                    <div style="font-family: monospace; font-size: 0.82rem; line-height: 1.6; color: #cbd5e1; background: rgba(15, 23, 42, 0.4); border-radius: 8px; padding: 14px; border: 1px solid rgba(255, 255, 255, 0.05);">
                        <div style="margin-bottom: 6px; font-weight: 700; color: #f8fafc;">Average Pipeline Latencies (Total: {total_time:.1f} ms)</div>
                        <div style="display: grid; grid-template-columns: 140px 1fr; gap: 8px; align-items: center;">
                            <span>Retrieval ({avg_ret:.1f}ms)</span>
                            <span style="color: #10b981; font-size: 1.15rem; letter-spacing: 1px;">{"█" * p_ret}</span>
                            <span>Context Build ({avg_cb:.1f}ms)</span>
                            <span style="color: #3b82f6; font-size: 1.15rem; letter-spacing: 1px;">{"█" * p_cb}</span>
                            <span>Prompt Build ({avg_pb:.1f}ms)</span>
                            <span style="color: #818cf8; font-size: 1.15rem; letter-spacing: 1px;">{"█" * p_pb}</span>
                            <span>LLM Generation ({avg_llm:.1f}ms)</span>
                            <span style="color: #fbbf24; font-size: 1.15rem; letter-spacing: 1px;">{"█" * p_llm}</span>
                            <span>Validation ({avg_val:.1f}ms)</span>
                            <span style="color: #ef4444; font-size: 1.15rem; letter-spacing: 1px;">{"█" * p_val}</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

    st.markdown("<hr style='margin-top: 15px; margin-bottom: 15px;' />", unsafe_allow_html=True)

    # ==================== ROW 4: Intent distribution, Document type distribution ====================
    col_r4_left, col_r4_right = st.columns(2)
    
    with col_r4_left:
        st.markdown("### 🎯 Intent Type Distribution")
        if not intents_dist:
            st.info("No intent classification telemetry recorded for selected filters.")
        elif len(filtered_asst) < 3:
            st.markdown("<div style='display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px;'>", unsafe_allow_html=True)
            for intent, count in intents_dist.items():
                st.markdown(
                    f"""
                    <div style="background: rgba(99, 102, 241, 0.1); padding: 8px 12px; border-radius: 6px; border: 1px solid rgba(99, 102, 241, 0.2); font-size: 0.8rem; color: #cbd5e1; font-weight: 600;">
                        🎯 {intent}: {count}
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            st.markdown("</div>", unsafe_allow_html=True)
        else:
            df_intents = pd.DataFrame(list(intents_dist.items()), columns=["Intent Type", "Count"]).sort_values("Count", ascending=False)
            import altair as alt
            chart_intents = alt.Chart(df_intents).mark_bar(cornerRadiusEnd=4).encode(
                x=alt.X("Count:Q", title="Number of Queries"),
                y=alt.Y("Intent Type:N", sort="-x", title="Intent Category"),
                color=alt.value("#6366f1")
            ).properties(height=180)
            st.altair_chart(chart_intents, use_container_width=True)

    with col_r4_right:
        st.markdown("### 📄 Document Type Distribution")
        doc_types = {}
        for doc in all_docs:
            fname = doc.get("file_name")
            if fname:
                ext = fname.split(".")[-1].lower() if "." in fname else "unknown"
                doc_types[ext] = doc_types.get(ext, 0) + 1
                
        if not doc_types:
            st.info("No documents indexed yet.")
        else:
            df_types = pd.DataFrame(list(doc_types.items()), columns=["Type", "Count"])
            import altair as alt
            chart_types = alt.Chart(df_types).mark_bar(cornerRadiusEnd=4).encode(
                x=alt.X("Count:Q", title="Number of Documents"),
                y=alt.Y("Type:N", title="File Type"),
                color=alt.value("#c084fc")
            ).properties(height=180)
            st.altair_chart(chart_types, use_container_width=True)

    st.markdown("<hr style='margin-top: 15px; margin-bottom: 15px;' />", unsafe_allow_html=True)

    # ==================== ROW 5: Chunk distribution, System health ====================
    col_r5_left, col_r5_right = st.columns(2)
    
    with col_r5_left:
        st.markdown("### 🗂️ Document Chunk Distribution")
        if not all_docs:
            st.info("No documents indexed yet.")
        else:
            doc_chunks_data = []
            for doc in all_docs:
                doc_chunks_data.append({
                    "Document Name": doc.get("file_name", "Unknown File")[:25] + ("..." if len(doc.get("file_name", "")) > 25 else ""),
                    "Chunks": doc.get("indexed_chunks", 0)
                })
            df_chunks = pd.DataFrame(doc_chunks_data).sort_values("Chunks", ascending=False)
            
            import altair as alt
            chart_chunks = alt.Chart(df_chunks).mark_bar(cornerRadiusEnd=4).encode(
                x=alt.X("Chunks:Q", title="Total embedded chunks"),
                y=alt.Y("Document Name:N", sort="-x", title="Indexed File"),
                color=alt.value("#10b981")
            ).properties(height=200)
            st.altair_chart(chart_chunks, use_container_width=True)

    with col_r5_right:
        st.markdown("### 🖥️ Index Health & System Status")
        
        sub_col1, sub_col2 = st.columns(2)
        with sub_col1:
            render_health_card("FAISS Vector Index", "Healthy 🟢" if faiss_ok else "Uninitialized 🔴", now_str, "Offline vector engine L2 index", faiss_ok)
            render_health_card("SQLite Metadata Store", "Healthy 🟢" if sqlite_ok else "Error 🔴", now_str, "Local database storage for logs", sqlite_ok)
            render_health_card("Embedding Model", "Loaded 🟢" if emb_ok else "Missing 🔴", now_str, "MiniLM local embeddings weights", emb_ok)
        with sub_col2:
            render_health_card("Ollama LLM Engine", "Online 🟢" if ollama_online else "Offline 🔴", now_str, f"Local inference server hosting {llm_manager.model_name}", ollama_online)
            render_health_card("OCR Pipeline", "Ready 🟢" if ocr_ok else "Not Ready 🔴", now_str, "EasyOCR detection model files", ocr_ok)
            render_health_card("Whisper Audio Processor", "Ready 🟢" if whisper_ok else "Not Ready 🔴", now_str, "Faster-whisper local speech models", whisper_ok)


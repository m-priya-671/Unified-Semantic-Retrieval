import streamlit as st
import time
from typing import List, Dict, Any
from src.database.chat_db import ChatDBManager
from src.services.exporter import ExportService
from src.ui.components import render_clean_citations_ui, render_empty_state
from src.utils.logger import logger

def render_chat_page(chat_db: ChatDBManager, ret_manager, llm_manager, scope_info: Dict[str, Any]):
    """Renders the main Chat Q&A workspace with compact header, user-friendly pipeline progress, and assistant feedback."""
    st.markdown("<h2 style='margin-top:0px; margin-bottom: 2px;'>🤖 Offline Multimodal RAG Assistant</h2>", unsafe_allow_html=True)
    st.markdown("<span style='color: #94a3b8; font-size: 0.9rem; margin-bottom: 15px; display: inline-block;'>Grounded, local document intelligence</span>", unsafe_allow_html=True)
    
    # Status indicators row
    all_docs = ret_manager.index_manager.metadata_store.get_all_documents()
    docs_count = len(all_docs)
    ollama_online = llm_manager.client.is_server_running()
    ollama_status = "🟢 Ollama Online" if ollama_online else "🔴 Ollama Offline"
    
    st.markdown(
        f"""
        <div style="background: rgba(30, 41, 59, 0.3); border-radius: 8px; padding: 10px 15px; margin-bottom: 15px; border: 1px solid rgba(255, 255, 255, 0.05); font-size: 0.85rem; color: #94a3b8;">
            <span style="margin-right: 15px;">🌐 <b>Status:</b> Offline Ready</span>
            <span style="margin-right: 15px;">🤖 <b>Model:</b> {llm_manager.model_name}</span>
            <span style="margin-right: 15px;">{ollama_status}</span>
            <span>📚 <b>Documents:</b> {docs_count} indexed</span>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    active_cid = st.session_state.get("active_conv_id")
    if not active_cid:
        active_cid = chat_db.create_conversation("New Chat")
        st.session_state.active_conv_id = active_cid

    conv_data = chat_db.get_conversation(active_cid)
    conv_title = conv_data.get("title", "New Chat") if conv_data else "New Chat"

    # Branch Management State
    branches = chat_db.get_branches(active_cid)
    active_branch = st.session_state.get(f"active_branch_{active_cid}", branches[0] if branches else "main")

    # Header Bar: Title, Scope & Branch Switcher & Export Menu (Part 2)
    col_h1, col_h2, col_h3 = st.columns([3, 2, 1])
    with col_h1:
        st.markdown(f"#### 📌 **{conv_title}**")
        doc_scope = scope_info.get("doc_scope", "All Documents")
        selected_docs = scope_info.get("selected_docs", [])
        
        if doc_scope == "All Documents":
            scope_badge = "🌐 Scope: All Documents"
        elif doc_scope == "Current Chat Documents":
            scope_badge = f"💬 Scope: Current Chat ({len(selected_docs)} files)"
        else:
            scope_badge = f"🎯 Scope: Selected ({len(selected_docs)} files)"
        st.caption(scope_badge)

    with col_h2:
        if len(branches) > 1:
            sel_branch = st.selectbox(
                f"🔀 Active Branch ({len(branches)} total):",
                options=branches,
                index=branches.index(active_branch) if active_branch in branches else 0,
                key=f"branch_selector_{active_cid}"
            )
            st.session_state[f"active_branch_{active_cid}"] = sel_branch
            active_branch = sel_branch
        else:
            st.caption(f"🌿 Branch: `{active_branch}`")

    with col_h3:
        messages = chat_db.get_messages(active_cid, branch_id=active_branch)
        with st.popover("📥 Export"):
            st.markdown("**Export Conversation**")
            if messages:
                md_data = ExportService.export_to_markdown(conv_title, messages)
                txt_data = ExportService.export_to_txt(conv_title, messages)
                json_data = ExportService.export_to_json(conv_title, active_cid, messages)
                
                st.download_button("📥 Markdown (.md)", data=md_data, file_name=f"{conv_title}.md", mime="text/markdown", key=f"dl_md_{active_cid}")
                st.download_button("📥 Text (.txt)", data=txt_data, file_name=f"{conv_title}.txt", mime="text/plain", key=f"dl_txt_{active_cid}")
                st.download_button("📥 JSON Diagnostics", data=json_data, file_name=f"{conv_title}_telemetry.json", mime="application/json", key=f"dl_json_{active_cid}")
            else:
                st.info("No messages to export.")

    # Collapsible Conversation Analytics Panel (Part 8)
    with st.expander("📊 Conversation Info & Analytics", expanded=False):
        analytics = chat_db.get_conversation_analytics(active_cid)
        if analytics:
            col_a1, col_a2, col_a3, col_a4, col_a5 = st.columns(5)
            col_a1.metric("Questions", analytics.get("total_questions", 0))
            col_a2.metric("AI Responses", analytics.get("total_ai_responses", 0))
            col_a3.metric("Chunks Used", analytics.get("total_chunks_retrieved", 0))
            col_a4.metric("Avg Similarity", f"{analytics.get('avg_similarity_percent', 0.0):.1f}%")
            col_a5.metric("Avg Response Time", f"{analytics.get('avg_latency_ms', 0.0):.1f} ms")

            st.markdown(f"• **Created:** `{analytics.get('created_at')}` | **Last Updated:** `{analytics.get('updated_at')}`")
            st.markdown(f"• **Pinned Status:** `{analytics.get('is_pinned')}` | **Current Branch:** `{active_branch}` | **Total Branches:** `{analytics.get('branches_count')}`")
            if analytics.get("uploaded_docs"):
                st.markdown(f"• **Documents Used:** `{', '.join(analytics['uploaded_docs'])}`")

    st.markdown("---")

    # Function to trigger prompt submission
    def submit_prompt(user_prompt: str, branch_target: str = "main", parent_msg_id: str = None):
        if not user_prompt.strip():
            return

        # Auto-update title if it's the first user message
        if not messages:
            auto_title = user_prompt.strip()[:30] + ("..." if len(user_prompt.strip()) > 30 else "")
            chat_db.rename_conversation(active_cid, auto_title)

        # 1. Save user message
        user_msg_id = chat_db.add_message(
            conversation_id=active_cid,
            role="user",
            content=user_prompt,
            parent_message_id=parent_msg_id,
            branch_id=branch_target
        )
        
        # 2. Get recent turns for context windowing
        recent_turns = chat_db.get_recent_turns(active_cid, num_turns=3, branch_id=branch_target)

        # 3. User-Friendly Pipeline Visualization (Part 10)
        with st.status("Analyzing Request & Searching Documents...", expanded=True) as status_bar:
            status_bar.write("🔍 Analyzing Request...")
            time.sleep(0.05)

            from src.retrieval.retrieval_config import RetrievalConfig
            threshold_val = st.session_state.get("qa_threshold", 0.70)
            top_k_val = st.session_state.get("qa_top_k", 5)
            dup_removal = st.session_state.get("qa_dup_removal", True)

            config = RetrievalConfig(
                top_k=int(top_k_val),
                similarity_threshold=float(threshold_val),
                duplicate_removal=dup_removal,
                retrieval_mode=st.session_state.get("ui_retrieval_mode", "Automatic"),
                selected_documents=scope_info.get("selected_docs", []),
                doc_scope=scope_info.get("doc_scope", "All Documents")
            )

            status_bar.write("🗂️ Searching Documents...")
            result = ret_manager.search(user_prompt, config=config, recent_turns=recent_turns)

            status_bar.write("📑 Preparing Context...")
            time.sleep(0.05)

            status_bar.write("🤖 Generating Response...")
            ans_res = llm_manager.generate_grounded_answer(
                retrieval_result=result,
                conversation_id=active_cid,
                recent_turns=recent_turns
            )

            status_bar.update(label="Response Generation Complete!", state="complete", expanded=False)

        # 4. Extract sources & diagnostics
        sources_payload = [
            {
                "id": c.chunk_id,
                "file": c.source_file,
                "ref": c.source_reference,
                "score": c.similarity_score,
                "text": c.chunk_text
            } for c in result.retrieved_chunks
        ] if result.success else []

        diag_payload = ans_res.diagnostics if hasattr(ans_res, "diagnostics") else {}

        # 5. Save assistant message
        chat_db.add_message(
            conversation_id=active_cid,
            role="assistant",
            content=ans_res.answer,
            sources=sources_payload,
            diagnostics=diag_payload,
            intent=result.intent,
            parent_message_id=user_msg_id,
            branch_id=branch_target
        )

        st.rerun()

    # Render Chat Message Trajectory
    if not messages:
        render_empty_state(on_chip_selected=lambda p: submit_prompt(p, branch_target=active_branch), key_prefix="chat_empty")
    else:
        last_user_prompt = ""
        for idx_msg, msg in enumerate(messages):
            if msg["role"] == "user":
                last_user_prompt = msg["content"]
                
            with st.chat_message(msg["role"]):
                # Filter out the Sources block from rendering in chat bubbles if it was appended
                raw_content = msg["content"]
                display_content = raw_content.split("\n\nSources:\n")[0] if "\n\nSources:\n" in raw_content else raw_content
                st.markdown(display_content)
 
                if msg["role"] == "assistant":
                    diag = msg.get("diagnostics", {})
                    inference_ms = diag.get("inference_time_ms", 0.0) or diag.get("total_response_latency_ms", 0.0)
                    sources = msg.get("sources", [])
 
                    # Subtle Metadata Badge Row
                    is_fallback = diag.get("fallback_trigger_stage", "NONE") != "NONE" or display_content.startswith("The uploaded document contains limited information")
                    is_grounded = not is_fallback
                    
                    grounded_badge = '<span class="meta-badge grounded">✓ Grounded</span>' if is_grounded else '<span class="meta-badge" style="color: #ef4444; border-color: rgba(239, 68, 68, 0.3); background: rgba(239, 68, 68, 0.1);">⚠ Not Grounded</span>'
                    sources_badge = f'<span class="meta-badge sources">📚 {len(sources)} Sources</span>'
                    latency_badge = f'<span class="meta-badge latency">⚡ {inference_ms/1000.0:.1f}s</span>' if inference_ms > 0 else '<span class="meta-badge latency">⚡ N/A</span>'
                    
                    # Confidence calculation based on grounding status & similarity
                    chunks_used = diag.get("chunks_included", len(sources))
                    if is_fallback or chunks_used == 0:
                        confidence_val = "No evidence"
                    else:
                        avg_sim = diag.get("average_similarity", 0.0)
                        if avg_sim == 0.0 and sources:
                            avg_sim = sum(s.get("score", 0.0) for s in sources) / len(sources)
                        
                        if avg_sim >= 0.70:
                            confidence_val = "High confidence"
                        elif avg_sim >= 0.50:
                            confidence_val = "Medium confidence"
                        else:
                            confidence_val = "Low confidence"
                    confidence_badge = f'<span class="meta-badge confidence">🎯 {confidence_val}</span>'
                    
                    st.markdown(
                        f"""
                        <div class="badge-row">
                            {grounded_badge}
                            {sources_badge}
                            {latency_badge}
                            {confidence_badge}
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
 
                    # Compact action row
                    col_act1, col_act2, _ = st.columns([2, 3, 5])
                    with col_act1:
                        if st.button("🔄 Regenerate", key=f"regen_{msg['id']}", use_container_width=True):
                            new_b = chat_db.create_new_branch(active_cid)
                            st.session_state[f"active_branch_{active_cid}"] = new_b
                            submit_prompt(last_user_prompt, branch_target=new_b)
                    with col_act2:
                        col_up, col_down = st.columns(2)
                        if col_up.button("👍", key=f"up_{msg['id']}", use_container_width=True):
                            st.toast("Feedback recorded!")
                        if col_down.button("👎", key=f"down_{msg['id']}", use_container_width=True):
                            st.toast("Feedback recorded!")
 
                    # Clean grouped sources
                    if sources:
                        render_clean_citations_ui(sources, active_query=last_user_prompt)

                    # Context-aware follow-up question chips below last answer
                    if idx_msg == len(messages) - 1:
                        last_intent = msg.get("intent") or diag.get("intent_category") or "GENERAL_QA"
                        last_entities = diag.get("detected_entities") or []
                        
                        follow_ups = []
                        if last_entities:
                            ent = last_entities[0]
                            if last_intent == "ENTITY_LOOKUP":
                                follow_ups = [
                                    f"What are {ent}'s skills?",
                                    f"Show {ent}'s projects",
                                    f"What certifications does {ent} have?"
                                ]
                            elif "skill" in last_intent.lower() or "PROJECT" in last_intent:
                                follow_ups = [
                                    f"Tell me about {ent}'s experience",
                                    f"Show {ent}'s education",
                                    f"What certifications does {ent} have?"
                                ]
                            else:
                                follow_ups = [
                                    f"What are {ent}'s skills?",
                                    f"Show {ent}'s projects",
                                    f"What is {ent}'s education?"
                                ]
                        else:
                            # General document follow-ups
                            follow_ups = [
                                "Summarize the document",
                                "Extract the primary key points",
                                "Generate a comprehension quiz"
                            ]
                            
                        if follow_ups:
                            st.markdown("<div style='margin-top: 15px; margin-bottom: 5px; font-size: 0.8rem; font-weight: 600; color: #94a3b8;'>💡 Suggested Follow-up Questions:</div>", unsafe_allow_html=True)
                            cols_f = st.columns(len(follow_ups))
                            for idx_f, f_q in enumerate(follow_ups):
                                if cols_f[idx_f].button(f_q, key=f"fup_{msg['id']}_{idx_f}", use_container_width=True):
                                    submit_prompt(f_q, branch_target=active_branch)
 
                    # Response Details & Developer Telemetry
                    if st.session_state.get("dev_mode", False):
                        with st.expander("🔧 Advanced Developer Diagnostics", expanded=False):
                            col_dev1, col_dev2, col_dev3 = st.columns(3)
                            
                            with col_dev1:
                                st.markdown("##### 🔍 Retrieval Diagnostics")
                                st.markdown(f"- **Intent:** `{msg.get('intent', diag.get('intent_category', 'N/A'))}`")
                                st.markdown(f"- **Retrieval Mode:** `{diag.get('retrieval_mode', 'N/A')}`")
                                st.markdown(f"- **Active Threshold:** `{diag.get('threshold', 0.50):.2f}`")
                                st.markdown(f"- **Retrieved Chunks:** `{diag.get('chunks_retrieved', 0)}`")
                                st.markdown(f"- **Relevant Chunks:** `{diag.get('relevant_chunks_after_filtering', 0)}`")
                                st.markdown(f"- **Similarity (Avg):** `{diag.get('average_similarity', 0.0):.4f}`")
                                st.markdown(f"- **Similarity (Max/Min):** `{diag.get('highest_similarity', 0.0):.4f} / {diag.get('lowest_similarity', 0.0):.4f}`")
                                
                            with col_dev2:
                                st.markdown("##### 📝 Prompt Diagnostics")
                                st.markdown(f"- **System Prompt:** `{diag.get('system_prompt_chars', 0)} chars`")
                                st.markdown(f"- **Available Budget:** `{diag.get('available_context_budget', 0)} chars`")
                                st.markdown(f"- **Retrieved Context:** `{diag.get('retrieved_context_chars', 0)} chars`")
                                st.markdown(f"- **Context Utilization:** `{diag.get('context_utilization_percent', 0.0):.2f}%`")
                                st.markdown(f"- **Prompt Size:** `{diag.get('prompt_length', 0)} chars`")
                                st.markdown(f"- **Remaining Budget:** `{diag.get('remaining_budget', 0)} chars`")
                                
                            with col_dev3:
                                st.markdown("##### 🛡️ Grounding Validation")
                                st.markdown(f"- **Validation Status:** `{'Passed' if diag.get('validation_passed', True) else 'Failed'}`")
                                st.markdown(f"- **Semantic Score:** `{diag.get('semantic_similarity_score', 0.0):.2f}`")
                                st.markdown(f"- **Unsupported Entities:** `{len(diag.get('unsupported_entities_found', []))}`")
                                if diag.get('unsupported_claims_found'):
                                    st.markdown(f"- **Unsupported Details:** `{diag.get('unsupported_claims_found')}`")
                                st.markdown(f"- **Fallback Triggered:** `{'Yes' if diag.get('fallback_trigger_stage', 'NONE') != 'NONE' else 'No'}`")
                                st.markdown(f"- **Fallback Reason:** `{diag.get('fallback_reason', 'N/A')}`")
                                st.markdown(f"- **Final Decision:** `{diag.get('final_decision', 'N/A')}`")

    # Dynamic Suggested Actions Bar above Chat Input
    from src.config.quick_actions import QUICK_ACTIONS
    actions_by_id = {a["id"]: a["prompt"] for a in QUICK_ACTIONS}
 
    all_docs = ret_manager.index_manager.metadata_store.get_all_documents()
    all_filenames = [d["file_name"] for d in all_docs if d.get("file_name")]
    doc_scope = scope_info.get("doc_scope", "All Documents")
    selected_docs = scope_info.get("selected_docs", [])
    effective_docs = all_filenames if doc_scope == "All Documents" else selected_docs
    num_docs = len(effective_docs)
    total_docs = len(all_filenames)
    
    st.markdown("<div style='margin-top: 10px; margin-bottom: 5px; font-weight: 600; font-size: 0.85rem; color: #94a3b8;'>⚡ Suggested Actions:</div>", unsafe_allow_html=True)
    if total_docs == 0:
        col_qa1, col_qa2, col_qa3, col_qa4 = st.columns(4)
        col_qa1.button("📄 Summarize", disabled=True, key="qa_dis_sum", use_container_width=True, help="Upload a document in the Documents Hub to enable.")
        col_qa2.button("📌 Key Points", disabled=True, key="qa_dis_kp", use_container_width=True)
        col_qa3.button("📊 Compare", disabled=True, key="qa_dis_comp", use_container_width=True)
        col_qa4.button("🧠 Quiz", disabled=True, key="qa_dis_quiz", use_container_width=True)
        st.caption("💡 *Tip: Go to the Documents hub to upload and index documents!*")
    elif num_docs == 0:
        col_qa1, col_qa2, col_qa3, col_qa4 = st.columns(4)
        col_qa1.button("📄 Summarize", disabled=True, key="qa_dis_sum_sc", use_container_width=True, help="Select target documents in the sidebar Search Scope expander.")
        col_qa2.button("📌 Key Points", disabled=True, key="qa_dis_kp_sc", use_container_width=True)
        col_qa3.button("📊 Compare", disabled=True, key="qa_dis_comp_sc", use_container_width=True)
        col_qa4.button("🧠 Quiz", disabled=True, key="qa_dis_quiz_sc", use_container_width=True)
        st.caption("⚠️ *Please select one or more documents in the sidebar Search Scope expander to enable actions.*")
    else:
        col_qa1, col_qa2, col_qa3, col_qa4 = st.columns(4)
        
        # Determine 3rd action button label & prompt
        act3_label = "📊 Compare" if num_docs >= 2 else "📝 Study Notes"
        act3_prompt = (
            actions_by_id["compare"]
            if num_docs >= 2 else
            actions_by_id["notes"]
        )
        
        # Summarize Action
        if col_qa1.button("📄 Summarize", key="qa_act_summarize", use_container_width=True):
            submit_prompt(actions_by_id["summarize"], branch_target=active_branch)
            
        # Key Points Action
        if col_qa2.button("📌 Key Points", key="qa_act_key_points", use_container_width=True):
            submit_prompt(actions_by_id["key_points"], branch_target=active_branch)
            
        # Compare / Notes Action depending on document count
        if col_qa3.button(act3_label, key="qa_act_action3", use_container_width=True):
            submit_prompt(act3_prompt, branch_target=active_branch)
                
        # Quiz Action
        if col_qa4.button("🧠 Generate Quiz", key="qa_act_quiz", use_container_width=True):
            submit_prompt(actions_by_id["quiz"], branch_target=active_branch)
            
        # More Actions dropdown
        more_actions = [
            "More Actions ▾",
            "📋 Action Items",
            "📅 Dates & Events",
            "👤 Key People",
            "📞 Contact Details",
            "🏢 Organizations"
        ]
        if num_docs >= 2:
            more_actions.append("📝 Study Notes")
        else:
            more_actions.append("📊 Compare Documents")
            
        sel_action = st.selectbox("More Actions Selectbox", options=more_actions, label_visibility="collapsed", key="chat_page_more_actions_sel")
        if sel_action != "More Actions ▾":
            p = ""
            if "Action Items" in sel_action:
                p = actions_by_id["action_items"]
            elif "Dates & Events" in sel_action:
                p = actions_by_id["dates_events"]
            elif "Key People" in sel_action:
                p = actions_by_id["people"]
            elif "Contact Details" in sel_action:
                p = actions_by_id["contacts"]
            elif "Organizations" in sel_action:
                p = actions_by_id["organizations"]
            elif "Study Notes" in sel_action:
                p = actions_by_id["notes"]
            elif "Compare Documents" in sel_action:
                p = actions_by_id["compare"]
            if p:
                st.session_state.chat_page_more_actions_sel = "More Actions ▾"
                submit_prompt(p, branch_target=active_branch)
 
    # Chat Input Box
    if prompt_input := st.chat_input("Ask anything about your documents...", disabled=st.session_state.get("generating", False)):
        with st.chat_message("user"):
            st.markdown(prompt_input)
        submit_prompt(prompt_input, branch_target=active_branch)

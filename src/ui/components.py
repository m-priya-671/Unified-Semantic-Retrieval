import re
import streamlit as st
from typing import List, Dict, Any

def inject_custom_css():
    """Injects modern desktop production styling, custom typography, dark theme glassmorphism cards, and prompt chip styles."""
    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=Plus+Jakarta+Sans:wght@300;400;500;600;700&display=swap');

        /* Global Typography & Spacing */
        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        h1, h2, h3, h4, h5, h6 {
            font-family: 'Outfit', sans-serif !important;
            font-weight: 700 !important;
            letter-spacing: -0.02em;
        }

        /* Compact Header Padding */
        .block-container {
            padding-top: 1.8rem !important;
            padding-bottom: 2rem !important;
            max-width: 1200px !important;
        }

        /* Banner styling */
        .app-title {
            background: linear-gradient(135deg, #818cf8 0%, #c084fc 50%, #f472b6 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-size: 2.2rem;
            font-weight: 800;
            margin-bottom: 2px;
            padding-bottom: 2px;
        }

        .app-subtitle {
            color: #94a3b8;
            font-size: 0.9rem;
            font-weight: 400;
            margin-top: 0px;
            margin-bottom: 12px;
        }

        /* Glassmorphism Cards */
        .glass-card {
            background: rgba(30, 41, 59, 0.5);
            border-radius: 12px;
            border: 1px solid rgba(255, 255, 255, 0.08);
            padding: 14px 18px;
            margin-bottom: 12px;
            backdrop-filter: blur(12px);
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.2);
            transition: border-color 0.2s ease, transform 0.2s ease;
        }

        .glass-card:hover {
            border-color: rgba(99, 102, 241, 0.4);
            transform: translateY(-1px);
        }

        /* Source Card */
        .source-card {
            background: rgba(15, 23, 42, 0.7);
            border-radius: 10px;
            border: 1px solid rgba(255, 255, 255, 0.1);
            padding: 12px 14px;
            margin-bottom: 10px;
        }

        .source-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-weight: 600;
            font-size: 0.86rem;
            color: #f8fafc;
            margin-bottom: 6px;
        }

        .source-meta {
            font-size: 0.78rem;
            color: #94a3b8;
            margin-bottom: 8px;
        }

        .source-preview {
            font-family: monospace;
            font-size: 0.8rem;
            color: #cbd5e1;
            background: rgba(0, 0, 0, 0.4);
            padding: 10px;
            border-radius: 6px;
            white-space: pre-wrap;
            border-left: 3px solid #6366f1;
            line-height: 1.5;
        }

        /* Evidence highlight */
        mark.evidence-highlight {
            background: rgba(234, 179, 8, 0.25) !important;
            color: #fef08a !important;
            padding: 2px 6px !important;
            border-radius: 4px !important;
            border: 1px solid rgba(234, 179, 8, 0.4) !important;
            font-weight: 600 !important;
        }

        /* File Badges */
        .badge {
            padding: 3px 10px;
            border-radius: 16px;
            font-size: 0.7rem;
            font-weight: 700;
            display: inline-block;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }

        .badge-pdf { background: #ef4444; color: white !important; }
        .badge-docx { background: #3b82f6; color: white !important; }
        .badge-image { background: #10b981; color: white !important; }
        .badge-audio { background: #a855f7; color: white !important; }
        .badge-generic { background: #64748b; color: white !important; }

        /* Empty state card */
        .empty-state {
            text-align: center;
            padding: 35px 20px;
            border: 2px dashed rgba(255, 255, 255, 0.1);
            border-radius: 16px;
            margin: 15px 0;
            background: rgba(30, 41, 59, 0.2);
        }

        .empty-state-icon {
            font-size: 2.4rem;
            margin-bottom: 8px;
        }

        .empty-state-title {
            font-size: 1.15rem;
            font-weight: 700;
            color: #f8fafc;
            margin-bottom: 6px;
        }

        .empty-state-desc {
            font-size: 0.88rem;
            color: #94a3b8;
            margin-bottom: 16px;
        }

        /* Prompt Chips */
        .chip-grid {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            justify-content: center;
            margin-top: 10px;
        }

        /* Markdown Table Styling */
        .stMarkdown table {
            width: 100% !important;
            border-collapse: collapse !important;
            margin: 10px 0 !important;
            border-radius: 8px !important;
            overflow: hidden !important;
        }
        .stMarkdown th {
            background: rgba(99, 102, 241, 0.2) !important;
            color: #f8fafc !important;
            padding: 8px 12px !important;
            border: 1px solid rgba(255, 255, 255, 0.12) !important;
            font-weight: 700 !important;
        }
        .stMarkdown td {
            padding: 8px 12px !important;
            border: 1px solid rgba(255, 255, 255, 0.08) !important;
            color: #cbd5e1 !important;
        }

        /* Chat Message Cards */
        .user-chat-bubble {
            background: rgba(99, 102, 241, 0.12);
            border-radius: 12px;
            border: 1px solid rgba(99, 102, 241, 0.2);
            padding: 12px 16px;
            margin-bottom: 12px;
            color: #f8fafc;
        }
        
        .assistant-chat-bubble {
            background: rgba(30, 41, 59, 0.4);
            border-radius: 12px;
            border: 1px solid rgba(255, 255, 255, 0.05);
            padding: 16px 20px;
            margin-bottom: 12px;
            color: #cbd5e1;
        }

        .badge-row {
            display: flex;
            flex-wrap: wrap;
            gap: 6px;
            margin-top: 8px;
            margin-bottom: 4px;
        }

        .meta-badge {
            background: rgba(255, 255, 255, 0.06);
            border: 1px solid rgba(255, 255, 255, 0.1);
            color: #94a3b8;
            font-size: 0.72rem;
            font-weight: 600;
            padding: 3px 8px;
            border-radius: 4px;
            display: inline-flex;
            align-items: center;
        }

        .meta-badge.grounded {
            background: rgba(16, 185, 129, 0.1);
            border-color: rgba(16, 185, 129, 0.3);
            color: #34d399;
        }

        .meta-badge.sources {
            background: rgba(99, 102, 241, 0.1);
            border-color: rgba(99, 102, 241, 0.3);
            color: #818cf8;
        }

        .meta-badge.latency {
            background: rgba(245, 158, 11, 0.1);
            border-color: rgba(245, 158, 11, 0.3);
            color: #fbbf24;
        }

        .meta-badge.confidence {
            background: rgba(139, 92, 246, 0.1);
            border-color: rgba(139, 92, 246, 0.3);
            color: #a78bfa;
        }
    </style>
    """, unsafe_allow_html=True)

def render_file_badge(ext: str) -> str:
    """Returns HTML for file type badge."""
    ext_lower = ext.lower()
    badge_cls = "badge-pdf" if ext_lower == "pdf" else (
        "badge-docx" if ext_lower == "docx" else (
            "badge-image" if ext_lower in ["png", "jpg", "jpeg", "bmp", "tiff"] else (
                "badge-audio" if ext_lower in ["mp3", "wav", "m4a", "flac"] else "badge-generic"
            )
        )
    )
    return f'<span class="badge {badge_cls}">{ext.upper()}</span>'

def highlight_evidence_text(text: str, query: str = "") -> str:
    """Highlights key search terms within text snippet using HTML <mark> tags."""
    if not text or not query:
        return text
    
    # Extract keywords (length > 3)
    keywords = [re.escape(w) for w in query.strip().split() if len(w) > 3]
    if not keywords:
        return text
        
    pattern = re.compile(r'(' + '|'.join(keywords) + r')', re.IGNORECASE)
    highlighted = pattern.sub(r'<mark class="evidence-highlight">\1</mark>', text)
    return highlighted

def render_source_panel(sources: List[Dict[str, Any]], active_query: str = "", expanded: bool = False):
    """Renders expandable source citations panel with Clickable Source, Page, Similarity %, and Highlighted Evidence."""
    if not sources:
        return
        
    with st.expander(f"📖 View Evidence Citations ({len(sources)} Sources)", expanded=expanded):
        for idx, src in enumerate(sources, 1):
            file_name = src.get("file", "Unknown Document")
            ref = src.get("ref", "N/A")
            score = src.get("score", 0.0)
            chunk_id = src.get("id", "").split("_")[-1]
            text = src.get("text", "")
            ext = file_name.split(".")[-1] if "." in file_name else "doc"
            
            highlighted_text = highlight_evidence_text(text, active_query)
            
            st.markdown(
                f"""
                <div class="source-card">
                    <div class="source-header">
                        <span>📄 Source #{idx}: <b>{file_name}</b> {render_file_badge(ext)}</span>
                        <span style="color: #818cf8; font-weight: 700;">{score * 100:.1f}% Match</span>
                    </div>
                    <div class="source-meta">
                        📍 Location: <b>{ref}</b> &nbsp;|&nbsp; 🔢 Chunk: <b>#{chunk_id}</b>
                    </div>
                    <div class="source-preview">{highlighted_text}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

def render_empty_state(on_chip_selected=None, title="Offline Multimodal RAG Assistant", description="Your documents stay on this machine.", icon="🤖", key_prefix="empty_chip"):
    """Renders clean empty-state card with helpful prompt suggestions (Part 9)."""
    st.markdown(
        f"""
        <div class="empty-state">
            <div class="empty-state-icon">{icon}</div>
            <div class="empty-state-title">{title}</div>
            <div class="empty-state-desc" style="color: #64748b; font-style: italic;">🔐 {description}</div>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    if on_chip_selected is not None:
        from src.config.quick_actions import QUICK_ACTIONS
        actions_by_id = {a["id"]: a["prompt"] for a in QUICK_ACTIONS}
        examples = [
            {"label": "📄 Summarize", "prompt": actions_by_id["summarize"]},
            {"label": "📌 Key Points", "prompt": actions_by_id["key_points"]},
            {"label": "📊 Compare", "prompt": actions_by_id["compare"]},
            {"label": "📝 Study Notes", "prompt": actions_by_id["notes"]},
            {"label": "🧠 Generate Quiz", "prompt": actions_by_id["quiz"]}
        ]

        st.markdown("<div style='text-align: center; margin-bottom: 12px; font-weight: 600; font-size: 0.9rem; color: #94a3b8;'>Select a quick analysis to start:</div>", unsafe_allow_html=True)
        cols = st.columns(5)
        for idx, ex in enumerate(examples):
            col = cols[idx % 5]
            if col.button(ex["label"], key=f"{key_prefix}_{idx}", use_container_width=True):
                on_chip_selected(ex["prompt"])

def render_quick_action_chips(on_action_selected, key_prefix="qa_chip"):
    """Renders modern quick action prompt chips."""
    from src.config.quick_actions import QUICK_ACTIONS
    st.markdown("**⚡ Quick Actions:**")
    cols = st.columns(5)
    for i, action in enumerate(QUICK_ACTIONS):
        col = cols[i % 5]
        btn_key = f"{key_prefix}_{action['id']}"
        if col.button(action["label"], key=btn_key, use_container_width=True):
            on_action_selected(action["prompt"])

def render_clean_citations_ui(sources: List[Dict[str, Any]], active_query: str = ""):
    """Renders cleaner merged citations UI to prevent duplication by grouping chunks under parent doc/page."""
    if not sources:
        return
        
    # Group chunks by (file, ref)
    grouped = {}
    for s in sources:
        fname = s.get("file") or s.get("file_name") or "Unknown Document"
        ref = s.get("ref") or s.get("source_reference") or "N/A"
        key = (fname, ref)
        if key not in grouped:
            grouped[key] = []
        grouped[key].append(s)
        
    st.markdown(
        """
        <div style="margin-top: 15px; margin-bottom: 5px; font-size: 0.82rem; font-weight: 600; color: #94a3b8; letter-spacing: 0.5px; border-bottom: 1px solid rgba(255, 255, 255, 0.08); padding-bottom: 4px; text-transform: uppercase;">
            Sources
        </div>
        """,
        unsafe_allow_html=True
    )
    
    for (fname, ref), chunks in grouped.items():
        ext = fname.split(".")[-1] if "." in fname else "doc"
        badge = render_file_badge(ext)
        count = len(chunks)
        passage_word = "passage" if count == 1 else "passages"
        
        # Display the source file and page location cleanly
        st.markdown(
            f"""
            <div style="font-weight: 600; font-size: 0.85rem; color: #cbd5e1; margin-top: 6px; display: flex; align-items: center; gap: 8px;">
                📄 {fname} <span style="font-size: 0.72rem; color: #94a3b8; background: rgba(255, 255, 255, 0.06); padding: 1px 6px; border-radius: 3px; border: 1px solid rgba(255, 255, 255, 0.08);">{ref}</span> {badge}
            </div>
            """,
            unsafe_allow_html=True
        )
        
        # Expandable passage details
        with st.expander("▶ View Evidence", expanded=False):
            for idx, c in enumerate(chunks, 1):
                score = c.get("score") or c.get("similarity_score") or 0.0
                chunk_id = c.get("id") or c.get("chunk_id") or "N/A"
                if "_" in str(chunk_id):
                    chunk_id = chunk_id.split("_")[-1]
                text = c.get("text") or c.get("chunk_text") or ""
                highlighted_text = highlight_evidence_text(text, active_query)
                
                st.markdown(
                    f"""
                    <div style="background: rgba(15, 23, 42, 0.3); border-radius: 6px; border: 1px solid rgba(255, 255, 255, 0.04); padding: 8px; margin-bottom: 6px;">
                        <div style="display: flex; justify-content: space-between; font-size: 0.74rem; color: #94a3b8; margin-bottom: 3px;">
                            <span>Passage #{idx} (Chunk #{chunk_id})</span>
                            <span style="color: #818cf8; font-weight: 600;">{score * 100:.1f}% Match</span>
                        </div>
                        <div style="font-family: monospace; font-size: 0.76rem; color: #cbd5e1; background: rgba(0, 0, 0, 0.2); padding: 8px; border-radius: 4px; white-space: pre-wrap; line-height: 1.4; border-left: 2px solid #6366f1;">{highlighted_text}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )


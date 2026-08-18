import os
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["TQDM_DISABLE"] = "1"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

for _stream_name in ("stdout", "stderr"):
    _stream = getattr(sys, _stream_name, None)
    if _stream is not None and hasattr(_stream, "flush"):
        _orig_flush = _stream.flush
        def _make_safe_flush(orig_f):
            def safe_flush():
                try:
                    orig_f()
                except Exception:
                    pass
            return safe_flush
        _stream.flush = _make_safe_flush(_orig_flush)

import streamlit as st
import time
from pathlib import Path

from src.utils.logger import logger
from src.database.chat_db import ChatDBManager
from src.retrieval import RetrievalManager
from src.ui.components import inject_custom_css
from src.ui.sidebar import render_sidebar
from src.ui.chat_page import render_chat_page
from src.ui.document_page import render_document_page
from src.ui.dashboard_page import render_dashboard_page
from src.ui.search_page import render_search_page
from src.ui.settings_page import render_settings_page

# Cached singletons
@st.cache_resource
def get_cached_index_manager():
    from src.vector_store import IndexManager
    return IndexManager()

@st.cache_resource
def get_cached_llm_manager():
    from src.llm import LLMManager
    return LLMManager()

@st.cache_resource
def get_cached_chat_db():
    return ChatDBManager()

# Page configuration
st.set_page_config(
    page_title="Offline Multimodal RAG Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inject custom desktop styling
inject_custom_css()

# Managers
index_manager = get_cached_index_manager()
llm_manager = get_cached_llm_manager()
chat_db = get_cached_chat_db()
ret_manager = RetrievalManager(index_manager=index_manager)

# Select active page in session state
if "current_page" not in st.session_state:
    st.session_state.current_page = "Chat"

# Render Sidebar Control Center
scope_info = render_sidebar(chat_db=chat_db, index_manager=index_manager, llm_manager=llm_manager)

# Page Routing
active_page = st.session_state.current_page
if active_page == "Chat":
    render_chat_page(chat_db=chat_db, ret_manager=ret_manager, llm_manager=llm_manager, scope_info=scope_info)
elif active_page == "Documents":
    render_document_page(index_manager=index_manager, chat_db=chat_db)
elif active_page == "Analytics":
    render_dashboard_page(index_manager=index_manager, llm_manager=llm_manager, chat_db=chat_db)
elif active_page == "Search":
    render_search_page(chat_db=chat_db, index_manager=index_manager)
elif active_page == "Settings":
    render_settings_page(index_manager=index_manager, chat_db=chat_db, llm_manager=llm_manager)

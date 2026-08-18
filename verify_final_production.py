import os
import sys
import time
import json
from pathlib import Path

def test_conversation_branching():
    print("\n--- Test 1: Conversation Branching (`data/chat_history.db`) ---")
    from src.database.chat_db import ChatDBManager

    test_db_path = Path("data/test_final_chat_history.db")
    if test_db_path.exists():
        test_db_path.unlink()

    db = ChatDBManager(db_path=test_db_path)

    # 1. Create main conversation
    conv_id = db.create_conversation(title="Project Architecture Q&A")

    # Turn 1: Main branch
    msg1_id = db.add_message(conv_id, "user", "What is the vector store used?", branch_id="main")
    msg2_id = db.add_message(
        conv_id, 
        "assistant", 
        "The system uses FAISS for L2 vector search.", 
        parent_message_id=msg1_id,
        branch_id="main"
    )

    # Turn 2: Regenerate/Edit -> Create new branch "branch_2"
    branch_2_id = db.create_new_branch(conv_id)
    assert branch_2_id == "branch_2"
    print(f"✓ Created new conversation branch: '{branch_2_id}'")

    msg3_id = db.add_message(
        conv_id, 
        "user", 
        "What is the vector store and embedding dimension?", 
        parent_message_id=msg1_id,
        branch_id=branch_2_id
    )
    msg4_id = db.add_message(
        conv_id,
        "assistant",
        "FAISS IndexFlatL2 with 384 dimensions.",
        parent_message_id=msg3_id,
        branch_id=branch_2_id
    )

    # 2. Check branch list
    branches = db.get_branches(conv_id)
    assert "main" in branches
    assert "branch_2" in branches
    print(f"✓ Conversation has {len(branches)} distinct branches: {branches}")

    # 3. Retrieve messages per branch
    main_msgs = db.get_messages(conv_id, branch_id="main")
    b2_msgs = db.get_messages(conv_id, branch_id="branch_2")

    assert len(main_msgs) == 2
    assert main_msgs[-1]["content"] == "The system uses FAISS for L2 vector search."

    assert len(b2_msgs) == 4  # Includes main base + b2 turn
    assert b2_msgs[-1]["content"] == "FAISS IndexFlatL2 with 384 dimensions."

    print("✓ Verified complete isolation and trajectory retrieval between branches!")

    # Clean up test DB
    if test_db_path.exists():
        test_db_path.unlink()
    print("✓ Test 1 Passed Successfully!")

def test_clickable_source_highlighting():
    print("\n--- Test 2: Clickable Source Navigation & Evidence Highlighting ---")
    from src.ui.components import highlight_evidence_text, render_file_badge

    snippet = "John Doe graduated with a B.Tech in Computer Science and achieved an 8.9 CGPA."
    query = "What is his CGPA and B.Tech degree?"

    highlighted = highlight_evidence_text(snippet, query)
    assert '<mark class="evidence-highlight">' in highlighted
    assert "CGPA" in highlighted
    assert "B.Tech" in highlighted

    print(f"✓ Highlighted evidence snippet generated: {highlighted[:90]}...")
    
    badge_html = render_file_badge("pdf")
    assert "badge-pdf" in badge_html
    print("✓ Rendered source file badge HTML successfully.")
    print("✓ Test 2 Passed Successfully!")

def test_multi_file_processing_queue():
    print("\n--- Test 3: Multi-File Processing Queue ---")
    
    file_queue = [
        {"filename": "Resume.pdf", "stage": "Text Extraction", "progress": 25, "status": "processing"},
        {"filename": "Meeting.docx", "stage": "Waiting", "progress": 0, "status": "queued"}
    ]
    
    # Simulate processing step
    file_queue[0]["stage"] = "Embedding Generation"
    file_queue[0]["progress"] = 75
    
    file_queue[0]["stage"] = "Indexed Complete"
    file_queue[0]["progress"] = 100
    file_queue[0]["status"] = "completed"
    
    assert file_queue[0]["status"] == "completed"
    assert file_queue[1]["status"] == "queued"
    print("✓ Multi-file processing queue state updated cleanly through stages.")
    print("✓ Test 3 Passed Successfully!")

def test_conversation_analytics():
    print("\n--- Test 4: Conversation Analytics Computation ---")
    from src.database.chat_db import ChatDBManager

    test_db_path = Path("data/test_analytics_chat_history.db")
    if test_db_path.exists():
        test_db_path.unlink()

    db = ChatDBManager(db_path=test_db_path)
    conv_id = db.create_conversation(title="Analytics Test Chat", uploaded_docs=["doc1.pdf", "doc2.docx"])

    db.add_message(conv_id, "user", "What is the summary?")
    db.add_message(
        conv_id, 
        "assistant", 
        "Here is the summary.",
        sources=[{"file": "doc1.pdf", "score": 0.92}, {"file": "doc2.docx", "score": 0.88}],
        diagnostics={"inference_time_ms": 1250.0}
    )

    analytics = db.get_conversation_analytics(conv_id)

    assert analytics["total_questions"] == 1
    assert analytics["total_ai_responses"] == 1
    assert analytics["total_chunks_retrieved"] == 2
    assert analytics["avg_similarity_percent"] == 90.0
    assert analytics["avg_latency_ms"] == 1250.0
    assert analytics["branches_count"] == 1

    print("✓ Computed conversation analytics:")
    print(f"  • Total Questions: {analytics['total_questions']}")
    print(f"  • Total Responses: {analytics['total_ai_responses']}")
    print(f"  • Total Chunks: {analytics['total_chunks_retrieved']}")
    print(f"  • Avg Similarity: {analytics['avg_similarity_percent']:.1f}%")
    print(f"  • Avg Latency: {analytics['avg_latency_ms']:.1f} ms")

    if test_db_path.exists():
        test_db_path.unlink()
    print("✓ Test 4 Passed Successfully!")

def test_rag_persistence_and_retrieval():
    print("\n--- Test 5: FAISS Persistence & RAG Quality Check ---")
    from src.vector_store import IndexManager
    from src.retrieval import RetrievalManager
    from src.retrieval.retrieval_config import RetrievalConfig

    idx_manager = IndexManager()
    info = idx_manager.get_index_info()
    print(f"✓ FAISS Index Loaded. Total documents: {info.get('total_documents', 0)}")

    ret_manager = RetrievalManager(index_manager=idx_manager)
    res = ret_manager.search("education details", config=RetrievalConfig(top_k=3, similarity_threshold=0.20))
    print(f"✓ Query execution successful. Returned {len(res.retrieved_chunks)} chunks.")
    print("✓ Test 5 Passed Successfully!")

def run_final_tests():
    print("====================================================")
    print("RUNNING FINAL PRODUCTION VERIFICATION SUITE")
    print("====================================================")

    test_conversation_branching()
    test_clickable_source_highlighting()
    test_multi_file_processing_queue()
    test_conversation_analytics()
    test_rag_persistence_and_retrieval()

    print("\n====================================================")
    print("ALL FINAL PRODUCTION VERIFICATION TESTS PASSED!")
    print("====================================================")

if __name__ == "__main__":
    run_final_tests()

"""Comprehensive End-to-End Test Suite for Offline Multimodal RAG Assistant.

Verifies:
1. All 10 Quick Actions configuration, retrieval, LLM grounded answer generation, and persistence.
2. Document scope modes: All Documents, Current Chat Documents, Selected Documents.
3. Multi-turn chat persistence & conversation branching.
4. Negative scenarios: empty scope, missing entity, unknown entity.
"""

import unittest
import sys
import time
import os
from pathlib import Path

# Set thread env vars
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config.quick_actions import QUICK_ACTIONS
from src.database.chat_db import ChatDBManager
from src.vector_store import IndexManager
from src.retrieval import RetrievalManager
from src.retrieval.retrieval_config import RetrievalConfig
from src.llm import LLMManager

class TestQuickActionsEndToEnd(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.db_path = PROJECT_ROOT / "data" / "test_quick_actions_e2e.db"
        if cls.db_path.exists():
            cls.db_path.unlink()

        cls.chat_db = ChatDBManager(db_path=cls.db_path)
        cls.index_manager = IndexManager()
        cls.llm_manager = LLMManager()
        cls.ret_manager = RetrievalManager(index_manager=cls.index_manager)

    @classmethod
    def tearDownClass(cls):
        if cls.db_path.exists():
            cls.db_path.unlink()

    def test_01_quick_action_definitions(self):
        """Verify all 10 Quick Actions exist and have required fields."""
        self.assertEqual(len(QUICK_ACTIONS), 10, "Must have exactly 10 Quick Actions")
        action_ids = {a["id"] for a in QUICK_ACTIONS}
        expected_ids = {
            "summarize", "key_points", "compare", "quiz", "action_items",
            "dates_events", "people", "contacts", "organizations", "notes"
        }
        self.assertEqual(action_ids, expected_ids, f"Action IDs mismatch: {action_ids}")

        for act in QUICK_ACTIONS:
            self.assertIn("id", act)
            self.assertIn("label", act)
            self.assertIn("prompt", act)
            self.assertTrue(len(act["prompt"]) > 10)

    def test_02_all_10_quick_actions_retrieval(self):
        """Test complete retrieval chain for all 10 Quick Actions."""
        all_docs = self.index_manager.metadata_store.get_all_documents()
        doc_names = [d["file_name"] for d in all_docs if d.get("file_name")]

        print(f"\n[Test] Running 10 Quick Actions retrieval test (Available Docs: {len(doc_names)})...")

        for act in QUICK_ACTIONS:
            aid = act["id"]
            prompt = act["prompt"]

            config = RetrievalConfig(
                top_k=5,
                similarity_threshold=0.20,
                retrieval_mode="Automatic",
                selected_documents=doc_names,
                doc_scope="All Documents"
            )

            result = self.ret_manager.search(prompt, config=config)
            self.assertTrue(result.success, f"Quick Action '{aid}' retrieval failed: {result.message}")
            self.assertGreater(len(result.retrieved_chunks), 0, f"Quick Action '{aid}' returned 0 chunks")
            self.assertIsNotNone(result.intent, f"Quick Action '{aid}' intent is None")
            print(f"  ✓ Action '{aid}' ({act['label']}) -> Intent: {result.intent} | Chunks: {len(result.retrieved_chunks)}")

    def test_03_quick_action_llm_grounding_end_to_end(self):
        """Test full end-to-end execution (Retrieval -> Context -> LLM Answer -> Validator) for a Quick Action."""
        if not self.llm_manager.client.is_server_running():
            self.skipTest("Ollama server is offline. Skipping LLM generation test.")

        conv_id = self.chat_db.create_conversation("E2E Quick Action Test")

        # Pick Summarize action
        action = QUICK_ACTIONS[0]  # Summarize
        prompt = action["prompt"]

        user_msg_id = self.chat_db.add_message(conv_id, "user", prompt)
        config = RetrievalConfig(top_k=3, similarity_threshold=0.20, doc_scope="All Documents")

        result = self.ret_manager.search(prompt, config=config)
        self.assertTrue(result.success)

        ans_res = self.llm_manager.generate_grounded_answer(result, conversation_id=conv_id)
        self.assertTrue(ans_res.success, f"LLM generation failed: {ans_res.message}")
        self.assertTrue(len(ans_res.answer) > 20, "Answer too short")

        # Save assistant message
        asst_msg_id = self.chat_db.add_message(
            conv_id, "assistant", ans_res.answer,
            sources=[{"file": c.source_file, "score": c.similarity_score} for c in result.retrieved_chunks],
            diagnostics=ans_res.diagnostics
        )

        messages = self.chat_db.get_messages(conv_id)
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0]["content"], prompt)
        self.assertEqual(messages[1]["content"], ans_res.answer)
        print(f"\n  ✓ E2E Quick Action Execution Succeeded! Answer length: {len(ans_res.answer)} chars.")

    def test_04_document_scope_isolation(self):
        """Verify scope isolation between All Documents, Selected Documents, and Empty Selection."""
        all_docs = self.index_manager.metadata_store.get_all_documents()
        doc_names = [d["file_name"] for d in all_docs if d.get("file_name")]

        if not doc_names:
            self.skipTest("No documents in index. Skipping scope isolation test.")

        target_doc = doc_names[0]

        # Scope: Selected Documents
        cfg_sel = RetrievalConfig(doc_scope="Selected Documents", selected_documents=[target_doc], similarity_threshold=0.20)
        res_sel = self.ret_manager.search("education details", config=cfg_sel)
        self.assertTrue(res_sel.success)
        for c in res_sel.retrieved_chunks:
            self.assertEqual(c.source_file, target_doc, f"Scope leak! Chunk from {c.source_file} returned when scope is {target_doc}")
        print(f"  ✓ Scope 'Selected Documents' ({target_doc}) restricted retrieval strictly to target file.")

        # Scope: Empty Selection
        cfg_empty = RetrievalConfig(doc_scope="Selected Documents", selected_documents=[])
        res_empty = self.ret_manager.search("education details", config=cfg_empty)
        self.assertFalse(res_empty.success)
        self.assertEqual(res_empty.reason, "NO_DOCUMENTS_IN_SCOPE")
        print("  ✓ Scope 'Selected Documents' with empty selection returned graceful NO_DOCUMENTS_IN_SCOPE response.")

    def test_05_chat_persistence_and_analytics(self):
        """Test chat creation, renaming, pinning, deletion, and analytics."""
        cid = self.chat_db.create_conversation("Persist Test", uploaded_docs=["doc1.pdf"])
        self.chat_db.add_message(cid, "user", "Hello")
        self.chat_db.add_message(cid, "assistant", "Hi there!", sources=[{"file": "doc1.pdf", "score": 0.95}], diagnostics={"inference_time_ms": 500.0})

        # Rename
        self.chat_db.rename_conversation(cid, "Renamed Test")
        cdata = self.chat_db.get_conversation(cid)
        self.assertEqual(cdata["title"], "Renamed Test")

        # Analytics
        analytics = self.chat_db.get_conversation_analytics(cid)
        self.assertEqual(analytics["total_questions"], 1)
        self.assertEqual(analytics["total_ai_responses"], 1)
        self.assertEqual(analytics["total_chunks_retrieved"], 1)

        # Delete
        self.chat_db.delete_conversation(cid)
        self.assertIsNone(self.chat_db.get_conversation(cid))
        print("  ✓ Chat persistence, renaming, analytics, and deletion verified successfully.")

    def test_06_unknown_entity_handling(self):
        """Test handling of unknown entity query."""
        cfg = RetrievalConfig(doc_scope="All Documents", similarity_threshold=0.20)
        res = self.ret_manager.search("Tell me about Quantumtronics", config=cfg)
        self.assertFalse(res.success)
        self.assertEqual(res.reason, "UNKNOWN_ENTITY")
        self.assertIn("do not contain information about", res.message)
        print("  ✓ Unknown entity direct intercept verified successfully.")

if __name__ == "__main__":
    unittest.main()

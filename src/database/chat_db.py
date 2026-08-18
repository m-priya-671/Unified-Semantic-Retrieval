import sqlite3
import time
import json
import uuid
from pathlib import Path
from contextlib import contextmanager
from typing import List, Dict, Any, Optional
from src.config.settings import DATA_DIR
from src.utils.logger import logger

CHAT_DB_PATH = DATA_DIR / "chat_history.db"

class ChatDBManager:
    """Manages persistent chat conversations, ChatGPT-style branching, and session telemetry in an isolated SQLite database."""
    
    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = str(db_path or CHAT_DB_PATH)
        self._init_db()

    @contextmanager
    def _get_connection(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def _init_db(self):
        """Creates conversations and messages tables if they do not exist, and runs schema migrations."""
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS conversations (
                        id TEXT PRIMARY KEY,
                        title TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        uploaded_docs TEXT,
                        is_pinned INTEGER DEFAULT 0,
                        runtime_profile TEXT DEFAULT 'BALANCED',
                        metadata_json TEXT
                    )
                """)
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS messages (
                        id TEXT PRIMARY KEY,
                        conversation_id TEXT NOT NULL,
                        role TEXT NOT NULL,
                        content TEXT NOT NULL,
                        timestamp TEXT NOT NULL,
                        sources_json TEXT,
                        diagnostics_json TEXT,
                        intent TEXT,
                        feedback TEXT,
                        parent_message_id TEXT,
                        branch_id TEXT DEFAULT 'main',
                        FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                    )
                """)

                # Migrations check
                cursor.execute("PRAGMA table_info(messages)")
                cols = {row["name"] for row in cursor.fetchall()}
                if "parent_message_id" not in cols:
                    cursor.execute("ALTER TABLE messages ADD COLUMN parent_message_id TEXT")
                if "branch_id" not in cols:
                    cursor.execute("ALTER TABLE messages ADD COLUMN branch_id TEXT DEFAULT 'main'")

                conn.commit()
            logger.info(f"ChatDBManager initialized successfully at {self.db_path}.")
        except Exception as e:
            logger.error(f"Failed to initialize ChatDBManager: {str(e)}")
            raise e

    def create_conversation(
        self, 
        title: str = "New Chat", 
        uploaded_docs: Optional[List[str]] = None,
        runtime_profile: str = "BALANCED"
    ) -> str:
        """Creates a new conversation record and returns its unique ID."""
        conv_id = str(uuid.uuid4())
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        docs_json = json.dumps(uploaded_docs or [])
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    INSERT INTO conversations (id, title, created_at, updated_at, uploaded_docs, is_pinned, runtime_profile, metadata_json)
                    VALUES (?, ?, ?, ?, ?, 0, ?, ?)
                    """,
                    (conv_id, title, now, now, docs_json, runtime_profile, "{}")
                )
                conn.commit()
            return conv_id
        except Exception as e:
            logger.error(f"Error creating conversation: {str(e)}")
            raise e

    def list_conversations(self) -> List[Dict[str, Any]]:
        """Returns all conversations ordered by pinned state and updated_at timestamp desc."""
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    SELECT id, title, created_at, updated_at, uploaded_docs, is_pinned, runtime_profile, metadata_json
                    FROM conversations
                    ORDER BY is_pinned DESC, updated_at DESC
                    """
                )
                rows = cursor.fetchall()
                results = []
                for row in rows:
                    item = dict(row)
                    item["uploaded_docs"] = json.loads(item["uploaded_docs"]) if item.get("uploaded_docs") else []
                    item["metadata_json"] = json.loads(item["metadata_json"]) if item.get("metadata_json") else {}
                    results.append(item)
                return results
        except Exception as e:
            logger.error(f"Error listing conversations: {str(e)}")
            return []

    def get_conversation(self, conv_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves details of a single conversation."""
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT * FROM conversations WHERE id = ?", (conv_id,))
                row = cursor.fetchone()
                if row:
                    item = dict(row)
                    item["uploaded_docs"] = json.loads(item["uploaded_docs"]) if item.get("uploaded_docs") else []
                    item["metadata_json"] = json.loads(item["metadata_json"]) if item.get("metadata_json") else {}
                    return item
        except Exception as e:
            logger.error(f"Error getting conversation {conv_id}: {str(e)}")
        return None

    def rename_conversation(self, conv_id: str, new_title: str):
        """Updates the title of a conversation."""
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                    (new_title.strip(), now, conv_id)
                )
                conn.commit()
        except Exception as e:
            logger.error(f"Error renaming conversation {conv_id}: {str(e)}")

    def toggle_pin_conversation(self, conv_id: str):
        """Toggles the pinned status of a conversation."""
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("UPDATE conversations SET is_pinned = 1 - is_pinned WHERE id = ?", (conv_id,))
                conn.commit()
        except Exception as e:
            logger.error(f"Error toggling pin on conversation {conv_id}: {str(e)}")

    def delete_conversation(self, conv_id: str):
        """Deletes a conversation and its messages."""
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("DELETE FROM messages WHERE conversation_id = ?", (conv_id,))
                cursor.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))
                conn.commit()
        except Exception as e:
            logger.error(f"Error deleting conversation {conv_id}: {str(e)}")

    def clear_all_conversations(self):
        """Clears all conversation and message history."""
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("DELETE FROM messages")
                cursor.execute("DELETE FROM conversations")
                conn.commit()
        except Exception as e:
            logger.error(f"Error clearing all conversations: {str(e)}")

    def update_conversation_docs(self, conv_id: str, docs: List[str]):
        """Updates the linked document list for a conversation."""
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        docs_json = json.dumps(docs)
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "UPDATE conversations SET uploaded_docs = ?, updated_at = ? WHERE id = ?",
                    (docs_json, now, conv_id)
                )
                conn.commit()
        except Exception as e:
            logger.error(f"Error updating docs for conversation {conv_id}: {str(e)}")

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        sources: Optional[List[Dict[str, Any]]] = None,
        diagnostics: Optional[Dict[str, Any]] = None,
        intent: Optional[str] = None,
        parent_message_id: Optional[str] = None,
        branch_id: str = "main"
    ) -> str:
        """Adds a message to a conversation with branch support and updates updated_at timestamp."""
        msg_id = str(uuid.uuid4())
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        sources_json = json.dumps(sources or [])
        diag_json = json.dumps(diagnostics or {})
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    INSERT INTO messages 
                    (id, conversation_id, role, content, timestamp, sources_json, diagnostics_json, intent, parent_message_id, branch_id)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (msg_id, conversation_id, role, content, now, sources_json, diag_json, intent or "", parent_message_id, branch_id)
                )
                cursor.execute(
                    "UPDATE conversations SET updated_at = ? WHERE id = ?",
                    (now, conversation_id)
                )
                conn.commit()
            return msg_id
        except Exception as e:
            logger.error(f"Error adding message to conversation {conversation_id}: {str(e)}")
            raise e

    def create_new_branch(self, conversation_id: str, parent_message_id: Optional[str] = None) -> str:
        """Generates a new branch identifier for an edited or regenerated turn."""
        existing_branches = self.get_branches(conversation_id)
        new_branch_id = f"branch_{len(existing_branches) + 1}"
        return new_branch_id

    def get_branches(self, conversation_id: str) -> List[str]:
        """Returns a list of distinct branch_id values for a conversation."""
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT DISTINCT branch_id FROM messages WHERE conversation_id = ? ORDER BY timestamp ASC",
                    (conversation_id,)
                )
                rows = cursor.fetchall()
                branches = [row["branch_id"] for row in rows if row["branch_id"]]
                return branches if branches else ["main"]
        except Exception as e:
            logger.error(f"Error getting branches for {conversation_id}: {str(e)}")
            return ["main"]

    def get_messages(
        self, 
        conversation_id: str, 
        branch_id: Optional[str] = None, 
        limit: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """Retrieves messages for a conversation, optionally filtered by branch_id."""
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                if branch_id and branch_id != "all":
                    query = "SELECT * FROM messages WHERE conversation_id = ? AND (branch_id = ? OR branch_id = 'main') ORDER BY timestamp ASC"
                    params = (conversation_id, branch_id)
                else:
                    query = "SELECT * FROM messages WHERE conversation_id = ? ORDER BY timestamp ASC"
                    params = (conversation_id,)

                if limit:
                    query = f"SELECT * FROM ({query} DESC LIMIT {limit}) ORDER BY timestamp ASC"

                cursor.execute(query, params)
                rows = cursor.fetchall()
                results = []
                for row in rows:
                    item = dict(row)
                    item["sources"] = json.loads(item["sources_json"]) if item.get("sources_json") else []
                    item["diagnostics"] = json.loads(item["diagnostics_json"]) if item.get("diagnostics_json") else {}
                    results.append(item)
                return results
        except Exception as e:
            logger.error(f"Error getting messages for conversation {conversation_id}: {str(e)}")
            return []

    def get_recent_turns(self, conversation_id: str, num_turns: int = 3, branch_id: str = "main") -> List[Dict[str, Any]]:
        """Retrieves recent user/assistant turns for prompt context windowing."""
        messages = self.get_messages(conversation_id, branch_id=branch_id)
        if not messages:
            return []
        return messages[-(num_turns * 2):]

    def search_conversations(self, query: str) -> List[Dict[str, Any]]:
        """Performs full-text search across conversation titles and message content."""
        if not query.strip():
            return []
        pattern = f"%{query.strip().lower()}%"
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    SELECT DISTINCT c.id, c.title, c.updated_at, m.role, m.content, m.timestamp
                    FROM conversations c
                    JOIN messages m ON c.id = m.conversation_id
                    WHERE LOWER(c.title) LIKE ? OR LOWER(m.content) LIKE ?
                    ORDER BY c.updated_at DESC
                    LIMIT 50
                    """,
                    (pattern, pattern)
                )
                rows = cursor.fetchall()
                return [dict(row) for row in rows]
        except Exception as e:
            logger.error(f"Error searching conversations with query '{query}': {str(e)}")
            return []

    def get_conversation_analytics(self, conv_id: str) -> Dict[str, Any]:
        """Calculates comprehensive session metrics for the conversation info panel."""
        conv = self.get_conversation(conv_id)
        if not conv:
            return {}

        messages = self.get_messages(conv_id)
        branches = self.get_branches(conv_id)

        user_msgs = [m for m in messages if m.get("role") == "user"]
        assistant_msgs = [m for m in messages if m.get("role") == "assistant"]

        total_chunks = 0
        similarity_scores = []
        latencies = []

        for m in assistant_msgs:
            sources = m.get("sources", [])
            total_chunks += len(sources)
            for s in sources:
                if "score" in s:
                    similarity_scores.append(s["score"])
            diag = m.get("diagnostics", {})
            if "inference_time_ms" in diag:
                latencies.append(diag["inference_time_ms"])

        avg_similarity = (sum(similarity_scores) / len(similarity_scores) * 100.0) if similarity_scores else 0.0
        avg_latency = (sum(latencies) / len(latencies)) if latencies else 0.0

        return {
            "title": conv["title"],
            "created_at": conv["created_at"],
            "updated_at": conv["updated_at"],
            "is_pinned": bool(conv.get("is_pinned", 0)),
            "uploaded_docs": conv.get("uploaded_docs", []),
            "total_questions": len(user_msgs),
            "total_ai_responses": len(assistant_msgs),
            "total_chunks_retrieved": total_chunks,
            "avg_similarity_percent": avg_similarity,
            "avg_latency_ms": avg_latency,
            "branches_count": len(branches),
            "active_branches": branches
        }

    def get_stats(self) -> Dict[str, Any]:
        """Returns aggregate database metrics for analytics dashboard."""
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT COUNT(*) FROM conversations")
                total_convs = cursor.fetchone()[0]
                cursor.execute("SELECT COUNT(*) FROM messages")
                total_msgs = cursor.fetchone()[0]
                return {
                    "total_conversations": total_convs,
                    "total_messages": total_msgs
                }
        except Exception as e:
            logger.error(f"Error fetching ChatDB stats: {str(e)}")
            return {"total_conversations": 0, "total_messages": 0}

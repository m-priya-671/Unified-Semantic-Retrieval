import sqlite3
import time
from typing import List, Dict, Any, Tuple, Optional
from src.config.settings import DATABASE_PATH
from src.utils.logger import logger

class MetadataStore:
    """Manages metadata mappings in SQLite to synchronize with FAISS indexing."""
    
    def __init__(self):
        """Initializes database path and sets up tables."""
        self.db_path = str(DATABASE_PATH)
        self._init_db()

    def _init_db(self):
        """Creates vector_metadata and document_index_status schemas if they do not exist."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                # Table 1: Chunk-level Metadata mapping to FAISS ID
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS vector_metadata (
                        faiss_id INTEGER PRIMARY KEY,
                        chunk_id TEXT UNIQUE,
                        document_id TEXT,
                        source_file TEXT,
                        source_reference TEXT,
                        chunk_text TEXT,
                        embedding_model TEXT,
                        indexed_at TEXT,
                        status TEXT,
                        document_owner TEXT,
                        entities_detected TEXT
                    )
                """)
                
                # Check and add missing columns for backward compatibility
                cursor.execute("PRAGMA table_info(vector_metadata)")
                existing_cols = {row[1] for row in cursor.fetchall()}
                if "document_owner" not in existing_cols:
                    cursor.execute("ALTER TABLE vector_metadata ADD COLUMN document_owner TEXT")
                if "entities_detected" not in existing_cols:
                    cursor.execute("ALTER TABLE vector_metadata ADD COLUMN entities_detected TEXT")

                # Table 2: Document-level indexing status
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS document_index_status (
                        document_hash TEXT PRIMARY KEY,
                        indexed_chunks INTEGER,
                        total_chunks INTEGER,
                        last_indexed TEXT,
                        index_status TEXT
                    )
                """)
                conn.commit()
            logger.info("MetadataStore database tables initialized successfully.")
        except Exception as e:
            logger.error(f"Failed to initialize MetadataStore tables: {str(e)}")
            raise e

    def is_chunk_indexed(self, chunk_id: str) -> bool:
        """Checks if a chunk has already been indexed to avoid duplicate insertions.
        
        Args:
            chunk_id: String chunk identifier.
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT 1 FROM vector_metadata WHERE chunk_id = ?", (chunk_id,))
                return cursor.fetchone() is not None
        except Exception as e:
            logger.warning(f"Failed to check chunk indexed status: {str(e)}")
        return False

    def check_entity_exists(self, entity_name: str) -> bool:
        """Checks if a target entity string exists in any document_owner, entities_detected, or source_file field."""
        if not entity_name:
            return False
        try:
            pattern = f"%{entity_name.strip().lower()}%"
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT 1 FROM vector_metadata WHERE LOWER(document_owner) LIKE ? OR LOWER(entities_detected) LIKE ? OR LOWER(source_file) LIKE ? LIMIT 1",
                    (pattern, pattern, pattern)
                )
                return cursor.fetchone() is not None
        except Exception as e:
            logger.warning(f"Failed to check entity existence: {str(e)}")
            return False

    def add_chunk_metadata_tx(
        self, 
        cursor: sqlite3.Cursor, 
        faiss_id: int, 
        chunk_id: str, 
        document_id: str, 
        source_file: str, 
        source_reference: str, 
        chunk_text: str, 
        embedding_model: str,
        document_owner: str = "Unknown",
        entities_detected: str = ""
    ):
        """Inserts a single chunk metadata mapping record within an active SQLite transaction."""
        indexed_at = time.strftime("%Y-%m-%d %H:%M:%S")
        cursor.execute(
            """
            INSERT OR REPLACE INTO vector_metadata 
            (faiss_id, chunk_id, document_id, source_file, source_reference, chunk_text, embedding_model, indexed_at, status, document_owner, entities_detected) 
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (faiss_id, chunk_id, document_id, source_file, source_reference, chunk_text, embedding_model, indexed_at, "Indexed", document_owner, entities_detected)
        )

    def update_document_status_tx(
        self, 
        cursor: sqlite3.Cursor, 
        document_hash: str, 
        indexed_chunks: int, 
        total_chunks: int, 
        index_status: str
    ):
        """Inserts or updates document level index logs within an active SQLite transaction.
        
        Args:
            cursor: Active database transaction cursor.
            document_hash: Parent document unique identifier.
            indexed_chunks: Number of chunks indexed.
            total_chunks: Parse chunks parsed.
            index_status: Execution status (e.g. Completed, Partial).
        """
        last_indexed = time.strftime("%Y-%m-%d %H:%M:%S")
        cursor.execute(
            """
            INSERT OR REPLACE INTO document_index_status 
            (document_hash, indexed_chunks, total_chunks, last_indexed, index_status) 
            VALUES (?, ?, ?, ?, ?)
            """,
            (document_hash, indexed_chunks, total_chunks, last_indexed, index_status)
        )

    def get_metadata(self, faiss_id: int) -> Dict[str, Any]:
        """Retrieves a single chunk metadata record.
        
        Args:
            faiss_id: Integer key.
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor()
                cursor.execute("SELECT * FROM vector_metadata WHERE faiss_id = ?", (faiss_id,))
                row = cursor.fetchone()
                if row:
                    return dict(row)
        except Exception as e:
            logger.error(f"Error fetching metadata for faiss_id {faiss_id}: {str(e)}")
        return None

    def get_metadata_by_ids(self, faiss_ids: List[int]) -> List[Dict[str, Any]]:
        """Retrieves multiple metadata records, preserving input ID order.
        
        Args:
            faiss_ids: List of sequential integer keys.
        """
        if not faiss_ids:
            return []
            
        try:
            # Prepare query placeholders
            placeholders = ",".join("?" for _ in faiss_ids)
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor()
                cursor.execute(
                    f"SELECT * FROM vector_metadata WHERE faiss_id IN ({placeholders})", 
                    faiss_ids
                )
                rows = cursor.fetchall()
                
                # Group by faiss_id for fast lookup
                lookup = {row["faiss_id"]: dict(row) for row in rows}
                
                # Maintain original query list order
                results = []
                for fid in faiss_ids:
                    if fid in lookup:
                        results.append(lookup[fid])
                return results
        except Exception as e:
            logger.error(f"Error fetching bulk metadata: {str(e)}")

    def get_chunks_by_filenames(self, filenames: Optional[List[str]] = None, max_chunks: int = 20) -> List[Dict[str, Any]]:
        """Retrieves document chunks directly from SQLite for document-level actions without instruction query matching."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor()
                if filenames and len(filenames) > 0:
                    placeholders = ",".join("?" for _ in filenames)
                    query = f"SELECT * FROM vector_metadata WHERE source_file IN ({placeholders}) ORDER BY faiss_id ASC LIMIT ?"
                    params = tuple(filenames) + (max_chunks,)
                else:
                    query = "SELECT * FROM vector_metadata ORDER BY faiss_id ASC LIMIT ?"
                    params = (max_chunks,)
                cursor.execute(query, params)
                rows = cursor.fetchall()
                results = []
                for row in rows:
                    item = dict(row)
                    if "similarity_score" not in item:
                        item["similarity_score"] = 0.90
                    results.append(item)
                return results
        except Exception as e:
            logger.error(f"Error fetching chunks for filenames {filenames}: {str(e)}")
            return []
            
    def check_entity_exists(self, entity_name: str) -> bool:
        """Checks if a named entity exists across document owners, filenames, entities, or chunk texts in SQLite."""
        if not entity_name:
            return True
        try:
            pattern = f"%{entity_name.strip().lower()}%"
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT 1 FROM vector_metadata 
                    WHERE LOWER(document_owner) LIKE ? 
                       OR LOWER(source_file) LIKE ? 
                       OR LOWER(entities_detected) LIKE ? 
                       OR LOWER(chunk_text) LIKE ?
                    LIMIT 1
                """, (pattern, pattern, pattern, pattern))
                return cursor.fetchone() is not None
        except Exception as e:
            logger.warning(f"Error checking entity existence for '{entity_name}': {str(e)}")
            return True

    def remove_metadata_by_document(self, cursor: sqlite3.Cursor, document_id: str) -> List[int]:
        """Deletes chunk and document logs for a file inside an active transaction.
        
        Returns:
            List of deleted faiss_id keys.
        """
        # Fetch matching faiss_id keys first
        cursor.execute("SELECT faiss_id FROM vector_metadata WHERE document_id = ?", (document_id,))
        faiss_ids = [row[0] for row in cursor.fetchall()]
        
        if faiss_ids:
            # Delete chunks metadata
            placeholders = ",".join("?" for _ in faiss_ids)
            cursor.execute(f"DELETE FROM vector_metadata WHERE faiss_id IN ({placeholders})", faiss_ids)
            
        # Delete document status
        cursor.execute("DELETE FROM document_index_status WHERE document_hash = ?", (document_id,))
        
        return faiss_ids

    def get_index_stats(self) -> Dict[str, Any]:
        """Computes statistical metrics across indexed collections."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                cursor.execute("SELECT COUNT(*) FROM vector_metadata")
                total_vectors = cursor.fetchone()[0]
                
                cursor.execute("SELECT COUNT(*) FROM document_index_status")
                total_docs = cursor.fetchone()[0]
                
                avg_chunks = 0.0
                if total_docs > 0:
                    cursor.execute("SELECT AVG(indexed_chunks) FROM document_index_status")
                    avg_chunks = round(float(cursor.fetchone()[0]), 2)
                    
                return {
                    "total_vectors": total_vectors,
                    "total_documents": total_docs,
                    "average_chunks_per_document": avg_chunks
                }
        except Exception as e:
            logger.warning(f"Failed to calculate metadata index statistics: {str(e)}")
            
        return {
            "total_vectors": 0,
            "total_documents": 0,
            "average_chunks_per_document": 0.0
        }

    def clear_all(self):
        """Clears both SQLite tables completely."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("DELETE FROM vector_metadata")
                cursor.execute("DELETE FROM document_index_status")
                conn.commit()
            logger.info("Cleared all records from vector_metadata and document_index_status.")
        except Exception as e:
            logger.error(f"Failed to clear MetadataStore records: {str(e)}")
            raise e

    def get_neighboring_chunks(self, document_id: str, target_faiss_id: int, limit: int = 5) -> List[Dict[str, Any]]:
        """Retrieves chunks of a document that surround the target faiss_id.
        
        Args:
            document_id: Target document ID.
            target_faiss_id: The FAISS ID of the top semantic match.
            limit: Number of chunks to fetch before and after.
            
        Returns:
            A list of dictionary chunk metadata records.
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT faiss_id, chunk_id, document_id, source_file, source_reference, chunk_text, document_owner, entities_detected "
                    "FROM vector_metadata WHERE document_id = ? AND faiss_id BETWEEN ? AND ? "
                    "ORDER BY faiss_id",
                    (document_id, target_faiss_id - limit, target_faiss_id + limit)
                )
                return [dict(row) for row in cursor.fetchall()]
        except Exception as e:
            logger.error(f"Failed to fetch neighboring chunks: {str(e)}")
            return []

    def search_chunks_by_keyword(self, keyword: str, limit: int = 15) -> List[Dict[str, Any]]:
        """Searches document chunk texts for a specific keyword in SQLite."""
        try:
            pattern = f"%{keyword.strip().lower()}%"
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT faiss_id, chunk_id, document_id, source_file, source_reference, chunk_text, document_owner, entities_detected
                    FROM vector_metadata
                    WHERE LOWER(chunk_text) LIKE ?
                    LIMIT ?
                """, (pattern, limit))
                return [dict(row) for row in cursor.fetchall()]
        except Exception as e:
            logger.error(f"Error searching chunks by keyword: {str(e)}")
            return []

    def get_all_documents(self) -> List[Dict[str, Any]]:
        """Retrieves all indexed document status records and their filenames."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT d.document_hash, d.indexed_chunks, d.total_chunks, d.last_indexed, d.index_status, "
                    "(SELECT source_file FROM vector_metadata WHERE document_id = d.document_hash LIMIT 1) as file_name "
                    "FROM document_index_status d"
                )
                return [dict(row) for row in cursor.fetchall()]
        except Exception as e:
            logger.error(f"Error fetching documents index statuses: {str(e)}")
            return []

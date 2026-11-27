import time
from typing import Dict, Any, List
import numpy as np

from src.embedding import EmbeddingManager
from src.vector_store import IndexManager
from src.retrieval.retrieval_config import RetrievalConfig
from src.retrieval.metadata import RetrievalChunk, RetrievalResult
from src.retrieval.query_processor import QueryProcessor
from src.retrieval.query_validator import QueryValidator
from src.retrieval.language_detector import LanguageDetector
from src.retrieval.retrieval_engine import RetrievalEngine
from src.retrieval.ranking import RankingProcessor
from src.retrieval.context_builder import ContextBuilder
from src.utils.logger import logger

class RetrievalManager:
    """Orchestrates query validation, normalization, vector matching, ranking, and context packaging."""
    
    def __init__(self, embedding_manager: EmbeddingManager = None, index_manager: IndexManager = None):
        """Initializes components.
        
        Args:
            embedding_manager: Shared EmbeddingManager instance.
            index_manager: Main IndexManager instance.
        """
        self.embedding_manager = embedding_manager if embedding_manager is not None else EmbeddingManager()
        self.index_manager = index_manager if index_manager is not None else IndexManager()
        self.engine = RetrievalEngine(self.embedding_manager, self.index_manager)

    def search(self, raw_query: str, config: RetrievalConfig = None, recent_turns: List[Dict[str, Any]] = None) -> RetrievalResult:
        """Executes the complete semantic search and context builder pipeline.
        
        Args:
            raw_query: Raw input text query.
            config: Specific config overrides (defaults to settings properties).
            recent_turns: Optional recent conversation turns for pronoun resolution.
            
        Returns:
            A populated RetrievalResult dataclass object.
        """
        start_total = time.time()
        
        if config is None:
            config = RetrievalConfig()
            
        # 1. Cleaning & Unicode Normalization
        processed_query = QueryProcessor.process(raw_query)
        
        # 2. Language Detection
        lang, lang_conf = LanguageDetector.detect(processed_query)
        
        # 3. Query Entity & Intent Parsing
        from src.retrieval.query_parser import QueryParser
        from src.retrieval.intent_classifier import IntentClassifier
        query_info = QueryParser.parse(processed_query)
        
        # Pronoun resolution: inherit target entities from recent history if query contains pronouns
        target_entities = query_info.get("target_entities", [])
        target_sections = query_info.get("target_sections", [])
        if recent_turns and not target_entities:
            import re
            pronouns = {"he", "his", "him", "she", "her", "hers", "they", "their", "them", "individual", "person"}
            words_lower = set(re.findall(r'\b[a-zA-Z0-9_-]+\b', processed_query.lower()))
            if words_lower.intersection(pronouns):
                for turn in reversed(recent_turns):
                    if turn.get("role") == "user":
                        prev_content = turn.get("content", "")
                        prev_proc = QueryProcessor.process(prev_content)
                        prev_info = QueryParser.parse(prev_proc)
                        if prev_info.get("target_entities"):
                            target_entities = prev_info["target_entities"]
                            query_info["target_entities"] = target_entities
                            logger.info(f"Pronoun resolution: inherited target entities {target_entities} from history.")
                            break

        mode = config.retrieval_mode
        if mode == "Automatic":
            intent = IntentClassifier.classify(processed_query, query_info=query_info, metadata_store=self.index_manager.metadata_store)
        else:
            if mode == "Semantic Search":
                intent = "QUESTION"
            elif mode == "Document Summary":
                intent = "SUMMARY"
            elif mode == "Overview":
                intent = "OVERVIEW"
            elif mode == "Translation":
                intent = "TRANSLATION"
            else:
                intent = "QUESTION"
                
        # Adaptive Threshold defaults (tuned for MiniLM cosine similarity distribution)
        threshold_map = {
            "COMPARISON": 0.30,
            "SUMMARIZATION": 0.20,
            "OVERVIEW": 0.20,
            "ENTITY_LOOKUP": 0.25,
            "SECTION_LOOKUP": 0.25,
            "FACT_LOOKUP": 0.20,
            "UNKNOWN_ENTITY": 0.35,
            "GENERAL_QA": 0.30,
            "QUESTION": 0.30,
            "SUMMARY": 0.20
        }
        threshold_before = config.similarity_threshold if config else 0.70
        if config and config.similarity_threshold != 0.70:
            active_threshold = config.similarity_threshold
        else:
            active_threshold = threshold_map.get(intent, 0.50)
        threshold_after = active_threshold

        # 4. Sanity Checks and Validations
        try:
            QueryValidator.validate(processed_query, config.max_query_length, self.index_manager)
        except ValueError as val_err:
            msg = str(val_err)
            reason = "EMPTY_QUERY"
            if "maximum limit" in msg:
                reason = "QUERY_TOO_LONG"
            elif "index is empty" in msg:
                reason = "EMPTY_INDEX"
                
            latency_metrics = {
                "query_embedding_time_ms": 0.0,
                "faiss_search_time_ms": 0.0,
                "metadata_lookup_time_ms": 0.0,
                "context_assembly_time_ms": 0.0,
                "total_latency_ms": (time.time() - start_total) * 1000.0
            }
            
            return RetrievalResult(
                success=False,
                reason=reason,
                message=msg,
                query=raw_query,
                language=lang,
                language_confidence=lang_conf,
                intent=intent,
                retrieval_mode=mode,
                latency_metrics=latency_metrics
            )

        # 4b. Scope validation check
        if config.doc_scope in ["Selected Documents", "Current Chat Documents"] and not config.selected_documents:
            scope_msg = (
                f"No documents are available in the active search scope ('{config.doc_scope}'). "
                f"Please select target documents in the sidebar or switch search scope to 'All Documents'."
            )
            logger.warning(f"Retrieval halted: active scope '{config.doc_scope}' contains no selected documents.")
            return RetrievalResult(
                success=False,
                reason="NO_DOCUMENTS_IN_SCOPE",
                message=scope_msg,
                query=raw_query,
                language=lang,
                language_confidence=lang_conf,
                intent=intent,
                retrieval_mode=mode,
                latency_metrics={"total_latency_ms": (time.time() - start_total) * 1000.0}
            )

        # 5. Unknown Entity Direct Intercept
        if intent == "UNKNOWN_ENTITY":
            target_entities = query_info.get("target_entities", [])
            missing_ent_str = "', '".join(target_entities) if target_entities else "specified entity"
            unknown_msg = f"The uploaded documents do not contain information about '{missing_ent_str}'."
            logger.warning(f"Unknown entity query detected for '{missing_ent_str}'. Returning concise unknown entity message.")
            stats = {
                "pipeline_stage_reached": "UNKNOWN_ENTITY_INTERCEPT",
                "fallback_trigger_stage": "METADATA_ENTITY_CHECK",
                "fallback_reason": f"Entity '{missing_ent_str}' absent from documents.",
                "threshold_before_ranking": threshold_before,
                "threshold_after_intent_adjustment": threshold_after,
                "prompt_sent_to_llm": "No",
                "llm_invoked": "No",
                "context_accepted": "No",
                "top_k_requested": config.top_k,
                "top_k_returned": 0,
                "threshold": active_threshold,
                "intent_category": intent,
                "detected_entities": target_entities,
                "document_owners": [],
                "is_comparison_mode": query_info.get("is_comparison", False),
                "is_summary_mode": False,
                "final_context_documents": [],
                "chunks_removed_filtering": 0,
                "reason_for_fallback": f"Entity '{missing_ent_str}' absent from documents."
            }
            latency_metrics = {
                "query_embedding_time_ms": 0.0,
                "faiss_search_time_ms": 0.0,
                "metadata_lookup_time_ms": 0.0,
                "context_assembly_time_ms": 0.0,
                "total_latency_ms": (time.time() - start_total) * 1000.0
            }
            return RetrievalResult(
                success=False,
                reason="UNKNOWN_ENTITY",
                message=unknown_msg,
                query=processed_query,
                language=lang,
                language_confidence=lang_conf,
                intent=intent,
                retrieval_mode=mode,
                retrieved_chunks=[],
                combined_context="",
                total_chunks=0,
                statistics=stats,
                latency_metrics=latency_metrics
            )

        DOC_LEVEL_INTENTS = {
            "SUMMARIZATION", "SUMMARY", "OVERVIEW", "KEY_POINTS", 
            "QUIZ", "NOTES", "TIMELINE", "ACTION_ITEMS", "PEOPLE", 
            "ORGANIZATIONS", "CONTACTS", "COMPARISON"
        }

        if intent in DOC_LEVEL_INTENTS:
            active_threshold = 0.0
            threshold_after = 0.0

        # 6. Search Retrieval Engine (fetch wider candidate pool for hybrid reranking)
        try:
            latencies = {
                "query_embedding_time_ms": 0.0,
                "faiss_search_time_ms": 0.0,
                "metadata_lookup_time_ms": 0.0,
                "context_assembly_time_ms": 0.0
            }
            fetch_k = max(config.top_k * 3, 15)
            is_broad_entity_lookup = (intent == "ENTITY_LOOKUP" and not target_sections)
            
            if is_broad_entity_lookup and target_entities:
                import sqlite3
                raw_candidates = []
                for ent in target_entities:
                    pattern = f"%{ent.strip().lower()}%"
                    with sqlite3.connect(self.index_manager.metadata_store.db_path) as conn:
                        conn.row_factory = sqlite3.Row
                        cursor = conn.cursor()
                        cursor.execute(
                            "SELECT * FROM vector_metadata WHERE LOWER(document_owner) LIKE ? OR LOWER(source_file) LIKE ?",
                            (pattern, pattern)
                        )
                        rows = cursor.fetchall()
                        for row in rows:
                            item = dict(row)
                            item["similarity_score"] = 0.90  # assign a high base similarity score for ranking
                            raw_candidates.append(item)
                logger.info(f"Broad ENTITY_LOOKUP: loaded {len(raw_candidates)} chunks for entities {target_entities} directly from MetadataStore.")
            else:
                query_vector, raw_candidates, latencies = self.engine.retrieve(processed_query, fetch_k)
                if config.selected_documents:
                    sel_set = set(config.selected_documents)
                    raw_candidates = [c for c in raw_candidates if c.get("source_file") in sel_set]

            # Always retrieve document chunks directly for document-level actions to ensure sequential context
            if intent in DOC_LEVEL_INTENTS:
                db_chunks = self.index_manager.metadata_store.get_chunks_by_filenames(
                    config.selected_documents if config.selected_documents else None, 
                    max_chunks=50
                )
                if db_chunks:
                    raw_candidates = db_chunks
                    logger.info(f"Direct retrieval: loaded {len(raw_candidates)} chunks for document-level intent '{intent}'.")
            elif (not raw_candidates or len(raw_candidates) < 2) and (mode != "Automatic"):
                db_chunks = self.index_manager.metadata_store.get_chunks_by_filenames(
                    config.selected_documents, 
                    max_chunks=fetch_k
                )
                if db_chunks:
                    raw_candidates = db_chunks
                    logger.info(f"Retrieved {len(raw_candidates)} document chunks directly from MetadataStore for manual mode.")
        except Exception as e:
            msg = f"Inference retrieval execution failed: {str(e)}"
            logger.error(msg)
            return RetrievalResult(
                success=False,
                reason="RETRIEVAL_ERROR",
                message=msg,
                query=processed_query,
                language=lang,
                language_confidence=lang_conf,
                intent=intent,
                retrieval_mode=mode,
                latency_metrics={"total_latency_ms": (time.time() - start_total) * 1000.0}
            )

        # 7. Summary/Overview: Surrounding Neighbor Chunk Retrieval
        if (intent in ["SUMMARIZATION", "OVERVIEW", "SUMMARY"]) and raw_candidates:
            start_neighbors = time.time()
            top_cand = raw_candidates[0]
            top_faiss_id = top_cand.get("faiss_id")
            doc_id = top_cand.get("document_id")
            top_score = top_cand.get("similarity_score", 1.0)
            
            # Fetch surrounding chunks (limit=3 before and 3 after, total sequence context)
            neighbors = self.index_manager.metadata_store.get_neighboring_chunks(doc_id, top_faiss_id, limit=3)
            
            if neighbors:
                # Re-map results listcontiguously
                raw_candidates = []
                for n in neighbors:
                    raw_candidates.append({
                        "faiss_id": n["faiss_id"],
                        "chunk_id": n["chunk_id"],
                        "document_id": n["document_id"],
                        "source_file": n["source_file"],
                        "source_reference": n["source_reference"],
                        "chunk_text": n["chunk_text"],
                        "similarity_score": top_score,
                        "document_owner": n.get("document_owner", "Unknown"),
                        "entities_detected": n.get("entities_detected", [])
                    })
                logger.info(f"Retrieved {len(raw_candidates)} surrounding chunks for summarization context.")
            latencies["metadata_lookup_time_ms"] += (time.time() - start_neighbors) * 1000.0

        # Log RETRIEVAL AUDIT telemetry
        logger.info(f"[RETRIEVAL AUDIT] Query: '{processed_query}' | Mode: {mode} | Intent: {intent} | Active Threshold: {active_threshold:.4f}")
        logger.info(f"[RETRIEVAL AUDIT] Raw candidates returned from FAISS: {len(raw_candidates)}")

        # 8. Multi-Signal Hybrid Ranking Processor
        all_ranked_chunks, duplicates_removed, is_low_confidence, chunks_removed_filtering = RankingProcessor.process(
            results=raw_candidates,
            threshold=active_threshold,
            duplicate_removal=config.duplicate_removal,
            query_info=query_info,
            weights=config.weights,
            intent=intent
        )
        
        # Limit to requested top_k context chunks (or keep all neighbor chunks for summary/overview)
        if intent in ["SUMMARIZATION", "OVERVIEW", "SUMMARY"]:
            k_limit = len(all_ranked_chunks)
            retrieved_chunks = sorted(all_ranked_chunks[:k_limit], key=lambda c: c.chunk_id)
        else:
            k_limit = config.top_k
            retrieved_chunks = all_ranked_chunks[:k_limit]

        top_chk = retrieved_chunks[0] if retrieved_chunks else None
        doc_owners = list(set(c.document_owner for c in retrieved_chunks if c.document_owner and c.document_owner != "Unknown"))
        context_docs = list(set(c.source_file for c in retrieved_chunks if c.source_file))

        stats = {
            "pipeline_stage_reached": "CONTEXT_ASSEMBLY_COMPLETE" if retrieved_chunks else "THRESHOLD_FILTER_DROPPED",
            "fallback_trigger_stage": "NONE" if retrieved_chunks else "RANKING_THRESHOLD_FILTER",
            "fallback_reason": "None" if retrieved_chunks else "No chunks exceeded similarity threshold",
            "threshold_before_ranking": threshold_before,
            "threshold_after_intent_adjustment": threshold_after,
            "prompt_sent_to_llm": "Yes" if retrieved_chunks else "No",
            "llm_invoked": "Yes" if retrieved_chunks else "No",
            "context_accepted": "Yes" if retrieved_chunks else "No",
            "top_k_requested": config.top_k,
            "top_k_returned": len(retrieved_chunks),
            "threshold": active_threshold,
            "duplicates_removed": duplicates_removed,
            "hybrid_score": top_chk.hybrid_score if top_chk else 0.0,
            "embedding_score": top_chk.embedding_score if top_chk else 0.0,
            "keyword_score": top_chk.keyword_score if top_chk else 0.0,
            "entity_score": top_chk.entity_score if top_chk else 0.0,
            "document_score": top_chk.document_score if top_chk else 0.0,
            "intent_category": intent,
            "detected_entities": query_info.get("target_entities", []),
            "document_owners": doc_owners,
            "is_comparison_mode": (intent == "COMPARISON" or query_info.get("is_comparison", False)),
            "is_summary_mode": (intent in ["SUMMARIZATION", "OVERVIEW", "SUMMARY"]),
            "final_context_documents": context_docs,
            "chunks_removed_filtering": chunks_removed_filtering,
            "reason_for_fallback": "None" if retrieved_chunks else "NO_RELEVANT_CONTEXT"
        }

        # 8. No-Result Fallback Handling
        if not retrieved_chunks:
            latencies["total_latency_ms"] = (time.time() - start_total) * 1000.0
            return RetrievalResult(
                success=False,
                reason="NO_RELEVANT_CONTEXT",
                message="No relevant information matching your query was found in the indexed documents. Please upload documents related to this topic.",
                query=processed_query,
                language=lang,
                language_confidence=lang_conf,
                intent=intent,
                retrieval_mode=mode,
                retrieved_chunks=[],
                combined_context="",
                total_chunks=0,
                statistics=stats,
                latency_metrics=latencies
            )

        # 9. Context Builder Assembly
        start_context = time.time()
        combined_context = ContextBuilder.build(retrieved_chunks, query_info=query_info)
        latencies["context_assembly_time_ms"] = (time.time() - start_context) * 1000.0
        latencies["total_latency_ms"] = (time.time() - start_total) * 1000.0

        # 10. Compute similarity statistics
        scores = [c.similarity_score for c in retrieved_chunks]
        highest_sim = max(scores) if scores else 0.0
        lowest_sim = min(scores) if scores else 0.0
        avg_sim = sum(scores) / len(scores) if scores else 0.0

        logger.info(f"Retrieval operation completed successfully. Hits: {len(retrieved_chunks)} / {config.top_k}")
        
        return RetrievalResult(
            success=True,
            reason="SUCCESS",
            message="Retrieval completed successfully.",
            query=processed_query,
            language=lang,
            language_confidence=lang_conf,
            retrieved_chunks=retrieved_chunks,
            combined_context=combined_context,
            total_chunks=len(retrieved_chunks),
            intent=intent,
            retrieval_mode=mode,
            is_low_confidence=is_low_confidence,
            highest_similarity=highest_sim,
            lowest_similarity=lowest_sim,
            average_similarity=avg_sim,
            statistics=stats,
            latency_metrics=latencies
        )

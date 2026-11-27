import re
from typing import List, Dict, Any, Tuple
from src.retrieval.metadata import RetrievalChunk
from src.config.settings import RETRIEVAL_WEIGHTS
from src.utils.logger import logger

class RankingProcessor:
    """Configurable multi-signal hybrid ranking processor.
    
    Combines:
    - Embedding Similarity Score (0.55 default)
    - Keyword / Lexical Overlap Score (0.20 default)
    - Entity Match Score (0.15 default)
    - Document Relevance / Owner Score (0.10 default)
    - Section-Aware Matching Boost
    - Cross-Document Context Contamination Filter
    """

    @staticmethod
    def process(
        results: List[Dict[str, Any]], 
        threshold: float = 0.55, 
        duplicate_removal: bool = True,
        query_info: Dict[str, Any] = None,
        weights: Dict[str, float] = None,
        intent: str = "QUESTION"
    ) -> Tuple[List[RetrievalChunk], int, bool, int]:
        """Filters, deduplicates, and ranks candidate chunks using configurable hybrid scoring."""
        if not results:
            return [], 0, False, 0

        weights_cfg = weights if weights else RETRIEVAL_WEIGHTS
        q_info = query_info or {"target_entities": [], "is_comparison": False, "target_sections": [], "keywords": []}
        target_entities = q_info.get("target_entities", [])
        is_comparison = q_info.get("is_comparison", False)
        target_sections = q_info.get("target_sections", [])
        keywords = q_info.get("keywords", [])

        # Adjust weights dynamically if target entities are present to strengthen document ownership & entity match
        if target_entities:
            w_emb = 0.40
            w_kw = 0.20
            w_ent = 0.20
            w_doc = 0.20
        else:
            w_emb = weights_cfg.get("embedding", 0.55)
            w_kw = weights_cfg.get("keyword", 0.20)
            w_ent = weights_cfg.get("entity", 0.15)
            w_doc = weights_cfg.get("document", 0.10)
        is_comparison = q_info.get("is_comparison", False)
        target_sections = q_info.get("target_sections", [])
        keywords = q_info.get("keywords", [])

        scored_candidates = []
        seen_ids = set()
        duplicates_removed = 0

        for r in results:
            chunk_id = r.get("chunk_id")
            if duplicate_removal and chunk_id:
                if chunk_id in seen_ids:
                    duplicates_removed += 1
                    continue
                seen_ids.add(chunk_id)

            chunk_text = r.get("chunk_text", "")
            doc_owner = r.get("document_owner", "Unknown")
            source_file = r.get("source_file", "")
            chunk_entities = r.get("entities_detected", [])
            if isinstance(chunk_entities, str):
                chunk_entities = [e.strip() for e in chunk_entities.split(",") if e.strip()]

            # 1. Embedding Similarity Score
            raw_emb_score = max(0.0, min(1.0, float(r.get("similarity_score", 0.0))))

            # 2. Keyword / Lexical Overlap Score
            if keywords:
                chunk_words = set(w.lower() for w in re.findall(r'\b[a-zA-Z0-9_-]+\b', chunk_text))
                def _stem(w: str) -> str:
                    w = w.lower()
                    for suffix in ("ing", "ed", "es", "s", "er", "ment"):
                        if w.endswith(suffix) and len(w) > len(suffix) + 2:
                            return w[:-len(suffix)]
                    return w
                chunk_stems = {_stem(w) for w in chunk_words}
                
                kw_matches = sum(
                    1 for kw in keywords 
                    if kw in chunk_words or any(kw in word for word in chunk_words)
                    or _stem(kw) in chunk_stems
                )
                kw_score = min(1.0, kw_matches / len(keywords))
            else:
                kw_score = 1.0

            # 3. Entity Match Score
            if target_entities:
                text_lower = chunk_text.lower()
                doc_owner_lower = doc_owner.lower()
                src_file_lower = source_file.lower()
                ent_matches = 0
                for ent in target_entities:
                    ent_lower = ent.lower()
                    if (ent_lower in text_lower or 
                        ent_lower in doc_owner_lower or 
                        ent_lower in src_file_lower or 
                        any(ent_lower in e.lower() for e in chunk_entities)):
                        ent_matches += 1
                ent_score = min(1.0, ent_matches / len(target_entities))
            else:
                ent_score = 1.0

            # 4. Document Relevance / Owner Score
            if target_entities:
                doc_owner_lower = doc_owner.lower()
                src_file_lower = source_file.lower()
                doc_match = False
                for ent in target_entities:
                    ent_lower = ent.lower()
                    if ent_lower in doc_owner_lower or ent_lower in src_file_lower:
                        doc_match = True
                        break
                doc_score = 1.0 if doc_match else 0.0
            else:
                doc_score = 1.0

            # 5. Section Match Score
            if target_sections:
                text_lower = chunk_text.lower()
                from src.retrieval.query_parser import QueryParser
                sec_matches = 0
                for sec in target_sections:
                    sec_kws = QueryParser.SECTION_MAP.get(sec, [])
                    if any(kw in text_lower for kw in sec_kws):
                        sec_matches += 1
                sec_score = min(1.0, sec_matches / len(target_sections))
            else:
                sec_score = 0.0

            # Compute Hybrid Score with optional section boost
            hybrid_score = (w_emb * raw_emb_score) + (w_kw * kw_score) + (w_ent * ent_score) + (w_doc * doc_score)
            if sec_score > 0.0:
                hybrid_score += 0.10 * sec_score
            hybrid_score = round(min(1.0, hybrid_score), 4)

            scored_candidates.append({
                "record": r,
                "raw_emb_score": raw_emb_score,
                "kw_score": round(kw_score, 4),
                "ent_score": round(ent_score, 4),
                "doc_score": round(doc_score, 4),
                "sec_score": round(sec_score, 4),
                "hybrid_score": hybrid_score
            })

        # Multi-document comparison handling
        if is_comparison:
            if len(target_entities) >= 2:
                entity_buckets: Dict[str, List[Dict[str, Any]]] = {}
                for item in scored_candidates:
                    rec = item["record"]
                    matched_ent = "Other"
                    owner_src = (rec.get("document_owner", "") + " " + rec.get("source_file", "") + " " + rec.get("chunk_text", "")).lower()
                    for ent in target_entities:
                        if ent.lower() in owner_src:
                            matched_ent = ent
                            break
                    if matched_ent not in entity_buckets:
                        entity_buckets[matched_ent] = []
                    entity_buckets[matched_ent].append(item)

                for k in entity_buckets:
                    entity_buckets[k].sort(key=lambda x: x["hybrid_score"], reverse=True)

                balanced_candidates = []
                max_len = max(len(b) for b in entity_buckets.values()) if entity_buckets else 0
                for i in range(max_len):
                    for ent in target_entities:
                        if ent in entity_buckets and i < len(entity_buckets[ent]):
                            balanced_candidates.append(entity_buckets[ent][i])
                    if "Other" in entity_buckets and i < len(entity_buckets["Other"]):
                        balanced_candidates.append(entity_buckets["Other"][i])
                scored_candidates = balanced_candidates
            else:
                # Group by source file to balance chunks across all selected/available files
                file_buckets: Dict[str, List[Dict[str, Any]]] = {}
                for item in scored_candidates:
                    rec = item["record"]
                    src_file = rec.get("source_file", "Unknown")
                    if src_file not in file_buckets:
                        file_buckets[src_file] = []
                    file_buckets[src_file].append(item)

                for k in file_buckets:
                    file_buckets[k].sort(key=lambda x: x["hybrid_score"], reverse=True)

                balanced_candidates = []
                max_len = max(len(b) for b in file_buckets.values()) if file_buckets else 0
                for i in range(max_len):
                    for src_file in file_buckets:
                        if i < len(file_buckets[src_file]):
                            balanced_candidates.append(file_buckets[src_file][i])
                scored_candidates = balanced_candidates
        else:
            scored_candidates.sort(key=lambda x: x["hybrid_score"], reverse=True)

        DOC_ACTION_INTENTS = {
            "SUMMARIZATION", "SUMMARY", "OVERVIEW", "KEY_POINTS", 
            "QUIZ", "NOTES", "TIMELINE", "ACTION_ITEMS", "PEOPLE", 
            "ORGANIZATIONS", "CONTACTS", "COMPARISON"
        }
        is_doc_action = intent in DOC_ACTION_INTENTS

        # Cross-Document Context Contamination Filtering
        chunks_removed_filtering = 0
        if target_entities and len(target_entities) == 1 and not is_comparison and not is_doc_action:
            target_owner = target_entities[0].lower()
            
            # Get valid owners present in the candidates
            valid_owners = set()
            for cand in scored_candidates:
                owner = cand["record"].get("document_owner")
                if owner and owner.lower() not in ("unknown", "unknown owner", "none", ""):
                    valid_owners.add(owner.lower())
            
            # Only trigger filter if the target entity matches a document owner (exact or substring/superstring match)
            is_owner_query = False
            for owner in valid_owners:
                if target_owner in owner or owner in target_owner:
                    is_owner_query = True
                    break
            
            if is_owner_query:
                # Find all document IDs or source files associated with the target entity
                target_doc_ids = set()
                for cand in scored_candidates:
                    rec = cand["record"]
                    doc_owner = rec.get("document_owner", "Unknown").lower()
                    src_file = rec.get("source_file", "").lower()
                    chunk_text_lower = rec.get("chunk_text", "").lower()
                    doc_id = rec.get("document_id", "")

                    # Check if document belongs to target owner
                    is_matching_owner = False
                    if doc_owner not in ("unknown", "unknown owner", ""):
                        if target_owner in doc_owner or doc_owner in target_owner:
                            is_matching_owner = True
                    else:
                        if (target_owner in src_file) or (target_owner in chunk_text_lower):
                            is_matching_owner = True

                    if is_matching_owner:
                        if doc_id:
                            target_doc_ids.add(doc_id)
                        if src_file:
                            target_doc_ids.add(src_file)

                filtered_candidates = []
                for cand in scored_candidates:
                    rec = cand["record"]
                    doc_owner = rec.get("document_owner", "Unknown").lower()
                    src_file = rec.get("source_file", "").lower()
                    doc_id = rec.get("document_id", "")
                    chunk_text_lower = rec.get("chunk_text", "").lower()

                    is_target_doc = False
                    if doc_id and doc_id in target_doc_ids:
                        is_target_doc = True
                    elif src_file and src_file in target_doc_ids:
                        is_target_doc = True
                    elif doc_owner not in ("unknown", "unknown owner", ""):
                        if target_owner in doc_owner or doc_owner in target_owner:
                            is_target_doc = True
                    else:
                        if (target_owner in src_file) or (target_owner in chunk_text_lower):
                            is_target_doc = True

                    if is_target_doc:
                        filtered_candidates.append(cand)
                    else:
                        chunks_removed_filtering += 1
                        logger.info(
                            f"Cross-document contamination filter removed chunk '{rec.get('chunk_id')}' "
                            f"from owner '{rec.get('document_owner')}' for query targeting '{target_entities[0]}'."
                        )
                scored_candidates = filtered_candidates

        # Section Relevance Post-Sorting: Prioritize section-matching chunks
        if target_sections and not is_comparison:
            sec_matching = [cand for cand in scored_candidates if cand["sec_score"] > 0.0]
            non_sec = [cand for cand in scored_candidates if cand["sec_score"] == 0.0]
            if sec_matching:
                scored_candidates = sec_matching + non_sec

        # Adaptive Threshold Check: Fallback when no semantically or lexically relevant chunk exists under standard thresholds
        best_emb = max((cand["raw_emb_score"] for cand in scored_candidates), default=0.0)
        best_kw = max((cand["kw_score"] for cand in scored_candidates), default=0.0)

        is_low_confidence = best_emb < threshold
        is_summary_query = (intent in ["SUMMARIZATION", "OVERVIEW", "SUMMARY"]) or q_info.get("is_summary", False)
        noise_cutoff = 0.05 if is_summary_query else 0.15

        if not is_doc_action:
            if (best_emb < noise_cutoff and best_kw == 0.0) and threshold <= 0.70:
                logger.warning(f"No semantically or lexically relevant chunks found (best emb: {best_emb:.4f}, best kw: {best_kw:.4f}).")
                return [], duplicates_removed, True, chunks_removed_filtering
            elif best_emb < 0.001 and best_kw == 0.0:
                logger.warning(f"No semantically or lexically relevant chunks found (best emb: {best_emb:.4f}, best kw: {best_kw:.4f}).")
                return [], duplicates_removed, True, chunks_removed_filtering

        retrieved_chunks = []
        for item in scored_candidates:
            r = item["record"]
            sc = item["hybrid_score"]
            emb_sc = item["raw_emb_score"]
            kw_sc = item["kw_score"]

            # Filter out individual candidates with zero semantic or lexical relevance
            if emb_sc < 0.001 and kw_sc == 0.0:
                logger.debug(f"Chunk '{r.get('chunk_id')}' filtered out: zero semantic (emb: {emb_sc:.4f}) or lexical match.")
                continue

            max_score = max(sc, emb_sc)
            if is_low_confidence or emb_sc < threshold:
                confidence = "Low"
            else:
                if max_score >= 0.70:
                    confidence = "High"
                elif max_score >= 0.50:
                    confidence = "Medium"
                else:
                    confidence = "Low"

            retrieved_chunks.append(
                RetrievalChunk(
                    chunk_id=r.get("chunk_id", ""),
                    document_id=r.get("document_id", ""),
                    source_file=r.get("source_file", "Unknown"),
                    source_reference=r.get("source_reference", "N/A"),
                    similarity_score=emb_sc,
                    confidence=confidence,
                    chunk_text=r.get("chunk_text", ""),
                    document_owner=r.get("document_owner", "Unknown"),
                    entities_detected=r.get("entities_detected", []),
                    hybrid_score=sc,
                    embedding_score=emb_sc,
                    keyword_score=kw_sc,
                    entity_score=item["ent_score"],
                    document_score=item["doc_score"]
                )
            )

        logger.info(f"Hybrid ranking complete. Kept {len(retrieved_chunks)} / {len(results)} chunks "
                    f"(Duplicates removed: {duplicates_removed}, filtered: {chunks_removed_filtering}, low_confidence: {is_low_confidence})")
        return retrieved_chunks, duplicates_removed, is_low_confidence, chunks_removed_filtering

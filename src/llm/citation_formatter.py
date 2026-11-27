from altair import Dict
import re
from typing import List, Tuple
from src.retrieval.metadata import RetrievalChunk
from src.utils.logger import logger

class CitationFormatter:
    """Formats unique source citations under a dedicated references section, maintaining relevance order."""
    
    @staticmethod
    def filter_supporting_chunks(chunks: List[RetrievalChunk], answer_text: str) -> List[RetrievalChunk]:
        """Filters retrieved chunks to retain ONLY those that directly supported factual claims in the answer."""
        if not chunks or not answer_text or not answer_text.strip():
            return chunks

        # Deconstruct answer into sentences
        sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', answer_text) if s.strip()]
        if not sentences:
            return chunks

        supporting_chunks = []
        for c in chunks:
            chunk_text_lower = c.chunk_text.lower()
            chunk_words = set(re.findall(r'\b[a-zA-Z0-9_-]{3,}\b', chunk_text_lower))
            doc_owner_lower = c.document_owner.lower() if c.document_owner else ""
            src_file_lower = c.source_file.lower()

            chunk_supports = False
            for sent in sentences:
                sent_lower = sent.lower()
                sent_words = set(re.findall(r'\b[a-zA-Z0-9_-]{3,}\b', sent_lower))
                if not sent_words:
                    continue

                # Check entity or document owner match in sentence
                owner_in_sent = (doc_owner_lower and doc_owner_lower in sent_lower) or (src_file_lower and src_file_lower in sent_lower)
                
                # Content word overlap between sentence and chunk
                shared_words = sent_words.intersection(chunk_words)
                overlap_ratio = len(shared_words) / len(sent_words) if sent_words else 0.0

                # A chunk supports a sentence if there is substantial word overlap or specific topic/owner alignment with content match
                if overlap_ratio >= 0.15 or (owner_in_sent and len(shared_words) >= 2):
                    chunk_supports = True
                    break

            if chunk_supports:
                supporting_chunks.append(c)

        # Fallback to top chunk if strict sentence matching yields no chunks
        if not supporting_chunks and chunks:
            supporting_chunks = [chunks[0]]

        return supporting_chunks

    @classmethod
    def format(cls, chunks: List[RetrievalChunk], answer_text: str = None) -> Tuple[str, List[str]]:
        """Deduplicates attributions, merges references per file, and formats markdown lists.
        
        Args:
            chunks: List of retrieved RetrievalChunk objects.
            answer_text: Optional generated answer string to filter supporting sources.
            
        Returns:
            Tuple containing:
                - formatted_md: Markdown list string (empty if no sources).
                - sources_list: List of deduplicated citation strings.
        """
        valid_chunks = cls.filter_supporting_chunks(chunks, answer_text) if answer_text else chunks
        if not valid_chunks:
            return "", []

        # Group references by source_file
        file_refs: Dict[str, List[str]] = {}
        for c in valid_chunks:
            file_name = c.source_file or "Unknown Document"
            ref = c.source_reference or "N/A"
            if file_name not in file_refs:
                file_refs[file_name] = []
            if ref not in file_refs[file_name]:
                file_refs[file_name].append(ref)

        sources_list = []
        for file_name, refs in file_refs.items():
            refs_str = ", ".join(refs)
            sources_list.append(f"{file_name} ({refs_str})")

        formatted_md = "\n\nSources:\n" + "\n".join(f"• {src}" for src in sources_list)
        logger.debug(f"Compiled {len(sources_list)} citations successfully.")
        return formatted_md, sources_list

import re
from typing import List, Set, Dict, Any
from src.retrieval.metadata import RetrievalChunk
from src.utils.logger import logger

class ContextBuilder:
    """Assembles ranked text chunks into an optimized, non-redundant context payload."""
    
    # Common regex patterns for contact details
    PHONE_REGEX = re.compile(r'\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b|\b\+91\s*\d{5}\s*\d{5}\b')
    EMAIL_REGEX = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b')

    @classmethod
    def build(cls, chunks: List[RetrievalChunk], query_info: Dict[str, Any] = None) -> str:
        """Concatenates chunk texts formatted with source attribution headers after deduplication and context optimization.
        
        Args:
            chunks: List of ranked RetrievalChunk objects.
            query_info: Optional parsed query dictionary.
            
        Returns:
            Structured non-redundant context block string.
        """
        if not chunks:
            return ""

        # 1. Prefer section-specific chunks over general summary chunks if specific section is targeted
        target_sections = query_info.get("target_sections", []) if query_info else []
        ordered_chunks = list(chunks)
        
        if target_sections:
            def _is_section_specific(chunk: RetrievalChunk) -> bool:
                txt_lower = chunk.chunk_text.lower()
                from src.retrieval.query_parser import QueryParser
                for sec in target_sections:
                    kws = QueryParser.SECTION_MAP.get(sec, [])
                    if any(kw in txt_lower for kw in kws):
                        return True
                return False

            sec_chunks = [c for c in ordered_chunks if _is_section_specific(c)]
            other_chunks = [c for c in ordered_chunks if not _is_section_specific(c)]
            ordered_chunks = sec_chunks + other_chunks

        # Track seen normalized sentences & contact details across all chunks
        seen_sentences: Set[str] = set()
        seen_contacts: Set[str] = set()
        blocks = []

        for idx, c in enumerate(ordered_chunks, 1):
            lines = c.chunk_text.splitlines()
            cleaned_lines = []

            for line in lines:
                stripped = line.strip()
                if not stripped:
                    continue

                # Check contact details deduplication
                found_emails = cls.EMAIL_REGEX.findall(stripped)
                found_phones = cls.PHONE_REGEX.findall(stripped)

                # Skip repeated email lines if already captured in earlier chunk
                if found_emails:
                    email_str = found_emails[0].lower()
                    if email_str in seen_contacts and len(stripped) < 80:
                        continue
                    seen_contacts.add(email_str)

                # Skip repeated phone lines if already captured in earlier chunk
                if found_phones:
                    phone_str = re.sub(r'\D', '', found_phones[0])
                    if phone_str in seen_contacts and len(stripped) < 80:
                        continue
                    seen_contacts.add(phone_str)

                # Split line into sentences for sentence-level overlap removal
                sentences = re.split(r'(?<=[.!?])\s+', stripped)
                kept_sentences = []
                
                for sent in sentences:
                    s_clean = sent.strip()
                    if not s_clean:
                        continue
                        
                    # Normalize sentence for exact/fuzzy overlap detection
                    s_norm = re.sub(r'\W+', ' ', s_clean.lower()).strip()
                    if len(s_norm) > 15:
                        if s_norm in seen_sentences:
                            continue
                        seen_sentences.add(s_norm)
                    
                    kept_sentences.append(s_clean)

                if kept_sentences:
                    cleaned_lines.append(" ".join(kept_sentences))

            cleaned_text = "\n".join(cleaned_lines)
            if not cleaned_text.strip():
                continue

            block = (
                f"[Chunk {idx}]\n"
                f"Source: {c.source_file}\n"
                f"Reference: {c.source_reference}\n"
                f"Similarity: {c.similarity_score:.2f}\n\n"
                f"{cleaned_text}"
            )
            blocks.append(block)

        if not blocks:
            # Fallback if strict sentence filtering removed everything
            blocks = [
                f"[Chunk {idx}]\nSource: {c.source_file}\nReference: {c.source_reference}\nSimilarity: {c.similarity_score:.2f}\n\n{c.chunk_text}"
                for idx, c in enumerate(chunks, 1)
            ]

        # Join chunks with standard boundary lines
        return "\n\n----------------------------------\n\n".join(blocks)


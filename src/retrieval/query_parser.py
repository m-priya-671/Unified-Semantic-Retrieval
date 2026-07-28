import re
from typing import List, Set, Dict, Any

class QueryParser:
    """Parses natural language queries to detect target entities, comparison intents, and keywords."""
    
    STOP_WORDS: Set[str] = {
        "a", "an", "the", "and", "or", "but", "if", "because", "as", "until", "while", "of",
        "at", "by", "for", "with", "about", "against", "between", "into", "through", "during",
        "before", "after", "above", "below", "to", "from", "up", "down", "in", "out", "on",
        "off", "over", "under", "again", "further", "then", "once", "here", "there", "when",
        "where", "why", "how", "all", "any", "both", "each", "few", "more", "most", "other",
        "some", "such", "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very",
        "can", "will", "just", "should", "now", "tell", "me", "what", "is", "are", "give",
        "show", "find", "get", "details", "information", "know", "who", "which", "whose", "whom",
        "list", "describe", "explain", "summarize", "summary", "overview", "compare", "comparison"
    }

    COMPARISON_TRIGGERS: Set[str] = {
        "compare", "comparison", "versus", "vs", "difference", "differences", "between", "both", "contrast"
    }

    SECTION_MAP: Dict[str, List[str]] = {
        "projects": ["project", "projects", "built", "developed", "engineered", "pipeline"],
        "experience": ["experience", "work", "job", "intern", "role", "position"],
        "skills": ["skill", "skills", "technologies", "tech", "languages", "tools", "stack"],
        "education": ["education", "degree", "university", "college", "gpa", "cgpa", "school"],
        "contact": ["contact", "phone", "number", "email", "address", "call", "mail"],
        "certifications": ["certification", "certifications", "certified", "certificate"]
    }

    @classmethod
    def parse(cls, query: str) -> Dict[str, Any]:
        """Extracts structured query components.
        
        Returns:
            Dict containing:
                - target_entities: List of uppercase/capitalized person or name entities detected.
                - is_comparison: Boolean flag indicating multi-document comparison requirement.
                - target_sections: List of matching document section categories.
                - keywords: List of lowercased significant topic keywords.
        """
        if not query:
            return {"target_entities": [], "is_comparison": False, "target_sections": [], "keywords": []}
            
        safe_query = query.strip()
        words = re.findall(r'\b[a-zA-Z0-9_-]+\b', safe_query)
        lower_query = safe_query.lower()
        
        # 1. Extract proper named entities (capitalized words or possessive forms, e.g., "Rupesh's", "Priya")
        raw_names = re.findall(r"\b([A-Z][a-z]{2,})(?:'s)?\b", safe_query)
        target_entities = []
        for name in raw_names:
            if name.lower() not in cls.STOP_WORDS and name.upper() not in {"RAG", "FAISS", "PDF", "DOCX"}:
                target_entities.append(name.capitalize())

        # Check case-insensitive person name patterns like "rupesh" or "priyadharshini" even if lowercase
        if "rupesh" in lower_query and "Rupesh" not in target_entities:
            target_entities.append("Rupesh")
        if ("priya" in lower_query or "priyadharshini" in lower_query) and "Priyadharshini" not in target_entities:
            target_entities.append("Priyadharshini")

        # Deduplicate while preserving order
        seen = set()
        deduped_entities = []
        for ent in target_entities:
            if ent not in seen:
                seen.add(ent)
                deduped_entities.append(ent)

        # 2. Detect comparison intent
        has_comp_word = any(w.lower() in cls.COMPARISON_TRIGGERS for w in words)
        is_comparison = has_comp_word or len(deduped_entities) >= 2

        # 3. Detect target sections
        target_sections = []
        for sec_name, keywords in cls.SECTION_MAP.items():
            if any(kw in lower_query for kw in keywords):
                target_sections.append(sec_name)

        # 4. Extract keywords
        keywords = [
            w.lower() for w in words 
            if w.lower() not in cls.STOP_WORDS and not any(w.lower() in e.lower() for e in deduped_entities)
        ]

        return {
            "target_entities": deduped_entities,
            "is_comparison": is_comparison,
            "target_sections": target_sections,
            "keywords": keywords
        }

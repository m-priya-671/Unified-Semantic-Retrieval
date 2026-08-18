import re
from typing import Dict, Any, Optional
from src.utils.logger import logger

class IntentClassifier:
    """Classifies user queries into semantic intents (COMPARISON, SUMMARIZATION, OVERVIEW, UNKNOWN_ENTITY, ENTITY_LOOKUP, SECTION_LOOKUP, FACT_LOOKUP, GENERAL_QA)."""
    
    @staticmethod
    def classify(query: str, query_info: Optional[Dict[str, Any]] = None, metadata_store: Any = None) -> str:
        """Determines query intent based on pattern matching, entity parsing, and database metadata checks.
        
        Args:
            query: User search query string.
            query_info: Optional parsed query dictionary from QueryParser.
            metadata_store: Optional MetadataStore instance for database entity checks.
            
        Returns:
            The classified intent category string.
        """
        if not query:
            return "GENERAL_QA"
            
        clean_query = query.strip().lower()
        
        if query_info is None:
            from src.retrieval.query_parser import QueryParser
            q_info = QueryParser.parse(query)
        else:
            q_info = query_info

        target_entities = q_info.get("target_entities", [])
        is_comp = q_info.get("is_comparison", False)
        target_sections = q_info.get("target_sections", [])

        # 1. Comparison Intent
        comp_kws = ["compare", "comparison", "versus", "vs", "difference", "differences", "between", "both", "contrast"]
        if is_comp or any(kw in clean_query for kw in comp_kws):
            logger.info("Detected COMPARISON intent.")
            return "COMPARISON"
            
        # 2. Summarization & Key Points Intent
        summary_kws = [
            "summarize", "summary", "tl;dr", "tldr", "digest", "condense", 
            "synopsis", "shorten", "சுருக்கம்", "சுருக்கமாக", "சுருக்கி"
        ]
        if any(kw in clean_query for kw in summary_kws):
            logger.info("Detected SUMMARIZATION intent.")
            return "SUMMARIZATION"

        key_points_kws = ["key point", "key points", "highlights", "takeaways", "main points", "executive highlights"]
        if any(kw in clean_query for kw in key_points_kws):
            logger.info("Detected KEY_POINTS intent.")
            return "KEY_POINTS"

        quiz_kws = ["quiz", "comprehension quiz", "test questions", "quiz questions"]
        if any(kw in clean_query for kw in quiz_kws):
            logger.info("Detected QUIZ intent.")
            return "QUIZ"

        notes_kws = ["study notes", "notes", "revision notes", "lecture notes"]
        if any(kw in clean_query for kw in notes_kws):
            logger.info("Detected NOTES intent.")
            return "NOTES"

        action_item_kws = ["action item", "action items", "deliverables", "assigned tasks", "todos"]
        if any(kw in clean_query for kw in action_item_kws):
            logger.info("Detected ACTION_ITEMS intent.")
            return "ACTION_ITEMS"

        timeline_kws = ["timeline", "dates & events", "important dates", "chronological", "milestones", "deadlines"]
        if any(kw in clean_query for kw in timeline_kws):
            logger.info("Detected TIMELINE intent.")
            return "TIMELINE"

        people_kws = ["key people", "people", "stakeholders", "authors", "individuals"]
        if any(kw in clean_query for kw in people_kws):
            logger.info("Detected PEOPLE intent.")
            return "PEOPLE"

        org_kws = ["organization", "organizations", "companies", "institutions", "agencies"]
        if any(kw in clean_query for kw in org_kws):
            logger.info("Detected ORGANIZATIONS intent.")
            return "ORGANIZATIONS"

        contact_kws = ["contact details", "contact info", "phone numbers", "email addresses"]
        if any(kw in clean_query for kw in contact_kws):
            logger.info("Detected CONTACTS intent.")
            return "CONTACTS"

        # 3. Overview Intent
        overview_kws = [
            "overview", "about this document", "what is this document", "main topic", 
            "what does this cover", "pattriya", "பற்றிய", "பற்றி", "தொகுப்பு", "விளக்கம்"
        ]
        if any(kw in clean_query for kw in overview_kws):
            logger.info("Detected OVERVIEW intent.")
            return "OVERVIEW"

        # 4. Fact Lookup Intent
        fact_kws = [
            "phone", "email", "number", "contact", "mail", "address", 
            "gpa", "cgpa", "gpa:", "cgpa:", "mobile", "call", "degree"
        ]
        if any(kw in clean_query for kw in fact_kws):
            logger.info("Detected FACT_LOOKUP intent.")
            return "FACT_LOOKUP"

        # 5. Unknown Entity vs Entity / Section Lookup Intent
        if target_entities:
            if metadata_store is not None:
                entity_exists = any(metadata_store.check_entity_exists(ent) for ent in target_entities)
                if not entity_exists:
                    logger.info(f"Detected UNKNOWN_ENTITY intent for entity target(s): {target_entities}")
                    return "UNKNOWN_ENTITY"
            logger.info("Detected ENTITY_LOOKUP intent.")
            return "ENTITY_LOOKUP"

        # 6. Section Lookup Intent (only if no general question pronouns like who, which, where present)
        question_pronouns = ["who", "which", "where", "why", "how"]
        has_question_pronoun = any(clean_query.startswith(p + " ") or (" " + p + " ") in clean_query for p in question_pronouns)

        if target_sections and not has_question_pronoun:
            logger.info(f"Detected SECTION_LOOKUP intent for section(s): {target_sections}")
            return "SECTION_LOOKUP"

        # 7. Default General QA
        logger.info("Detected GENERAL_QA intent.")
        return "GENERAL_QA"

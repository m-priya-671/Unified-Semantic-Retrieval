import re
from typing import List, Set

class EntityExtractor:
    """Extracts document owners, named person entities, and key terms from text and filenames.
    
    Owner extraction follows strict priority:
    1. Document header / title lines (highest priority)
    2. Named Entity Recognition (PERSON entities in document body text)
    3. Filename (fallback only)
    """
    
    COMMON_NON_NAMES: Set[str] = {
        "RESUME", "CURRICULUM", "VITAE", "CV", "BACKEND", "DEVOPS", "INTERN", "ENGINEER",
        "DEVELOPER", "SOFTWARE", "PROJECT", "SUMMARY", "EXPERIENCE", "EDUCATION", "SKILLS",
        "PROFILE", "CONTACT", "PHONE", "EMAIL", "ADDRESS", "PAGE", "BLOCK", "PDF", "DOCX",
        "PYTHON", "JAVA", "HTML", "CSS", "SQL", "DOCKER", "AWS", "KUBERNETES", "LINUX",
        "EXPERIENCED", "SENIOR", "JUNIOR", "LEAD", "PROFESSIONAL", "ENTHUSIASTIC", "DYNAMIC",
        "CREATIVE", "MOTIVATED", "PASSIONATE", "ANALYTICAL", "RESULTS", "ORIENTED",
        "THANK", "YOU", "WELCOME", "THIS", "PLEASE", "HELLO", "DEAR", "SINCERELY", 
        "REGARDS", "BEST", "THANKS", "MEETING", "AGENDA", "TRANSCRIPT", "NOTES", "OVERVIEW", 
        "OBJECTIVE", "CAREER", "CHAPTER", "SECTION", "TITLE", "SUBJECT", "DATE", "TIME", 
        "LOCATION", "ATTENDEES", "SPRINGFIELD", "SPRINGFIELDS", "THE", "AND", "ABOUT", 
        "WITH", "FROM", "FOR", "OUR", "YOUR", "THEIR", "WHAT", "WHEN", "WHERE", "HOW", 
        "WHY", "WHO", "WHICH", "THAT", "THESE", "THOSE", "SOME", "ANY", "ALL", "MANY", 
        "MUCH", "MORE", "MOST", "FEW", "LESS", "LEAST", "OTHER"
    }

    @classmethod
    def extract_document_owner(cls, full_text: str, filename: str) -> str:
        """Determines the primary document owner using the 3-level priority hierarchy."""
        safe_text = full_text if full_text else ""
        lines = [line.strip() for line in safe_text.splitlines() if line.strip()]
        header_lines = lines[:5] if lines else []
        
        # Priority 1: Document header/title (first 5 non-empty lines)
        for line in header_lines:
            clean_line = re.sub(r'[^a-zA-Z\s]', '', line).strip()
            words = clean_line.split()
            if 1 <= len(words) <= 4:
                upper_words = [w.upper() for w in words]
                if not any(w in cls.COMMON_NON_NAMES for w in upper_words) and all(len(w) >= 2 for w in words):
                    return words[0].capitalize()

        # Priority 2: Named Person Entities in text body
        name_match = re.search(r'\b(?:Name|I am|Applicant|Candidate)[:\s]+([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})?)', safe_text)
        if name_match:
            cand = name_match.group(1).split()[0]
            if cand.upper() not in cls.COMMON_NON_NAMES:
                return cand.capitalize()

        person_matches = re.findall(r'\b([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})?)\b', safe_text)
        for cand_full in person_matches:
            cand = cand_full.split()[0]
            if cand.upper() not in cls.COMMON_NON_NAMES and len(cand) >= 3:
                return cand.capitalize()

        # Priority 3: Filename fallback
        if filename:
            base_name = filename.rsplit('.', 1)[0]
            tokens = re.split(r'[-_\s]+', base_name)
            for token in tokens:
                clean_tok = re.sub(r'[^a-zA-Z]', '', token)
                if clean_tok.upper() not in cls.COMMON_NON_NAMES and len(clean_tok) >= 3:
                    return clean_tok.capitalize()
                    
        return "Unknown"

    @classmethod
    def extract_entities(cls, text: str) -> List[str]:
        """Extracts candidate proper nouns and key entities from a text snippet."""
        if not text:
            return []
        raw_entities = set(re.findall(r'\b[A-Z][a-zA-Z0-9_-]{2,}\b', text))
        ignored = cls.COMMON_NON_NAMES.union({
            "The", "And", "With", "For", "From", "This", "That", "Using", "Used",
            "About", "Into", "Over", "Under", "After", "Before", "During"
        })
        return sorted([e for e in raw_entities if e not in ignored and e.upper() not in ignored])

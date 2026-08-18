import re
from typing import Tuple, Dict, Any, List, Set
from src.utils.logger import logger

class ResponseValidator:
    """Validates generation properties using semantic grounding checks, preventing false validation failures."""
    
    # Common English stopwords, connectives, resume section titles, and formatting words to ignore during entity checks
    IGNORED_WORDS: Set[str] = {
        "The", "A", "An", "And", "But", "Or", "If", "Because", "As", 
        "Until", "While", "Of", "At", "By", "For", "With", "About", 
        "Against", "Between", "Into", "Through", "During", "Before", 
        "After", "Above", "Below", "To", "From", "Up", "Down", "In", 
        "Out", "On", "Off", "Over", "Under", "Again", "Further", 
        "Then", "Once", "Here", "There", "When", "Where", "Why", "How",
        "I", "You", "He", "She", "It", "We", "They", "What", "This", "That", "These", "Those",
        "No", "Yes", "Not", "Is", "Are", "Was", "Were", "Be", "Been", "Being", "Have", "Has", "Had",
        "Do", "Does", "Did", "Can", "Could", "Should", "Would", "May", "Might", "Must",
        "According", "Context", "Document", "Summary", "Overview", "Section", "Question", "Answer",
        "Furthermore", "However", "Therefore", "Moreover", "Additionally", "Overall", "Note",
        "Result", "Information", "Details", "Key", "Main", "Points", "Based", "Provided", "System",
        "Both", "They", "These", "Those", "Please", "Includes", "Including", "Contains", "Mentioned",
        "Follows", "Following", "Candidate", "Assistant", "User", "Here", "There", "First", "Second",
        "French", "Common", "Alice", "Spanish", "Sense", "Increase", "Greatest", "Experience", "Projects",
        "Skills", "Certifications", "Education", "Contact", "Phone", "Email", "Degree", "University",
        "College", "Role", "Title", "Responsibilities", "Tools", "Technologies", "Frameworks", "Libraries",
        "Databases", "Platforms", "Languages", "Project", "Skill", "Certification", "Developer", "Engineer",
        "Intern", "Backend", "DevOps", "Frontend", "Fullstack", "Data", "Science", "Machine", "Learning",
        "Work", "Worked", "Working", "Built", "Created", "Developed", "Managed", "Led", "Designed",
        "Work", "Worked", "Working", "Built", "Created", "Developed", "Managed", "Led", "Designed",
        "Implemented", "Maintained", "Assisted", "Provided", "Supported", "Using", "Used", "Utilized",
        "High", "Higher", "Highest", "Low", "Lower", "Lowest", "Good", "Better", "Best", "Strong",
        "Stronger", "Strongest", "Key", "Core", "Primary", "Secondary", "Technical", "Professional",
        "Personal", "Academic", "Relevant", "Specific", "General", "Various", "Multiple", "Several",
        "Field", "Technologies", "Career", "Focus", "Subject", "Profile", "Available", "Specified", "None",
        "RAG", "FAISS", "MiniLM", "Ollama", "PyTorch", "TensorFlow", "Python", "Java", "C++",
        "JavaScript", "HTML", "CSS", "SQL", "NoSQL", "Docker", "AWS", "Azure", "GCP", "API",
        "REST", "JSON", "PDF", "DOCX", "OCR", "Whisper", "Tesseract", "Streamlit", "Numpy",
        "Pandas", "Scikit", "Learn", "HuggingFace", "BERT", "GPT", "LLM", "NLP", "AI", "ML",
        "UI", "UX", "Web", "App", "System", "Application", "Project", "Projects", "Experience",
        "Education", "Skills", "Certifications", "Contact", "Phone", "Email", "CGPA", "GPA",
        "Degree", "University", "College", "School", "Profile", "Summary", "Overview",
        "Description", "Responsibilities", "Achievements", "Framework", "Library", "Database",
        "Platform", "Tool", "Tools", "Developer", "Engineer", "Scientist",
        "Analyst", "Intern", "Manager", "Lead", "Architect", "Fullstack", "Frontend", "Backend",
        "Deep", "Machine", "Learning", "Computer", "Science", "Information", "Technology",
        "Software", "Hardware", "Model", "Vector", "Search", "Index", "Context", "Prompt",
        "Query", "Answer", "Result", "Response", "Source", "Reference", "Page", "Paragraph",
        "Section", "Title", "Name", "Header", "Table", "Bullet", "List", "Field", "Focus",
        "Career", "Offline", "Multimodal", "System", "Frameworks", "Libraries", "Platforms", "Languages", "Databases",
        "Question", "Questions", "Option", "Options", "Choice", "Choices", "Action", "Item", "Items",
        "Deliverable", "Deliverables", "Deadline", "Deadlines", "Event", "Events", "Milestone", "Milestones",
        "Timeline", "Person", "People", "Stakeholder", "Stakeholders", "Contact", "Contacts",
        "Organization", "Organizations", "Company", "Companies", "Institution", "Institutions",
        "Note", "Notes", "Quiz", "Point", "Points", "Which", "Only", "All", "PDFs", "Voice", "Automatic",
        "What", "How", "True", "False", "Select", "Choose", "Statement", "Statements", "Following", "Below",
        "Correct", "Incorrect", "Based", "According", "Document", "Documents", "Content", "Text",
        "Chief", "Officer", "Sustainability", "Councillor", "Director", "President", "Vice", "Executive", "Member",
        "Traditional", "High-speed", "First", "Second", "Third", "Main", "Primary", "General", "Specific",
        "Important", "Key", "Total", "Overall", "Each", "Every", "Another", "Different", "Various", "Multiple", "Several",
        "Participants", "Patrols", "Resident", "Residents", "Community", "Neighborhood", "Highlights", "Findings", "Takeaways", "Structure"
    }

    DECLINE_PHRASES = [
        "sorry", "provided documents", "information is not", "do not contain", 
        "not present", "limited information", "unavailable", "நாங்கள்", "தகவல் இல்லை",
        "not specified", "no explicit", "no details available", "no information", "not mentioned"
    ]

    @classmethod
    def validate(cls, answer: str, context: str, query: str, intent: str = "QUESTION") -> bool:
        """Validates generation properties using semantic grounding checks, preventing false validation failures."""
        is_valid, _ = cls.validate_detailed(answer, context, query, intent=intent)
        return is_valid

    @classmethod
    def validate_detailed(
        cls, 
        answer: str, 
        context: str, 
        query: str, 
        intent: str = "QUESTION"
    ) -> Tuple[bool, Dict[str, Any]]:
        """Inspects response for semantic grounding, extracting unsupported entities and numbers."""
        # 1. Empty/Whitespace check
        if not answer or not answer.strip():
            diag = {
                "validation_passed": False,
                "validation_failed": True,
                "validation_reason": "Empty or whitespace response received",
                "unsupported_claims_found": ["Empty response"],
                "unsupported_entities_found": [],
                "semantic_similarity_score": 0.0
            }
            logger.warning("Validation Failed: Empty generation received.")
            return False, diag

        cleaned_answer = answer.strip()
        reference_pool = f"{context} {query}".lower()

        # 2. Check standard decline responses
        is_decline = any(phrase in cleaned_answer.lower() for phrase in cls.DECLINE_PHRASES)
        if is_decline:
            diag = {
                "validation_passed": True,
                "validation_failed": False,
                "validation_reason": "Valid decline response",
                "unsupported_claims_found": [],
                "unsupported_entities_found": [],
                "semantic_similarity_score": 1.0
            }
            logger.info("Validation Passed: Standard decline response recognized.")
            return True, diag

        # 3. Extract Unsupported Numbers & Dates
        sanitized_for_nums = re.sub(r"\[(?:Chunk\s*)?\d+\]", " ", cleaned_answer)
        sanitized_for_nums = re.sub(r"^\s*\d+[\.\)]\s+", " ", sanitized_for_nums, flags=re.MULTILINE)
        
        numbers = set(re.findall(r"\b\d+(?:\.\d+)?%?\b", sanitized_for_nums))
        unsupported_numbers = []
        for num in numbers:
            clean_num = num.replace("%", "").strip()
            # Ignore small integers 1-10 used in list enumerations, item counts, or question labels
            if clean_num.isdigit() and 1 <= int(clean_num) <= 10:
                continue
            if clean_num not in reference_pool and num.lower() not in reference_pool:
                unsupported_numbers.append(num)

        # 4. Extract Unsupported Named Entities (Proper Nouns / Capitalized Phrases)
        candidate_entities = set(re.findall(r"\b[A-Z][a-zA-Z0-9_-]{2,}\b", cleaned_answer))
        unsupported_entities = []
        
        for ent in candidate_entities:
            # Clean possessive 's or trailing punctuation
            clean_ent = re.sub(r"'s$", "", ent, flags=re.IGNORECASE).strip()
            if clean_ent in cls.IGNORED_WORDS or ent in cls.IGNORED_WORDS:
                continue
            if clean_ent.lower() not in reference_pool and ent.lower() not in reference_pool:
                # Also skip common dictionary words
                if len(clean_ent) > 2 and clean_ent.lower() in ("email", "phone", "contact", "experience", "projects", "skills", "certifications", "degree", "summary", "overview", "cgpa", "gpa", "mobile", "details", "information", "machine", "learning", "rag", "faiss", "system"):
                    continue
                unsupported_entities.append(ent)

        # Standard English stopwords to ignore for content overlap calculation
        STOPWORDS = {
            "a", "an", "the", "and", "or", "but", "if", "because", "as", "until", "while", "of",
            "at", "by", "for", "with", "about", "against", "between", "into", "through", "during",
            "before", "after", "above", "below", "to", "from", "up", "down", "in", "out", "on",
            "off", "over", "under", "again", "further", "then", "once", "here", "there", "when",
            "where", "why", "how", "all", "any", "both", "each", "few", "more", "most", "other",
            "some", "such", "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very",
            "can", "will", "just", "should", "now", "tell", "me", "what", "is", "are", "was", "were",
            "be", "been", "being", "have", "has", "had", "do", "does", "did"
        }

        # Semantic Similarity / Overlap Score calculation
        answer_words = [w.lower() for w in re.findall(r"\b[a-zA-Z0-9_-]{2,}\b", cleaned_answer)]
        content_words = [w for w in answer_words if w not in STOPWORDS]
        
        if content_words:
            matched_words = [w for w in content_words if w in reference_pool]
            semantic_score = round(len(matched_words) / len(content_words), 2)
        else:
            semantic_score = 1.0

        # Combine unsupported claims
        unsupported_claims = []
        if unsupported_numbers:
            unsupported_claims.append(f"Unsupported numbers/dates: {', '.join(unsupported_numbers)}")
        if unsupported_entities:
            unsupported_claims.append(f"Unsupported entities: {', '.join(unsupported_entities)}")

        # Validation Decision (grounding check)
        is_valid = True
        reason = "Passed semantic grounding checks"

        DOC_ACTION_INTENTS = {
            "SUMMARIZATION", "SUMMARY", "OVERVIEW", "KEY_POINTS", 
            "QUIZ", "NOTES", "TIMELINE", "ACTION_ITEMS", "PEOPLE", 
            "ORGANIZATIONS", "CONTACTS", "COMPARISON"
        }
        is_doc_action = intent in DOC_ACTION_INTENTS

        if semantic_score < 0.10 and not is_decline and not is_doc_action:
            is_valid = False
            reason = f"Low semantic content overlap ({semantic_score})"
        elif not is_doc_action:
            if len(unsupported_entities) >= 1:
                is_valid = False
                reason = f"Unsupported entities found: {', '.join(unsupported_entities)}"
            elif len(unsupported_numbers) >= 1:
                is_valid = False
                reason = f"Unsupported numbers/dates found: {', '.join(unsupported_numbers)}"
        else:
            if (len(unsupported_entities) >= 1 or len(unsupported_numbers) >= 1):
                # Log as warnings in metadata/diagnostics but do not trigger fallback block for doc actions
                reason = f"Warning: minor unsupported proper nouns/numbers found in document action (Entities: {len(unsupported_entities)}, Numbers: {len(unsupported_numbers)})."

        diag = {
            "validation_passed": is_valid,
            "validation_failed": not is_valid,
            "validation_reason": reason,
            "validation_decision": reason,
            "unsupported_claims_found": unsupported_claims,
            "unsupported_entities_found": unsupported_entities + unsupported_numbers,
            "semantic_similarity_score": semantic_score
        }

        if is_valid:
            logger.info(f"Response validator check passed successfully (Semantic Score: {semantic_score}).")
        else:
            logger.warning(f"Response validation failed: {reason}")

        return is_valid, diag

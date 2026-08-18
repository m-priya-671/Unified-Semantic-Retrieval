from typing import List, Tuple, Dict, Any
from src.retrieval.metadata import RetrievalChunk
from src.utils.logger import logger

class PromptBuilder:
    """Assembles prompt templates and manages context length boundaries by calculating prompt budgets and selecting whole chunks."""
    
    SYSTEM_PROMPT = (
        "You are an expert AI assistant providing strictly grounded answers based ONLY on the provided context.\n"
        "Follow these response rules:\n"
        "1. Answer the user request relying ONLY on the clear facts present in the Context section below.\n"
        "2. Natural paraphrasing, rewording, sentence restructuring, and summarization are encouraged. Do NOT copy verbatim unless necessary.\n"
        "3. Do NOT invent facts, numbers, dates, names, or unsupported claims.\n"
        "4. Ensure every generated statement is supported by retrieved context. Do NOT infer technologies, responsibilities, or experience beyond the retrieved evidence. If evidence is indirect, explicitly state that the document implies the information rather than asserting it as fact.\n"
        "5. Synthesize and answer directly using all provided facts in the Context. ONLY if the Context is completely empty or completely unrelated to the question, state: \"The uploaded document contains limited information related to your question, so a detailed answer cannot be generated from the available content.\"\n"
        "6. Keep the response concise, objective, and directly relevant to the query.\n"
        "7. If the query or context is in Tamil, answer in Tamil. If in English, answer in English. Maintain multilingual alignment."
    )

    ENTITY_LOOKUP_SYSTEM_PROMPT = (
        "You are an expert AI assistant providing structured profile overviews based ONLY on the provided context.\n"
        "Follow these formatting rules:\n"
        "1. Structure the answer into clear markdown sections based on the available evidence, approximately as:\n"
        "## [Name] — Profile Overview\n\n"
        "### Education\n- [Details]\n\n"
        "### Experience\n- [Details]\n\n"
        "### Projects\n- [Details]\n\n"
        "### Skills\n- [Details]\n\n"
        "### Certifications\n- [Details]\n"
        "2. ONLY display sections for which evidence actually exists in the Context. If a section (e.g. Certifications) has no evidence, OMIT it entirely. Do NOT print placeholders or 'Not specified' / 'Not Available' for sections that are completely missing.\n"
        "3. Keep the details strictly grounded. Do NOT invent facts or technologies."
    )

    FACT_LOOKUP_SYSTEM_PROMPT = (
        "You are an expert AI assistant providing strictly grounded factual responses based ONLY on the provided context.\n"
        "Follow these factual response rules:\n"
        "1. Return only the clean highlight key and specific answer value instead of narrative conversational fluff.\n"
        "2. Structure it as a clear card format, e.g.:\n"
        "### [Fact Title]\n"
        "**[Value]**\n"
        "Source: [Document name] - [Section/Page]\n"
        "3. Do NOT write sentences like 'According to the retrieved information...'. Answer directly.\n"
        "4. Do NOT invent numbers, emails, or phone numbers. If the requested fact is missing from Context, state 'Not specified'."
    )

    LIST_LOOKUP_SYSTEM_PROMPT = (
        "You are an expert AI assistant providing strictly grounded lists based ONLY on the provided context.\n"
        "Follow these list formatting rules:\n"
        "1. Projects should be returned as structured bullet lists grouped by categories/sub-headers detailing project name, description/responsibilities, and tech stack if available.\n"
        "2. Skills and Certifications should be returned as structured bullet lists grouped by categories (e.g. Programming, Frameworks, Infrastructure, etc.).\n"
        "3. Do NOT write introductory paragraphs. Provide the bullet list directly.\n"
        "4. Do NOT infer technologies, responsibilities, or experience beyond the retrieved evidence."
    )

    SUMMARY_SYSTEM_PROMPT = (
        "You are an expert AI assistant providing strictly grounded document summaries based ONLY on the provided context.\n"
        "Follow these summary rules:\n"
        "1. Summaries MUST be well-structured with clear markdown headings:\n"
        "## Summary\n"
        "### Overview\n...\n"
        "### Education\n...\n"
        "### Experience\n...\n"
        "### Projects\n...\n"
        "### Skills\n...\n"
        "### Certifications\n...\n"
        "### Key Takeaways\n...\n"
        "2. Populate each section using facts explicitly present in the Context. Only show sections that actually exist in the document context.\n"
        "3. Do NOT invent facts, statistics, names, or external information.\n"
        "4. Synthesize all retrieved context into a grounded summary across the headers."
    )

    COMPARISON_SYSTEM_PROMPT = (
        "You are an expert AI assistant providing strictly grounded multi-document comparisons based ONLY on the provided context.\n"
        "Follow these comparison rules:\n"
        "1. Comparison responses MUST ALWAYS be rendered as a clean Markdown Table contrasting the subjects across requested categories.\n"
        "2. Search all document contexts for every requested category and include the following comparison fields as table rows:\n"
        "• Name\n"
        "• Education\n"
        "• CGPA\n"
        "• Experience\n"
        "• Skills\n"
        "• Projects\n"
        "• Certifications\n"
        "• Technologies\n"
        "• Career Focus\n"
        "3. Populate information whenever it exists for each subject. Do NOT write 'Not specified' merely because the first chunk did not contain the information; search all chunks for each document.\n"
        "4. Only display 'Not available in the provided documents' if the information genuinely does not exist in the context for that subject.\n"
        "5. Do NOT invent facts, qualifications, numbers, dates, or names."
    )

    KEY_POINTS_SYSTEM_PROMPT = (
        "You are an expert AI assistant providing strictly grounded key points based ONLY on the provided context.\n"
        "Structure the response into these exact markdown headers:\n"
        "## Key Points\n"
        "### Main Points\n- [points]\n"
        "### Important Facts\n- [facts]\n"
        "### Conclusions\n- [conclusions]\n"
        "Do NOT invent facts. Only include sections supported by the document."
    )

    QUIZ_SYSTEM_PROMPT = (
        "You are an expert AI assistant generating comprehension quizzes based strictly on the provided context.\n"
        "Follow these rules:\n"
        "1. Generate a 5-question multiple-choice quiz based strictly on the facts presented in the document.\n"
        "2. Format each question exactly as:\n"
        "### Question [Number]\n[Question text]\nA. [Option A]\nB. [Option B]\nC. [Option C]\nD. [Option D]\n"
        "3. Followed by:\n"
        "## Answer Key\n1. [Correct option letter]\n...\n"
        "## Explanations\n1. [Grounded explanation of why the option is correct]\n..."
    )

    ACTION_ITEMS_SYSTEM_PROMPT = (
        "You are an expert AI assistant extracting action items from the provided context.\n"
        "Output the result as a Markdown Table with exactly the following columns:\n"
        "| Priority | Action | Responsible Person | Deadline |\n"
        "Fill the columns based strictly on facts in the document. If a value (e.g., responsible person or deadline) is not available, write 'Not specified in the document'. Do not invent values."
    )

    TIMELINE_SYSTEM_PROMPT = (
        "You are an expert AI assistant extracting important dates and chronological events from the context.\n"
        "Output the result as a chronological Markdown Table with exactly the following columns:\n"
        "| Date | Event | Context |\n"
        "Sort the rows chronologically by date. Do not include events without dates if possible, or list them clearly. Do not invent dates or events."
    )

    PEOPLE_SYSTEM_PROMPT = (
        "You are an expert AI assistant identifying key people in the provided context.\n"
        "Output the results under the following markdown structure:\n"
        "## Key People\n"
        "### [Person Name]\n- **Role:** [Role]\n- **Organization:** [Organization]\n- **Relevant context:** [Context details]\n"
        "Identify and list all key people, stakeholders, authors, or individuals mentioned. Avoid repeating the same person multiple times."
    )

    CONTACT_SYSTEM_PROMPT = (
        "You are an expert AI assistant extracting contact details from the context.\n"
        "Output the results as a Markdown Table with exactly the following columns:\n"
        "| Field | Value |\n"
        "Extract fields such as Name, Email, Phone, Location, LinkedIn, GitHub, Website. Only show rows for fields actually found. Do not invent details."
    )

    ORGANIZATIONS_SYSTEM_PROMPT = (
        "You are an expert AI assistant extracting organizations from the context.\n"
        "Output the results as a Markdown Table with exactly the following columns:\n"
        "| Organization | Role / Context |\n"
        "Extract all company names, institutions, agencies, and organizations mentioned."
    )

    STUDY_NOTES_SYSTEM_PROMPT = (
        "You are an expert AI assistant generating structured study notes based strictly on the context.\n"
        "Structure the notes under these exact markdown headers:\n"
        "## Study Notes\n"
        "### Core Concepts\n...\n"
        "### Important Definitions\n...\n"
        "### Key Facts\n...\n"
        "### Quick Revision\n...\n"
        "Ensure all notes are strictly grounded and useful for study revision."
    )

    @classmethod
    def build(
        cls,
        query: str,
        chunks: List[RetrievalChunk],
        recent_turns: List[Dict[str, Any]] = None,
        max_context_chars: int = None,
        return_diagnostics: bool = False,
        intent: str = "QUESTION",
        num_ctx: int = None,
        num_predict: int = None
    ) -> Any:
        """Filters chunks using prompt budgeting and skip-and-continue selection.
        
        Args:
            query: Sanitized user query string.
            chunks: List of retrieved chunks.
            recent_turns: Optional recent conversation turns.
            max_context_chars: Hard limit for final prompt character count.
            return_diagnostics: If True, returns a 4-tuple including diagnostics dictionary.
            intent: Query intent ("QUESTION", "SUMMARY", "COMPARISON", etc.).
            num_ctx: Model total context length override.
            num_predict: Model max prediction tokens override.
            
        Returns:
            Tuple of (full_prompt_string, limited_context_string, chunks_used_count)
            or 4-tuple (full_prompt_string, limited_context_string, chunks_used_count, diagnostics_dict)
        """
        prompt, limited_context, chunks_used, diag = cls.build_with_diagnostics(
            query=query,
            chunks=chunks,
            recent_turns=recent_turns,
            max_context_chars=max_context_chars,
            intent=intent,
            num_ctx=num_ctx,
            num_predict=num_predict
        )
        if return_diagnostics:
            return prompt, limited_context, chunks_used, diag
        return prompt, limited_context, chunks_used

    @classmethod
    def build_with_diagnostics(
        cls,
        query: str,
        chunks: List[RetrievalChunk],
        recent_turns: List[Dict[str, Any]] = None,
        max_context_chars: int = None,
        intent: str = "QUESTION",
        num_ctx: int = None,
        num_predict: int = None
    ) -> Tuple[str, str, int, Dict[str, Any]]:
        """Calculates prompt budget in tokens and assembles context using skip-and-continue selection.
        
        Args:
            query: Sanitized user query string.
            chunks: List of retrieved chunks.
            recent_turns: Optional recent conversation turns.
            max_context_chars: Hard limit for final prompt character count.
            intent: Query intent string.
            num_ctx: Model total context length override.
            num_predict: Model max prediction tokens override.
            
        Returns:
            Tuple of (final_prompt, limited_context, chunks_included_count, diagnostics_dict)
        """
        import math
        from src.config.settings import OLLAMA_OPTIONS, MAX_CONTEXT_CHARACTERS
        
        # Determine base parameters (one source of truth)
        n_ctx = num_ctx if num_ctx is not None else OLLAMA_OPTIONS.get("num_ctx", 4096)
        n_predict = num_predict if num_predict is not None else OLLAMA_OPTIONS.get("num_predict", 300)
        max_chars = max_context_chars if max_context_chars is not None else (n_ctx * 4)
        
        safe_query = query if query is not None else ""
        query_lower = safe_query.lower()
        
        # Match system instructions based on intent
        is_broad_entity = (intent == "ENTITY_LOOKUP" and not any(sec in query_lower for sec in ["project", "projects", "skill", "skills", "certification", "certifications", "education", "experience", "contact", "phone", "email"]))
        
        if is_broad_entity:
            system_text = cls.ENTITY_LOOKUP_SYSTEM_PROMPT
        elif intent == "COMPARISON" or any(kw in query_lower for kw in ["compare", "comparison", "versus", "vs", "difference"]):
            system_text = cls.COMPARISON_SYSTEM_PROMPT
        elif intent in ["SUMMARIZATION", "SUMMARY", "OVERVIEW"]:
            system_text = cls.SUMMARY_SYSTEM_PROMPT
        elif intent == "KEY_POINTS":
            system_text = cls.KEY_POINTS_SYSTEM_PROMPT
        elif intent == "QUIZ":
            system_text = cls.QUIZ_SYSTEM_PROMPT
        elif intent == "ACTION_ITEMS":
            system_text = cls.ACTION_ITEMS_SYSTEM_PROMPT
        elif intent == "TIMELINE":
            system_text = cls.TIMELINE_SYSTEM_PROMPT
        elif intent == "PEOPLE":
            system_text = cls.PEOPLE_SYSTEM_PROMPT
        elif intent == "CONTACTS":
            system_text = cls.CONTACT_SYSTEM_PROMPT
        elif intent == "ORGANIZATIONS":
            system_text = cls.ORGANIZATIONS_SYSTEM_PROMPT
        elif intent == "NOTES":
            system_text = cls.STUDY_NOTES_SYSTEM_PROMPT
        elif intent == "FACT_LOOKUP" or any(kw in query_lower for kw in ["phone", "email", "number", "cgpa", "gpa", "contact", "mobile"]):
            system_text = cls.FACT_LOOKUP_SYSTEM_PROMPT
        elif intent in ["SECTION_LOOKUP", "PROJECT_LOOKUP", "CERTIFICATION_LOOKUP"] or any(kw in query_lower for kw in ["project", "projects", "skill", "skills", "certification", "certifications"]):
            system_text = cls.LIST_LOOKUP_SYSTEM_PROMPT
        else:
            system_text = cls.SYSTEM_PROMPT
            
        # Heuristic translation factor: 1 token ≈ 4 characters
        CHAR_TO_TOKEN_RATIO = 4.0
        
        # 1. Total context budget in tokens
        total_context_tokens = n_ctx
        
        # 2. Output reservation in tokens
        reserved_output_tokens = n_predict
        
        # 3. System prompt tokens
        system_prompt_tokens = int(math.ceil(len(system_text) / CHAR_TO_TOKEN_RATIO))
        
        # 4. User query tokens
        query_tokens = int(math.ceil(len(safe_query) / CHAR_TO_TOKEN_RATIO))
        
        # 5. Conversation history tokens:
        # We dynamically format and trim history to fit inside a history budget of 500 tokens.
        history_str = ""
        history_tokens = 0
        if recent_turns:
            max_history_tokens = 500
            formatted_turns = []
            current_hist_tokens = 0
            for turn in reversed(recent_turns):
                role = "User" if turn.get("role") == "user" else "Assistant"
                # Exclude the "Sources:" section from history content to keep it compact
                raw_c = turn.get("content", "").strip()
                content = raw_c.split("\n\nSources:\n")[0] if "\n\nSources:\n" in raw_c else raw_c
                if not content:
                    continue
                turn_text = f"{role}: {content}\n"
                turn_toks = int(math.ceil(len(turn_text) / CHAR_TO_TOKEN_RATIO))
                if current_hist_tokens + turn_toks <= max_history_tokens:
                    formatted_turns.insert(0, turn_text)
                    current_hist_tokens += turn_toks
                else:
                    break
            if formatted_turns:
                history_str = "Recent Conversation History:\n" + "".join(formatted_turns) + "\n"
                history_tokens = int(math.ceil(len(history_str) / CHAR_TO_TOKEN_RATIO))
                
        # 6. Available tokens for retrieval context
        available_retrieval_tokens = total_context_tokens - reserved_output_tokens - system_prompt_tokens - query_tokens - history_tokens
        
        # Dynamic fallback: if retrieved chunks exist, ensure a minimum of 375 tokens (~1500 characters) is reserved for retrieval
        min_retrieval_tokens = 375 if chunks else 0
        if chunks and available_retrieval_tokens < min_retrieval_tokens:
            needed = min_retrieval_tokens - available_retrieval_tokens
            # Reduce history allocation to reclaim tokens
            if history_tokens > 0:
                max_history_tokens = max(0, 500 - needed)
                # Rebuild history with the reduced budget
                formatted_turns = []
                current_hist_tokens = 0
                for turn in reversed(recent_turns):
                    role = "User" if turn.get("role") == "user" else "Assistant"
                    raw_c = turn.get("content", "").strip()
                    content = raw_c.split("\n\nSources:\n")[0] if "\n\nSources:\n" in raw_c else raw_c
                    if not content:
                        continue
                    turn_text = f"{role}: {content}\n"
                    turn_toks = int(math.ceil(len(turn_text) / CHAR_TO_TOKEN_RATIO))
                    if current_hist_tokens + turn_toks <= max_history_tokens:
                        formatted_turns.insert(0, turn_text)
                        current_hist_tokens += turn_toks
                    else:
                        break
                if formatted_turns:
                    history_str = "Recent Conversation History:\n" + "".join(formatted_turns) + "\n"
                    history_tokens = int(math.ceil(len(history_str) / CHAR_TO_TOKEN_RATIO))
                else:
                    history_str = ""
                    history_tokens = 0
                
                # Recompute available retrieval tokens
                available_retrieval_tokens = total_context_tokens - reserved_output_tokens - system_prompt_tokens - query_tokens - history_tokens
        
        # If available_retrieval_tokens is still below min_retrieval_tokens, reduce output reservation slightly as a last resort
        if chunks and available_retrieval_tokens < min_retrieval_tokens:
            needed = min_retrieval_tokens - available_retrieval_tokens
            reserved_output_tokens = max(100, reserved_output_tokens - needed)
            available_retrieval_tokens = total_context_tokens - reserved_output_tokens - system_prompt_tokens - query_tokens - history_tokens

        # Convert retrieval token budget back to character budget
        available_context_budget = max(0, int(available_retrieval_tokens * CHAR_TO_TOKEN_RATIO))
        
        # Assemble template parts
        template_prefix = f"{system_text}\n\n"
        if history_str:
            template_prefix += f"{history_str}\n"
        template_prefix += "[Context]\n"
        
        template_suffix = f"\n\n[Question]\n{safe_query}\n\nAnswer:"
        
        # Recalculate exact base prompt chars
        base_prompt_chars = len(template_prefix) + len(template_suffix)
        
        # Check against overall character budget
        if available_context_budget + base_prompt_chars > max_chars:
            available_context_budget = max(0, max_chars - base_prompt_chars)
        
        chunks = chunks or []
        chunks_retrieved = len(chunks)
        
        included_chunks = []
        current_context_len = 0
        chunks_trimmed = 0
        
        # Skip-and-continue chunk assembly algorithm
        for idx, c in enumerate(chunks, 1):
            block = (
                f"[Chunk {idx}]\n"
                f"Source: {c.source_file}\n"
                f"Reference: {c.source_reference}\n"
                f"Similarity: {c.similarity_score:.2f}\n\n"
                f"{c.chunk_text}"
            )
            
            sep_len = 36 if len(included_chunks) > 0 else 0
            projected_len = current_context_len + len(block) + sep_len
            
            if projected_len <= available_context_budget:
                included_chunks.append((idx, c, block))
                current_context_len = projected_len
            else:
                chunks_trimmed += 1
                logger.info(
                    f"Chunk {idx} (size: {len(block)} chars) exceeds available context budget "
                    f"({available_context_budget} chars). Skipping chunk {idx} and checking remaining chunks."
                )

        # Re-assemble limited_context from included chunks
        context_blocks = [item[2] for item in included_chunks]
        limited_context = "\n\n----------------------------------\n\n".join(context_blocks)
        
        # Build final prompt
        final_prompt = f"{template_prefix}{limited_context}{template_suffix}"
        
        # Defensive assertion & trimming fallback
        if len(final_prompt) > max_chars and included_chunks:
            logger.warning(
                f"Defensive validation triggered: final_prompt length {len(final_prompt)} "
                f"exceeds limit {max_chars}. Trimming trailing chunks."
            )
            while len(final_prompt) > max_chars and included_chunks:
                included_chunks.pop()
                chunks_trimmed += 1
                context_blocks = [item[2] for item in included_chunks]
                limited_context = "\n\n----------------------------------\n\n".join(context_blocks)
                final_prompt = f"{template_prefix}{limited_context}{template_suffix}"

        chunks_included = len(included_chunks)
        retrieved_context_chars = len(limited_context)
        final_prompt_chars = len(final_prompt)
        remaining_budget = max(0, max_chars - final_prompt_chars)
        
        context_utilization_percent = (
            round((retrieved_context_chars / available_context_budget * 100.0), 2)
            if available_context_budget > 0 else 0.0
        )
        trim_reason = "Exceeded context budget" if chunks_trimmed > 0 else "None"
        
        diagnostics = {
            "max_context_characters": max_chars,
            "system_prompt_chars": len(system_text),
            "question_chars": len(safe_query),
            "template_chars": len(template_prefix) + len(template_suffix) - len(system_text) - len(safe_query),
            "base_prompt_chars": base_prompt_chars,
            "available_context_budget": available_context_budget,
            "retrieved_context_chars": retrieved_context_chars,
            "final_prompt_chars": final_prompt_chars,
            "remaining_budget": remaining_budget,
            "context_utilization_percent": context_utilization_percent,
            "chunks_retrieved": chunks_retrieved,
            "chunks_included": chunks_included,
            "chunks_trimmed": chunks_trimmed,
            "trim_reason": trim_reason,
            "estimated_prompt_tokens": int(math.ceil(final_prompt_chars / CHAR_TO_TOKEN_RATIO)),
            "num_ctx": n_ctx,
            "num_predict": n_predict,
            "reserved_output_tokens": reserved_output_tokens,
            "history_tokens": history_tokens
        }
        
        logger.info(
            f"Prompt Budget: {max_chars} | "
            f"Base Prompt Size: {base_prompt_chars} | "
            f"Available Context Budget: {available_context_budget} | "
            f"Retrieved Context Chars: {retrieved_context_chars} | "
            f"Final Prompt Length: {final_prompt_chars} | "
            f"Remaining Budget: {remaining_budget} | "
            f"Context Utilization: {context_utilization_percent:.2f}% | "
            f"Chunks Retrieved: {chunks_retrieved} | "
            f"Chunks Included: {chunks_included} | "
            f"Chunks Trimmed: {chunks_trimmed} | "
            f"Trim Reason: {trim_reason}"
        )
        
        return final_prompt, limited_context, chunks_included, diagnostics

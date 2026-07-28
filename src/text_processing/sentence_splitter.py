import re
from typing import List

class SentenceSplitter:
    """Splits continuous text into coherent sentences while respecting multilingual boundaries 
    and common abbreviation patterns.
    """
    
    @staticmethod
    def split(text: str) -> List[str]:
        """Splits input text into individual sentences.
        
        Args:
            text: Input text string.
            
        Returns:
            A list of sentence strings.
        """
        if not text:
            return []
            
        # Common abbreviation tokens to prevent splitting (without trailing periods)
        abbreviations = {
            "mr", "ms", "mrs", "dr", "prof", "vs", "eg", "ie", "etc", "ta", "en", 
            "approx", "gen", "vol", "p.m", "a.m", "p", "pg", "al", "jan", "feb", 
            "mar", "apr", "jun", "jul", "aug", "sep", "oct", "nov", "dec"
        }
        
        section_pattern = re.compile(
            r'^(OBJECTIVE|EDUCATION|WORK EXPERIENCE|EXPERIENCE|PROJECTS|TECHNICAL SKILLS|SKILLS|CERTIFICATIONS|ACHIEVEMENTS|ADDITIONAL INFORMATION|SUMMARY|OVERVIEW|CONTACT INFORMATION|CONTACT|PUBLICATIONS|HONORS|AWARDS)[:\s]*$',
            re.IGNORECASE
        )

        lines = [line.strip() for line in text.splitlines() if line.strip()]
        
        # Merge wrapped lines before splitting sentences
        merged_lines = []
        for line in lines:
            if not merged_lines:
                merged_lines.append(line)
                continue
            
            prev = merged_lines[-1]
            is_prev_header = bool(section_pattern.match(prev))
            is_curr_header = bool(section_pattern.match(line))
            is_bullet = line.startswith(('•', '-', '*', '1.', '2.', '3.'))
            
            if not is_prev_header and not is_curr_header and not is_bullet and (prev[-1] not in '.!?:' or line[0].islower()):
                merged_lines[-1] = f"{prev} {line}"
            else:
                merged_lines.append(line)
        
        pattern = re.compile(r'(?<=[.!?])\s+')
        
        raw_splits = []
        for line in merged_lines:
            splits = pattern.split(line)
            for s in splits:
                if s.strip():
                    raw_splits.append(s.strip())
        
        sentences = []
        buffer_sent = ""
        
        for segment in raw_splits:
            segment_clean = segment.strip()
            if not segment_clean:
                continue
                
            # If buffer contains text, merge it
            candidate = f"{buffer_sent} {segment_clean}".strip() if buffer_sent else segment_clean
            
            # Check the last word of the candidate sentence
            words = candidate.split()
            if words:
                last_word = words[-1].lower().rstrip(".!?")
                if last_word in abbreviations:
                    # Keep accumulating in the buffer
                    buffer_sent = candidate
                    continue
                    
            # Complete sentence, append and reset buffer
            sentences.append(candidate)
            buffer_sent = ""
            
        # If there's any remaining segment in the buffer
        if buffer_sent:
            sentences.append(buffer_sent)
            
        return sentences

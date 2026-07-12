import re
import logging
import difflib

log = logging.getLogger("router.evaluator.ner")

# Label variations mapped to their standard names
_NER_LABEL_MAP = {
    "person": "person",
    "person name": "person",
    "name": "person",
    "people": "person",
    "organization": "organization",
    "org": "organization",
    "organization name": "organization",
    "location": "location",
    "loc": "location",
    "place": "location",
    "date": "date",
    "time": "date"
}

# Match lines of the form: label : value (with optional list bullets like - or *)
_NER_LINE_VAR = re.compile(
    r"(?im)^\s*[-*]*\s*(person|person\s*name|name|people|organi[sz]ation|org|organization\s*name|location|loc|place|date|time)\s*[:\-]\s*(.+?)\s*$"
)

def find_closest_match(entity: str, prompt: str) -> str:
    """
    Find the substring in prompt that is closest to entity (to handle typos and capitalization).
    Normalization is rejected, but minor casing/formatting differences are resolved.
    """
    entity_clean = entity.strip().strip("*_`[]()\"'").strip(".")
    if not entity_clean:
        return entity
        
    low_prompt = prompt.lower()
    
    # 1. Exact case-insensitive substring match
    idx = low_prompt.find(entity_clean.lower())
    if idx != -1:
        return prompt[idx:idx+len(entity_clean)]
        
    # 2. Sliding window search to handle typos/close matches
    words = prompt.split()
    entity_words = entity_clean.split()
    n = len(entity_words)
    best_match = None
    best_score = 0.0
    
    for size in range(max(1, n - 1), n + 2):
        for i in range(len(words) - size + 1):
            candidate = " ".join(words[i:i+size]).strip(".,;:!?()\"'")
            sim = difflib.SequenceMatcher(None, entity_clean.lower(), candidate.lower()).ratio()
            if sim > best_score:
                best_score = sim
                best_match = candidate
                
    if best_score >= 0.7 and best_match:
        idx = low_prompt.find(best_match.lower())
        if idx != -1:
            return prompt[idx:idx+len(best_match)].strip(".,;:!?()\"'")
        return best_match
        
    return entity

def evaluate_and_correct(prompt: str, answer: str) -> (bool, str):
    """
    Ensure named entities are extracted, resolve label variations/capitalization issues,
    find closest matches in the original prompt for capitalization/minor typo corrections,
    and return the corrected answer string in standard format.
    """
    matches = _NER_LINE_VAR.findall(answer)
    if not matches:
        log.warning("NER evaluation failed: No key-value pairs matching entities pattern.")
        return False, answer
        
    corrected_lines = []
    passed = True
    
    for raw_label, entity_text in matches:
        raw_label = raw_label.lower().strip()
        entity_text = entity_text.strip()
        
        standard_label = _NER_LABEL_MAP.get(raw_label, "person")
        corrected_text = find_closest_match(entity_text, prompt)
        
        if corrected_text.lower() not in prompt.lower():
            log.warning("NER evaluation failed: Extracted entity '%s' (closest match '%s') not found in prompt.", entity_text, corrected_text)
            passed = False
            corrected_lines.append(f"{standard_label}: {entity_text}")
        else:
            corrected_lines.append(f"{standard_label}: {corrected_text}")
            
    if passed:
        corrected_answer = "\n".join(corrected_lines)
        log.info("NER evaluation passed with corrections:\n%s", corrected_answer)
        return True, corrected_answer
        
    return False, answer

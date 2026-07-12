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
        
    # 2. Word-dropping Fallback Algorithm
    words = prompt.split()
    entity_words = entity_clean.split()
    
    def clean_w(w):
        return "".join(c for c in w if c.isalnum()).lower()

    entity_words_cleaned = [clean_w(w) for w in entity_words if clean_w(w)]
    if entity_words_cleaned:
        best_fallback_words = None
        best_fallback_len = 0

        for e_idx, e_word in enumerate(entity_words):
            e_word_clean = clean_w(e_word)
            if not e_word_clean:
                continue
            for p_idx, p_word in enumerate(words):
                p_word_clean = clean_w(p_word)
                anchor_sim = difflib.SequenceMatcher(None, e_word_clean, p_word_clean).ratio()
                if anchor_sim >= 0.7:
                    # Contiguous matches around this anchor word
                    matched_indices_entity = [e_idx]
                    
                    # Check preceding words
                    k = 1
                    while e_idx - k >= 0 and p_idx - k >= 0:
                        ent_prec = clean_w(entity_words[e_idx - k])
                        pr_prec = clean_w(words[p_idx - k])
                        if ent_prec and pr_prec:
                            sim = difflib.SequenceMatcher(None, ent_prec, pr_prec).ratio()
                            if sim >= 0.5:
                                matched_indices_entity.insert(0, e_idx - k)
                                k += 1
                                continue
                        break
                            
                    # Check succeeding words
                    k = 1
                    while e_idx + k < len(entity_words) and p_idx + k < len(words):
                        ent_succ = clean_w(entity_words[e_idx + k])
                        pr_succ = clean_w(words[p_idx + k])
                        if ent_succ and pr_succ:
                            sim = difflib.SequenceMatcher(None, ent_succ, pr_succ).ratio()
                            if sim >= 0.5:
                                matched_indices_entity.append(e_idx + k)
                                k += 1
                                continue
                        break
                            
                    # Reconstruct matching prompt words
                    prompt_matched_words = []
                    for idx_in_entity in matched_indices_entity:
                        offset = idx_in_entity - e_idx
                        prompt_matched_words.append(words[p_idx + offset])
                    
                    if len(prompt_matched_words) > best_fallback_len:
                        best_fallback_len = len(prompt_matched_words)
                        best_fallback_words = prompt_matched_words

        if best_fallback_words:
            fallback_match = " ".join(best_fallback_words).strip(".,;:!?()\"'")
            idx = low_prompt.find(fallback_match.lower())
            if idx != -1:
                res = prompt[idx:idx+len(fallback_match)].strip(".,;:!?()\"'")
                if res:
                    return res

    # 3. Sliding window search to handle general typos / edits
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

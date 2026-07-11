import re
import logging

log = logging.getLogger("router.evaluator")

# Regex compilation
_CODE_BLOCK = re.compile(r"```(?:python)?\s*\n(.*?)```", re.S)
_NER_LINE = re.compile(r"(?im)^[\s*-]*(person|organi[sz]ation|location|date)\s*[:\-]\s*(.+?)\s*$")
_WORD_LIMIT = re.compile(r"(?i)(?:in |at most |no more than |under |fewer than |maximum (?:of )?)(\d+) words")
_ONE_SENTENCE = re.compile(r"\bone sentence\b", re.I)
_ANSWER_LINE = re.compile(r"(?i)\banswer\s*[:：]")
_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def _extract_code(text: str) -> str:
    """Extract code from the last markdown fenced code block."""
    blocks = _CODE_BLOCK.findall(text)
    if blocks:
        return blocks[-1].strip()
    return ""

def _eval_code(answer: str) -> bool:
    """Check if python code block exists and compiles successfully."""
    code = _extract_code(answer)
    if not code:
        log.warning("Code evaluation failed: No fenced python code block found.")
        return False
    try:
        compile(code, "<string>", "exec")
        log.info("Code evaluation passed: Code compiles successfully.")
        return True
    except Exception as e:
        log.warning("Code evaluation failed: Syntax check/compilation failed: %s", e)
        return False

def _eval_ner(prompt: str, answer: str) -> bool:
    """Ensure named entities are extracted and they actually exist in the prompt."""
    pairs = _NER_LINE.findall(answer)
    if not pairs:
        log.warning("NER evaluation failed: No key-value pairs matching entities pattern.")
        return False
        
    low_prompt = prompt.lower()
    for entity_type, entity_text in pairs:
        clean_text = entity_text.lower().strip().strip(".")
        if clean_text not in low_prompt:
            log.warning("NER evaluation failed: Extracted entity '%s' not found in prompt.", entity_text)
            return False
            
    log.info("NER evaluation passed: All extracted entities found in prompt.")
    return True

def _eval_sentiment(answer: str) -> bool:
    """Verify sentiment answer contains positive, negative, or neutral."""
    head = answer.strip().lower()
    for term in ("positive", "negative", "neutral"):
        if term in head:
            log.info("Sentiment evaluation passed: Found '%s' in answer.", term)
            return True
    log.warning("Sentiment evaluation failed: Answer does not contain positive, negative, or neutral.")
    return False

def _eval_summary(prompt: str, answer: str) -> bool:
    """Check summary constraints (word count or one-sentence constraint)."""
    if not answer.strip():
        log.warning("Summary evaluation failed: Empty answer.")
        return False
        
    # Check word limit constraint
    m = _WORD_LIMIT.search(prompt)
    if m:
        limit = int(m.group(1))
        words_count = len(answer.split())
        if words_count > limit:
            log.warning("Summary evaluation failed: Word count %d exceeds limit of %d.", words_count, limit)
            return False
            
    # Check one sentence constraint
    if _ONE_SENTENCE.search(prompt):
        # Split sentences by simple punctuation boundary
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", answer.strip()) if s.strip()]
        if len(sentences) != 1:
            log.warning("Summary evaluation failed: Found %d sentences, expected exactly 1.", len(sentences))
            return False
            
    log.info("Summary evaluation passed.")
    return True

def _eval_math(answer: str) -> bool:
    """
    Check the last sentence for digits. 
    If the last sentence has no digits, check the second-to-last sentence.
    If still not present or doesn't have exactly 1 number sequence, return False.
    """
    # Split the answer into sentences by sentence ending punctuation or newlines
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", answer.strip()) if s.strip()]
    if not sentences:
        log.warning("Math evaluation failed: No sentences extracted from answer.")
        return False
        
    target_sentence = None
    
    # 1. Check last sentence
    last_sent = sentences[-1]
    last_digits = _NUM.findall(last_sent.replace(",", ""))
    if last_digits:
        target_sentence = last_sent
        digits_found = last_digits
        log.debug("Math evaluation: Last sentence contains digits.")
    else:
        # 2. Check second-to-last sentence
        log.debug("Math evaluation: Last sentence has no digits. Checking second-to-last sentence.")
        if len(sentences) >= 2:
            prev_sent = sentences[-2]
            prev_digits = _NUM.findall(prev_sent.replace(",", ""))
            if prev_digits:
                target_sentence = prev_sent
                digits_found = prev_digits
                log.debug("Math evaluation: Second-to-last sentence contains digits.")
                
    if target_sentence is None:
        log.warning("Math evaluation failed: Neither last nor second-to-last sentence contains digits.")
        return False
        
    # Check for exactly 1 number sequence in the selected sentence
    if len(digits_found) != 1:
        log.warning("Math evaluation failed: Target sentence has %d number sequences (expected exactly 1). Sentence: '%s'", 
                    len(digits_found), target_sentence)
        return False
        
    log.info("Math evaluation passed: Target sentence has exactly 1 number sequence. Sentence: '%s'", target_sentence)
    return True

def _eval_logic(answer: str) -> bool:
    """Verify that logical reasoning contains 'Answer:'."""
    if _ANSWER_LINE.search(answer):
        log.info("Logic evaluation passed: Found 'Answer:' pattern.")
        return True
    log.warning("Logic evaluation failed: 'Answer:' pattern not found.")
    return False

def evaluate(category: str, prompt: str, answer: str) -> bool:
    """
    Evaluate the response format and content based on category-specific rules.
    Returns True if the check passes, False otherwise.
    """
    if not answer or not answer.strip():
        log.warning("Evaluation failed: Empty response.")
        return False
        
    log.info("Evaluating answer for category '%s'", category)
    
    if category in ("code generation", "code debugging"):
        return _eval_code(answer)
    elif category == "named entity recognition":
        return _eval_ner(prompt, answer)
    elif category == "Sentiment Classification":
        return _eval_sentiment(answer)
    elif category == "text summarization":
        return _eval_summary(prompt, answer)
    elif category == "mathematical reasoning":
        return _eval_math(answer)
    elif category == "logical/deductive reasoning":
        return _eval_logic(answer)
    elif category == "factual information":
        # Check if the answer contains "Answer:" case-insensitively
        if "answer:" in answer.lower():
            log.info("Factual evaluation passed: 'Answer:' found in response.")
            return True
        log.warning("Factual evaluation failed: 'Answer:' not found in response.")
        return False
        
    # Other categories pass by default
    log.info("No specific evaluator defined for category '%s'. Passing by default.", category)
    return True

def needs_answer_prefix(category: str, answer: str) -> bool:
    """
    Returns True if the category expects an 'Answer:' prefix but it is missing.
    """
    if not answer:
        return False
    if category == "factual information":
        return "answer:" not in answer.lower()
    if category == "logical/deductive reasoning":
        return not bool(_ANSWER_LINE.search(answer))
    return False

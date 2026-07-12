import re
import logging

log = logging.getLogger("router.evaluator.math")

_NUM = re.compile(r"-?\d+(?:\.\d+)?")
_ANSWER_PREFIX = re.compile(r"(?i)\b(answer|ans)\b.*?(-?\d+(?:\.\d+)?)")

def evaluate(answer: str) -> bool:
    """
    Check the last sentence (or second-to-last sentence) for digits.
    Accepts the validation if:
    - There is exactly 1 number sequence.
    - There are multiple numbers, but one directly follows 'answer:' or 'ans' separated by spaces/characters.
    - There are multiple numbers, using the last number in the sentence as the candidate answer.
    Supports negative numbers and floating-point values.
    """
    # Split the answer into sentences by sentence ending punctuation or newlines
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", answer.strip()) if s.strip()]
    if not sentences:
        log.warning("Math evaluation failed: No sentences extracted from answer.")
        return False
        
    target_sentence = None
    digits_found = []
    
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
        
    # Check digits count
    if len(digits_found) == 0:
        log.warning("Math evaluation failed: No number sequences found in target sentence.")
        return False
        
    if len(digits_found) == 1:
        log.info("Math evaluation passed: Target sentence has exactly 1 number sequence: %s", digits_found[0])
        return True
        
    # If multiple numbers exist:
    # 1. Try to extract the number directly following "answer" or "ans" (skipping spaces/characters)
    ans_match = _ANSWER_PREFIX.search(target_sentence)
    if ans_match:
        extracted_val = ans_match.group(2)
        log.info("Math evaluation passed: Extracted '%s' following 'answer'/'ans' from sentence: '%s'", 
                 extracted_val, target_sentence)
        return True
        
    # 2. Otherwise, accept by using the last number in the sentence
    last_num = digits_found[-1]
    log.info("Math evaluation passed: Multiple numbers found, accepted by using the last number '%s' in sentence: '%s'", 
             last_num, target_sentence)
    return True

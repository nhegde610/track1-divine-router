import re
import logging

log = logging.getLogger("router.evaluator.factual")

_ANSWER_PATTERN = re.compile(r"(?i)\b(answer|ans)\b")

def evaluate(answer: str) -> bool:
    """Verify that factual reasoning contains 'Answer:' or variations followed by text."""
    match = _ANSWER_PATTERN.search(answer)
    if match:
        suffix = answer[match.end():]
        cleaned = re.sub(r"[:：\-?\s]", "", suffix)
        if len(cleaned) > 0:
            log.info("Factual evaluation passed: 'Answer:' or variant followed by text found.")
            return True
    log.warning("Factual evaluation failed: 'Answer:' or variant with text not found.")
    return False

def needs_prefix(answer: str) -> bool:
    """Returns True if the 'Answer:' prefix or variant followed by text is missing."""
    if not answer:
        return False
    match = _ANSWER_PATTERN.search(answer)
    if not match:
        return True
    suffix = answer[match.end():]
    cleaned = re.sub(r"[:：\-?\s]", "", suffix)
    return len(cleaned) == 0

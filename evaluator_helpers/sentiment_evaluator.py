import logging

log = logging.getLogger("router.evaluator.sentiment")

def evaluate(answer: str) -> bool:
    """Verify sentiment answer contains positive, negative, or neutral."""
    head = answer.strip().lower()
    for term in ("positive", "negative", "neutral"):
        if term in head:
            log.info("Sentiment evaluation passed: Found '%s' in answer.", term)
            return True
    log.warning("Sentiment evaluation failed: Answer does not contain positive, negative, or neutral.")
    return False

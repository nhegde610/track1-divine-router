import re
import logging

log = logging.getLogger("router.evaluator.summarization")

_WORD_LIMIT = re.compile(r"(?i)(?:in |at most |no more than |under |fewer than |maximum (?:of )?)(\d+) words")
_ONE_SENTENCE = re.compile(r"\bone sentence\b", re.I)

def evaluate(prompt: str, answer: str) -> bool:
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

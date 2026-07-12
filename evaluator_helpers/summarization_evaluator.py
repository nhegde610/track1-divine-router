import re
import logging

log = logging.getLogger("router.evaluator.summarization")

_WORD_LIMIT = re.compile(r"(?i)(?:in |at most |no more than |under |fewer than |maximum (?:of )?)(\d+) words")
_ONE_SENTENCE = re.compile(r"\bone sentence\b", re.I)

_NUMBER_MAP = {
    "one": 1, "a single": 1, "1": 1,
    "two": 2, "2": 2,
    "three": 3, "3": 3,
    "four": 4, "4": 4,
    "five": 5, "5": 5,
    "six": 6, "6": 6,
    "seven": 7, "7": 7,
    "eight": 8, "8": 8,
    "nine": 9, "9": 9,
    "ten": 10, "10": 10
}

_SENTENCE_OR_BULLET = re.compile(
    r"\b(one|a single|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+(?:sentence|bullet point)s?\b",
    re.IGNORECASE
)

def evaluate(prompt: str, answer: str) -> bool:
    """Check summary constraints (word count or sentence count constraints)."""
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
            
    # Check sentence or bullet point count constraints
    m_sb = _SENTENCE_OR_BULLET.search(prompt)
    if m_sb:
        val = m_sb.group(1).lower()
        expected_count = _NUMBER_MAP.get(val, None)
        if expected_count is None:
            try:
                expected_count = int(val)
            except ValueError:
                expected_count = 2 # default
                
        is_bullet = "bullet" in m_sb.group(0).lower()
        if not is_bullet:
            # Check sentence count
            sentences = [s for s in re.split(r"(?<=[.!?])\s+", answer.strip()) if s.strip()]
            if len(sentences) != expected_count:
                log.warning("Summary evaluation failed: Found %d sentences, expected %d.", len(sentences), expected_count)
                return False
    elif _ONE_SENTENCE.search(prompt):
        # Fallback check for one sentence if not matched above
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", answer.strip()) if s.strip()]
        if len(sentences) != 1:
            log.warning("Summary evaluation failed: Found %d sentences, expected exactly 1.", len(sentences))
            return False
            
    log.info("Summary evaluation passed.")
    return True

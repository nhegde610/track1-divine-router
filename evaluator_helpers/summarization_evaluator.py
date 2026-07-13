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

_NUMBER_PATTERN = r"(?:one|a single|two|three|four|five|six|seven|eight|nine|ten|\d+)"

_SENTENCE_RANGE = re.compile(
    rf"\b({_NUMBER_PATTERN})\s*(?:-|to|or)\s*({_NUMBER_PATTERN})\s+(?:sentence|bullet point)s?\b",
    re.IGNORECASE
)

_SENTENCE_OR_BULLET = re.compile(
    rf"\b({_NUMBER_PATTERN})\s+(?:sentence|bullet point)s?\b",
    re.IGNORECASE
)

_WORD_RANGE = re.compile(
    r"\b(\d+)\s*(?:-|to|or|and)\s*(\d+)\s+words\b",
    re.IGNORECASE
)

def parse_number(val: str) -> int:
    val_clean = val.lower().strip()
    val_mapped = _NUMBER_MAP.get(val_clean, None)
    if val_mapped is not None:
        return val_mapped
    try:
        return int(val_clean)
    except ValueError:
        return None

def evaluate(prompt: str, answer: str) -> bool:
    """Check summary constraints (word count or sentence count constraints)."""
    if not answer.strip():
        log.warning("Summary evaluation failed: Empty answer.")
        return False
        
    words_count = len(answer.split())

    # Check word range constraint
    m_wr = _WORD_RANGE.search(prompt)
    if m_wr:
        try:
            w1 = int(m_wr.group(1))
            w2 = int(m_wr.group(2))
            min_w = min(w1, w2)
            max_w = max(w1, w2)
            if not (min_w <= words_count <= max_w):
                log.warning("Summary evaluation failed: Word count %d is not between %d and %d.", words_count, min_w, max_w)
                return False
        except ValueError:
            pass
    else:
        # Check standard word limit constraint
        m_wl = _WORD_LIMIT.search(prompt)
        if m_wl:
            limit = int(m_wl.group(1))
            if words_count > limit:
                log.warning("Summary evaluation failed: Word count %d exceeds limit of %d.", words_count, limit)
                return False

    # Check sentence range constraint
    m_sr = _SENTENCE_RANGE.search(prompt)
    if m_sr:
        is_bullet = "bullet" in m_sr.group(0).lower()
        if not is_bullet:
            v1 = m_sr.group(1)
            v2 = m_sr.group(2)
            n1 = parse_number(v1)
            n2 = parse_number(v2)
            if n1 is not None and n2 is not None:
                min_s = min(n1, n2)
                max_s = max(n1, n2)
                sentences = [s for s in re.split(r"(?<=[.!?])\s+", answer.strip()) if s.strip()]
                if not (min_s <= len(sentences) <= max_s):
                    log.warning("Summary evaluation failed: Found %d sentences, expected between %d and %d.", len(sentences), min_s, max_s)
                    return False
    else:
        # Check single sentence or bullet point count constraints
        m_sb = _SENTENCE_OR_BULLET.search(prompt)
        if m_sb:
            val = m_sb.group(1).lower()
            expected_count = parse_number(val)
            if expected_count is None:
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

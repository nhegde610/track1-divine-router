import logging
import re

log = logging.getLogger("router.fallback.summarization")

# Ensure NLTK packages are loaded
try:
    import nltk
    for _pkg in ("punkt", "punkt_tab"):
        try:
            nltk.data.find(f"tokenizers/{_pkg}")
        except LookupError:
            log.info("Downloading NLTK package: %s", _pkg)
            nltk.download(_pkg, quiet=True)
            
    from sumy.parsers.plaintext import PlaintextParser
    from sumy.nlp.tokenizers import Tokenizer
    from sumy.summarizers.lsa import LsaSummarizer
    
    _summarizer = LsaSummarizer()
    _tokenizer = Tokenizer("english")
    log.info("Sumy LSA summarizer successfully initialized.")
except Exception as e:
    log.warning("sumy LSA unavailable (%s); local summarization disabled", e)
    _summarizer = None

# Regex to strip instructions (e.g. "Summarise: ", "condense this:")
_INSTRUCTION = re.compile(
    r"^\s*(summari[sz]e|condense|shorten|give (me )?(a|the) summary|tl;?dr)\b[^\n:]*[:\n]",
    re.IGNORECASE
)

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

def _get_sentence_count(prompt: str) -> int:
    """Detect if prompt asks for a specific sentence or bullet count, default to 2."""
    match = _SENTENCE_OR_BULLET.search(prompt)
    if match:
        val = match.group(1).lower()
        if val in _NUMBER_MAP:
            return _NUMBER_MAP[val]
        try:
            return int(val)
        except ValueError:
            pass
            
    # Fallback to check for "one sentence" if not matched above
    if re.search(r"\bin (one|a single|1) sentence\b", prompt, re.IGNORECASE):
        return 1
        
    return 2  # default

def summarize(prompt: str) -> str:
    """Extract summary using LSA algorithm."""
    if _summarizer is None:
        log.error("LSA summarizer is not initialized.")
        return ""
        
    log.debug("Summarizing prompt: %s...", prompt[:100].replace('\n', ' '))
    
    # Strip any leading instruction
    text = _INSTRUCTION.sub("", prompt).strip() or prompt
    sentence_count = _get_sentence_count(prompt)
    log.info("Summarizing with LSA: sentence_count=%d, text_len=%d", sentence_count, len(text))
    
    try:
        parser = PlaintextParser.from_string(text, _tokenizer)
        picked = _summarizer(parser.document, sentence_count)
        summary = " ".join(str(s) for s in picked).strip()
        log.info("Generated LSA summary (%d chars): %s", len(summary), summary)
        return summary
    except Exception as e:
        log.error("LSA summarization failed: %s", e)
        return ""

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
    from sumy.summarizers.text_rank import TextRankSummarizer
    
    _summarizer = TextRankSummarizer()
    _tokenizer = Tokenizer("english")
    log.info("Sumy TextRank summarizer successfully initialized.")
except Exception as e:
    log.warning("sumy TextRank unavailable (%s); local summarization disabled", e)
    _summarizer = None

# Regex to strip instructions (e.g. "Summarise: ", "condense this:")
_INSTRUCTION = re.compile(
    r"^\s*(summari[sz]e|condense|shorten|give (me )?(a|the) summary|tl;?dr)\b[^\n:]*[:\n]",
    re.IGNORECASE
)

def _get_sentence_count(prompt: str) -> int:
    """Detect if prompt asks for a specific sentence count, default to 1."""
    if re.search(r"\bin (one|a single|1) sentence\b", prompt, re.IGNORECASE):
        return 1
    return 2  # default to 2 if not explicitly one sentence

def summarize(prompt: str) -> str:
    """Extract summary using TextRank algorithm."""
    if _summarizer is None:
        log.error("TextRank summarizer is not initialized.")
        return ""
        
    log.debug("Summarizing prompt: %s...", prompt[:100].replace('\n', ' '))
    
    # Strip any leading instruction
    text = _INSTRUCTION.sub("", prompt).strip() or prompt
    sentence_count = _get_sentence_count(prompt)
    log.info("Summarizing with TextRank: sentence_count=%d, text_len=%d", sentence_count, len(text))
    
    try:
        parser = PlaintextParser.from_string(text, _tokenizer)
        picked = _summarizer(parser.document, sentence_count)
        summary = " ".join(str(s) for s in picked).strip()
        log.info("Generated TextRank summary (%d chars): %s", len(summary), summary)
        return summary
    except Exception as e:
        log.error("TextRank summarization failed: %s", e)
        return ""

"""Local, zero-token extractive summarization via sumy (LexRank, pure Python).

Only fires for SHORT prompts (<= SUMY_MAX_LEN chars). Extractive summarizers pick
existing sentences from the source, so they work best on short, self-contained
text; long articles with abstractive reference summaries are left to the LLM.

Returns the selected sentence(s), or None when it can't/shouldn't summarize
(too long, unavailable, or empty result) so the caller falls back to the LLM.
"""

import logging
import os
import re

log = logging.getLogger("track1.local_summary")

MAX_LEN = int(os.environ.get("SUMY_MAX_LEN", "500"))   # chars; longer -> LLM
_SENT_COUNT = int(os.environ.get("SUMY_SENTENCES", "1"))

try:
    import nltk
    for _pkg in ("punkt", "punkt_tab"):
        try:
            nltk.data.find(f"tokenizers/{_pkg}")
        except LookupError:
            nltk.download(_pkg, quiet=True)
    from sumy.parsers.plaintext import PlaintextParser
    from sumy.nlp.tokenizers import Tokenizer
    from sumy.summarizers.lex_rank import LexRankSummarizer
    _summarizer = LexRankSummarizer()
    _tokenizer = Tokenizer("english")
except Exception as e:  # dependency/data missing -> disable, LLM handles it
    log.warning("sumy unavailable (%s); local summary disabled", e)
    _summarizer = None

# Strip a leading instruction line ("Summarize the following:") so we summarize
# the article, not the prompt boilerplate.
_INSTRUCTION = re.compile(
    r"^\s*(summari[sz]e|condense|shorten|give (me )?(a|the) summary|tl;?dr)\b[^\n:]*[:\n]",
    re.IGNORECASE)


def _n_sentences(prompt: str) -> int:
    m = re.search(r"\bin (one|a single|1) sentence\b", prompt, re.IGNORECASE)
    return 1 if m else _SENT_COUNT


def can_handle(prompt: str) -> bool:
    return _summarizer is not None and 0 < len(prompt or "") <= MAX_LEN


def summarize(prompt: str):
    """Return an extractive summary string, or None to defer to the LLM."""
    if not can_handle(prompt):
        return None
    text = _INSTRUCTION.sub("", prompt).strip() or prompt
    try:
        parser = PlaintextParser.from_string(text, _tokenizer)
        picked = _summarizer(parser.document, _n_sentences(prompt))
        summary = " ".join(str(s) for s in picked).strip()
        return summary or None
    except Exception as e:
        log.warning("sumy failed (%s); deferring to LLM", e)
        return None

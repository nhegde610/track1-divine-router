import logging
import os

log = logging.getLogger("router.vader_sentiment")

# Chars: prompts longer than this go to the LLM (VADER degrades on long reviews).
MAX_LEN = int(os.environ.get("VADER_MAX_LEN", "400"))
# Standard VADER thresholds; the dead-band in between is "too close to call".
_POS_T = 0.05
_NEG_T = -0.05

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    _analyzer = SentimentIntensityAnalyzer()
    log.info("vaderSentiment analyzer successfully initialized.")
except Exception as e:
    log.warning("vaderSentiment unavailable (%s); local VADER sentiment disabled", e)
    _analyzer = None

def can_handle(text: str) -> bool:
    """True only when VADER is available and the text is short enough to trust."""
    return _analyzer is not None and len(text or "") <= MAX_LEN

def analyze_sentiment(text: str):
    """Return 'positive'/'negative', or None when VADER shouldn't decide."""
    if not can_handle(text):
        log.debug("VADER cannot handle this text (length=%d or analyzer not loaded)", len(text or ""))
        return None
    
    try:
        score = _analyzer.polarity_scores(text)["compound"]
        log.info("VADER polarity score: %.4f", score)
        if score >= _POS_T:
            return "positive"
        if score <= _NEG_T:
            return "negative"
        return "neutral"
    except Exception as e:
        log.warning("VADER sentiment analysis failed: %s", e)
        return None

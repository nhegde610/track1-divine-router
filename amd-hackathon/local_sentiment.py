"""Local, zero-token sentiment via VADER (lexicon + rule based, pure Python).

Only fires for SHORT sentiment prompts (<= VADER_MAX_LEN chars) where VADER is
reliable — long/mixed reviews and ambiguous scores fall back to the LLM. VADER's
weakness is contrastive text (it just sums word valence with no notion of a final
verdict), which correlates with length; the length gate keeps us on its strengths.

Returns a bare lowercase label ("positive"/"negative") to match the grader's
expected sentiment output. An ambiguous score (near zero) returns None so the
caller escalates to the LLM rather than guessing "neutral" on a binary review.
"""

import logging
import os

log = logging.getLogger("track1.local_sentiment")

# Chars: prompts longer than this go to the LLM (VADER degrades on long reviews).
MAX_LEN = int(os.environ.get("VADER_MAX_LEN", "400"))
# Standard VADER thresholds; the dead-band in between is "too close to call".
_POS_T = 0.05
_NEG_T = -0.05

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    _analyzer = SentimentIntensityAnalyzer()
except Exception as e:  # dependency missing/broken -> silently disable, LLM handles it
    log.warning("vaderSentiment unavailable (%s); local sentiment disabled", e)
    _analyzer = None


def can_handle(prompt: str) -> bool:
    """True only when VADER is available and the prompt is short enough to trust."""
    return _analyzer is not None and len(prompt or "") <= MAX_LEN


def classify(prompt: str):
    """Return 'positive'/'negative', or None when VADER shouldn't decide
    (unavailable, too long, or the score is too ambiguous to be safe)."""
    if not can_handle(prompt):
        return None
    score = _analyzer.polarity_scores(prompt)["compound"]
    if score >= _POS_T:
        return "positive"
    if score <= _NEG_T:
        return "negative"
    return None  # ambiguous -> let the LLM decide

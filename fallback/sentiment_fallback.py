import logging
from textblob import TextBlob

log = logging.getLogger("router.fallback.sentiment")

def get_sentiment(text: str) -> str:
    """Analyze the sentiment of a text using TextBlob and return positive, negative, or neutral."""
    log.debug("Analyzing sentiment for text: %s...", text[:100].replace('\n', ' '))
    try:
        blob = TextBlob(text)
        polarity = blob.sentiment.polarity
        log.info("TextBlob polarity score: %.4f", polarity)
        
        if polarity > 0.0:
            result = "positive"
        elif polarity < 0.0:
            result = "negative"
        else:
            result = "neutral"
            
        log.info("Sentiment classification result: %s", result)
        return result
    except Exception as e:
        log.error("TextBlob analysis failed: %s. Defaulting to neutral.", e)
        return "neutral"

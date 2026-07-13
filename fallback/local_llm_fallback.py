import time
import logging
import config
import prompts_config
import llm_client
import evaluator
import fallback

log = logging.getLogger("router.fallback.local_llm_fallback")

def get_external_model(category: str) -> str:
    """
    Resolve the category to its specific Fireworks model name.
    """
    if category in ("factual information", "named entity recognition", "text summarization", "Sentiment Classification"):
        return config.EXTERNAL_MODEL_DEFAULT
    elif category in ("code generation", "code debugging"):
        return config.EXTERNAL_MODEL_CODE
    elif category in ("logical/deductive reasoning", "mathematical reasoning"):
        return config.EXTERNAL_MODEL_REASONING
    return config.EXTERNAL_MODEL_REASONING

def call_external_with_retry(category: str, prompt: str, messages: list, max_tokens: int, temperature: float, reasoning_effort: str, model_override: str = None) -> str:
    """
    Call the external model, retrying after 5 seconds if the first attempt fails.
    If both attempts fail, return "" (empty string) as a final resort.
    """
    ext_model = model_override if model_override is not None else get_external_model(category)
    
    for attempt in (1, 2):
        try:
            log.info("Calling external LLM (model='%s', attempt %d/2)...", ext_model, attempt)
            ext_resp = llm_client.chat_external(
                model=ext_model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                reasoning_effort=reasoning_effort
            )
            choices = ext_resp.get("choices", [])
            if choices:
                ext_answer = choices[0]["message"]["content"].strip()
                ext_answer = evaluator.sanitize_unprintable(ext_answer)
                log.info("External LLM Output Response: '%s'", ext_answer)
                if evaluator.is_gibberish(ext_answer):
                    raise ValueError("External LLM response is detected as gibberish.")
                return ext_answer
            raise RuntimeError("External LLM returned empty choices.")
        except Exception as e:
            log.error("External LLM call failed on attempt %d: %s", attempt, e)
            if attempt == 1:
                log.info("Waiting 5 seconds before retrying external LLM...")
                time.sleep(5)
                
    log.warning("Both external LLM calls failed. Returning empty string as a final resort.")
    return ""

def handle_fallback(category: str, prompt: str, messages: list, max_tokens: int, temperature: float, reasoning_effort: str) -> str:
    """
    Execute category-specific local fallbacks first, then escalate to external LLMs if fallback fails or is not defined.
    """
    log.info("Local LLM path failed or offline. Checking category fallbacks...")
    
    # Step A: Category Fallback
    if category == "text summarization":
        log.info("Attempting local LSA summarization fallback...")
        try:
            summary = fallback.summarize(prompt)
            passed, corrected_summary = evaluator.evaluate_and_correct(category, prompt, summary)
            if summary and passed:
                log.info("Summarization task successfully resolved by local LSA fallback.")
                return corrected_summary
            log.warning("Local LSA summarization output did not satisfy evaluator constraints.")
        except Exception as ex:
            log.error("Local LSA summarization fallback raised an exception: %s", ex)
            
    elif category == "Sentiment Classification":
        log.info("Attempting local TextBlob sentiment analysis fallback...")
        try:
            sentiment = fallback.get_sentiment(prompt)
            passed, corrected_sentiment = evaluator.evaluate_and_correct(category, prompt, sentiment)
            if sentiment and passed:
                log.info("Sentiment task successfully resolved by local TextBlob fallback: %s", corrected_sentiment)
                return corrected_sentiment
            log.warning("Local TextBlob sentiment output did not satisfy evaluator constraints.")
        except Exception as ex:
            log.error("Local TextBlob sentiment fallback raised an exception: %s", ex)
            
    # Step B: External LLM Escalation
    log.info("Escalating task to external LLM routing...")
    return call_external_with_retry(
        category=category,
        prompt=prompt,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
        reasoning_effort=reasoning_effort
    )

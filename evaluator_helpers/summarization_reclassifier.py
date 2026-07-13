import logging
import llm_client
import config

log = logging.getLogger("router.evaluator.summarization_reclassifier")

def reclassify_summarization(prompt: str) -> str:
    """
    Re-evaluates a prompt classified as 'text summarization' using the local LLM
    to check if it actually belongs to 'text summarization', 'logical/deductive reasoning',
    'mathematical reasoning', or 'factual information'.
    """
    log.info("Re-evaluating 'text summarization' classification...")
    system_prompt = (
        "You are an expert task classifier. Analyze the following prompt and classify it into one of these four categories:\n"
        "- 'text summarization' (for tasks summarizing, condensing, or extracting key points of a text)\n"
        "- 'logical/deductive reasoning' (for tasks requiring logical inference, deduction, puzzles, or step-by-step reasoning)\n"
        "- 'mathematical reasoning' (for tasks requiring math calculations, formulas, equations, or math puzzles)\n"
        "- 'factual information' (for tasks asking for factual knowledge, explanations, or information about the world)\n\n"
        "Respond with exactly one of these strings: 'text summarization', 'logical/deductive reasoning', 'mathematical reasoning', or 'factual information'. "
        "Do not explain or include any other text."
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt}
    ]
    try:
        resp = llm_client.chat_local(
            model=config.LOCAL_MODEL_PATH,
            messages=messages,
            max_tokens=30,
            temperature=0.0
        )
        choices = resp.get("choices", [])
        if choices:
            content = choices[0]["message"]["content"].strip().lower()
            log.info("Local LLM re-classification response: '%s'", content)
            if "logical" in content or "deductive" in content or "reasoning" in content:
                # Disambiguate math reasoning vs logical reasoning
                if "math" in content:
                    return "mathematical reasoning"
                return "logical/deductive reasoning"
            elif "math" in content:
                return "mathematical reasoning"
            elif "factual" in content or "information" in content:
                return "factual information"
            elif "summarization" in content:
                return "text summarization"
            else:
                log.warning("Unexpected re-classification response '%s'. Defaulting to text summarization.", content)
                return "text summarization"
        else:
            log.warning("No choices returned in local LLM re-classification. Defaulting to text summarization.")
            return "text summarization"
    except Exception as e:
        log.error("Failed to re-classify summarization prompt: %s. Defaulting to text summarization.", e)
        return "text summarization"

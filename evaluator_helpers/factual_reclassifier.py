import logging
import llm_client
import config

log = logging.getLogger("router.evaluator.factual_reclassifier")

def reclassify_factual(prompt: str) -> str:
    """
    Re-evaluates a prompt classified as 'factual information' using the local LLM
    to check if it actually belongs to 'factual information', 'logical/deductive reasoning',
    'mathematical reasoning', or 'text summarization'.
    """
    log.info("Re-evaluating 'factual information' classification...")
    system_prompt = (
        "You are an expert task classifier. Analyze the following prompt and classify it into one of these four categories:\n"
        "- 'factual information' (for tasks asking for factual knowledge, explanations, or information about the world)\n"
        "- 'logical/deductive reasoning' (for tasks requiring logical inference, deduction, puzzles, or step-by-step reasoning)\n"
        "- 'mathematical reasoning' (for tasks requiring math calculations, formulas, equations, or math puzzles)\n"
        "- 'text summarization' (for tasks summarizing, condensing, or extracting key points of a text)\n\n"
        "Respond with exactly one of these strings: 'factual information', 'logical/deductive reasoning', 'mathematical reasoning', or 'text summarization'. "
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
            elif "summarization" in content:
                return "text summarization"
            elif "factual" in content or "information" in content:
                return "factual information"
            else:
                log.warning("Unexpected re-classification response '%s'. Defaulting to factual information.", content)
                return "factual information"
        else:
            log.warning("No choices returned in local LLM re-classification. Defaulting to factual information.")
            return "factual information"
    except Exception as e:
        log.error("Failed to re-classify factual prompt: %s. Defaulting to factual information.", e)
        return "factual information"

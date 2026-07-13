import logging
import llm_client
import config

log = logging.getLogger("router.evaluator.difficulty_grader")

def grade_difficulty(prompt: str) -> str:
    """
    Grades the difficulty of the prompt using the local LLM.
    Returns "simple", "medium", or "hard".
    """
    log.info("Grading prompt difficulty...")
    system_prompt = (
        "Grade whether the following task is 'simple', 'medium', or 'hard' for a small language model to correctly answer. "
        "Respond with exactly one word: 'simple', 'medium', or 'hard'. Do not explain or add any other text."
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt}
    ]
    try:
        resp = llm_client.chat_local(
            model=config.LOCAL_MODEL_PATH,
            messages=messages,
            max_tokens=2,
            temperature=0.0
        )
        choices = resp.get("choices", [])
        if choices:
            content = choices[0]["message"]["content"].strip().lower()
            log.info("Local LLM grading response: '%s'", content)
            if "simple" in content:
                return "simple"
            elif "medium" in content:
                return "medium"
            elif "hard" in content:
                return "hard"
            else:
                log.warning("Unexpected difficulty grade '%s'. Defaulting to simple.", content)
                return "simple"
        else:
            log.warning("No choices returned in local LLM grading response. Defaulting to simple.")
            return "simple"
    except Exception as e:
        log.error("Failed to grade difficulty of prompt: %s. Defaulting to simple.", e)
        return "simple"

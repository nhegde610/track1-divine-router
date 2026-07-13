import logging
import llm_client
import config

log = logging.getLogger("router.evaluator.correctness_judge")

def check_self_correctness(prompt: str, proposed_answer: str) -> bool:
    """
    Asks the local LLM to judge if the proposed answer to the prompt is correct.
    Returns True if correct, False otherwise.
    """
    log.info("Checking self-correctness of proposed answer...")
    system_prompt = (
        "Judge whether the proposed answer to the user prompt is correct or not. "
        "Respond with exactly 'correct' or 'incorrect'. Do not explain or include any other text."
    )
    user_prompt = f"Prompt: {prompt}\nProposed Answer: {proposed_answer}\nIs this answer correct?"
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]
    try:
        resp = llm_client.chat_local(
            model=config.LOCAL_MODEL_PATH,
            messages=messages,
            max_tokens=10,
            temperature=0.0
        )
        choices = resp.get("choices", [])
        if choices:
            content = choices[0]["message"]["content"].strip().lower()
            log.info("Local LLM self-correctness judgment: '%s'", content)
            if "correct" in content and "incorrect" not in content:
                return True
            else:
                return False
        else:
            log.warning("No choices returned in local LLM self-correctness judgment. Defaulting to False.")
            return False
    except Exception as e:
        log.error("Failed to check self-correctness of proposed answer: %s. Defaulting to False.", e)
        return False

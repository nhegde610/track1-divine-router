import json
import logging
import os
os.environ["GGML_DETERMINISTIC"] = "1"
import sys
import time
import traceback

# Import decoupled modules
import config
import prompts_config
import classifier
import sentiment_analyzer
import text_summarizer
import perplexity
import local_llm_server
import llm_client
import evaluator

import argparse

# Parse arguments first for logging config
parser = argparse.ArgumentParser()
parser.add_argument("--debug", action="store_true", help="Enable debug logging and write to logs.txt")
args, unknown = parser.parse_known_args()

handlers = [logging.StreamHandler(sys.stdout)]
log_level = logging.INFO

if args.debug:
    log_level = logging.DEBUG
    handlers.append(logging.FileHandler("logs.txt", mode="w", encoding="utf-8"))

# Setup logging
logging.basicConfig(
    level=log_level,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    handlers=handlers
)
log = logging.getLogger("router.main")

# Setup runtime constraints
RUNTIME_BUDGET_S = 9 * 60   # 9 minutes
FLUSH_MARGIN_S = 30         # 30 seconds before budget ends
START_TIME = time.monotonic()

def deadline_reached() -> bool:
    return time.monotonic() - START_TIME > RUNTIME_BUDGET_S - FLUSH_MARGIN_S

def get_input_output_paths():
    """Resolve input/output paths with backups in case of mount missing."""
    input_path = os.environ.get("INPUT_PATH", config.INPUT_PATH)
    if not os.path.exists(input_path):
        log.info("Input path %s not found. Falling back to backup path %s", input_path, config.BACKUP_INPUT_PATH)
        input_path = config.BACKUP_INPUT_PATH
        
    output_path = os.environ.get("OUTPUT_PATH", config.OUTPUT_PATH)
    parent_dir = os.path.dirname(output_path)
    if parent_dir:
        try:
            os.makedirs(parent_dir, exist_ok=True)
        except Exception as e:
            log.warning("Could not create directory for %s: %s. Falling back to backup %s", 
                        output_path, e, config.BACKUP_OUTPUT_PATH)
            output_path = config.BACKUP_OUTPUT_PATH
            
    return input_path, output_path

def write_results(results: dict, output_path: str):
    """Write results list to output_path atomically using a temp file."""
    out = [{"task_id": tid, "answer": ans} for tid, ans in results.items()]
    parent_dir = os.path.dirname(output_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
        
    tmp_path = output_path + ".tmp"
    log.debug("Writing %d results atomically to %s via %s", len(out), output_path, tmp_path)
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, output_path)
        log.info("Atomically updated results file: %s", output_path)
    except Exception as e:
        log.error("Failed to write results file: %s", e)

def solve(prompt: str, category: str) -> str:
    """
    Route task through the appropriate pipeline:
    - Sentiment Classification: TextBlob (local)
    - text summarization: TextRank (local), fallback to local LLM/external
    - Other tasks: local LLM (gemma-4-e2b), evaluates perplexity and format. 
      If high perplexity or evaluator check fails -> escalate to Fireworks API.
    """
    log.info("Processing task: category='%s'", category)
    
    # 1. Sentiment Classification: Route through LLM instead of TextBlob
    # if category == "Sentiment Classification":
    #     sentiment = sentiment_analyzer.get_sentiment(prompt)
    #     log.info("Sentiment task resolved locally by TextBlob: %s", sentiment)
    #     return sentiment
        
    # 2. text summarization: handled by local LLM first, fallback to TextRank
    # (We bypass immediate TextRank resolution here and try local LLM first in step 3)

    # Get prompts and parameters
    sys_prompt = prompts_config.SYSTEM_PROMPTS.get(category, "")
    params = prompts_config.PARAMETERS.get(category, {})
    max_tokens = params.get("max_token", 150)
    temperature = params.get("temperature", 0.0)
    reasoning_effort = params.get("reasoning_effort", "none")
    
    messages = []
    if sys_prompt:
        messages.append({"role": "system", "content": sys_prompt})
    messages.append({"role": "user", "content": prompt})

    local_answer = ""
    local_failed = False
    
    # 3. Local LLM Attempt (gemma-4-e2b)
    try:
        log.info("Calling local LLM...")
        if sys_prompt:
            log.info("Local LLM Input - System Prompt: '%s' | User Prompt: '%s'", sys_prompt, prompt)
        else:
            log.info("Local LLM Input - User Prompt: '%s'", prompt)
            
        local_resp = llm_client.chat_local(
            model=config.LOCAL_MODEL_PATH,
            messages=messages,
            max_tokens=None,
            temperature=None
        )
        
        choices = local_resp.get("choices", [])
        if choices:
            local_answer = choices[0]["message"]["content"].strip()
            log.info("Local LLM Full Output Response: '%s'", local_answer)
            
            # Check evaluator format check
            passed, corrected_ans = evaluator.evaluate_and_correct(category, prompt, local_answer)
            if passed:
                log.info("Local LLM answer successfully passed evaluator gate.")
                return corrected_ans
            elif evaluator.needs_answer_prefix(category, local_answer):
                modified_answer = "Answer: " + local_answer
                log.info("Local LLM evaluator failed due to missing 'Answer:'. Prepending 'Answer: ' and checking again.")
                passed, corrected_mod_ans = evaluator.evaluate_and_correct(category, prompt, modified_answer)
                if passed:
                    log.info("Modified local LLM answer successfully passed evaluator gate.")
                    return corrected_mod_ans
                else:
                    log.warning("Modified local LLM answer failed evaluator gate.")
                    local_failed = True
            else:
                log.warning("Local LLM answer failed evaluator gate.")
                local_failed = True
        else:
            log.warning("Local LLM returned empty choices list.")
            local_failed = True
    except Exception as e:
        log.error("Local LLM call failed with error: %s", e)
        local_failed = True

    # 3.5 Fallback to TextRank for summarization tasks if local LLM fails
    if local_failed and category == "text summarization":
        log.info("Local LLM failed for text summarization. Falling back to TextRank...")
        try:
            summary = text_summarizer.summarize(prompt)
            passed, corrected_summary = evaluator.evaluate_and_correct(category, prompt, summary)
            if summary and passed:
                log.info("Summarization task resolved by fallback to TextRank.")
                return corrected_summary
            log.warning("Fallback TextRank summarization failed evaluator gate.")
        except Exception as e:
            log.error("Fallback TextRank summarization raised an error: %s", e)

    # 3.6 Fallback to TextBlob for sentiment analysis if local LLM fails
    if local_failed and category == "Sentiment Classification":
        log.info("Local LLM failed for sentiment classification. Falling back to TextBlob...")
        try:
            sentiment = sentiment_analyzer.get_sentiment(prompt)
            passed, corrected_sentiment = evaluator.evaluate_and_correct(category, prompt, sentiment)
            if sentiment and passed:
                log.info("Sentiment task resolved by fallback to TextBlob: %s", corrected_sentiment)
                return corrected_sentiment
            log.warning("Fallback TextBlob sentiment failed evaluator gate.")
        except Exception as e:
            log.error("Fallback TextBlob sentiment raised an error: %s", e)

    # 4. External LLM Escalation
    # Choose external model: code categories use kimi-k2p7-code, others use gemma-4-31b-it
    if category in ("code generation", "code debugging"):
        ext_model = config.EXTERNAL_MODEL_CODE
    else:
        ext_model = config.EXTERNAL_MODEL_REASONING
        
    log.info("Escalating to external LLM: model='%s'", ext_model)
    if sys_prompt:
        log.info("External LLM Input - System Prompt: '%s' | User Prompt: '%s'", sys_prompt, prompt)
    else:
        log.info("External LLM Input - User Prompt: '%s'", prompt)
        
    try:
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
            log.info("External LLM Full Output Response: '%s'", ext_answer)
            return ext_answer
        else:
            log.warning("External LLM returned empty choices list.")
    except Exception as e:
        log.error("External LLM call failed with error: %s", e)
        
    # Return local answer as fallback if external failed
    log.info("Returning local answer as fallback (length=%d).", len(local_answer))
    return local_answer

def main():
    input_path, output_path = get_input_output_paths()
    log.info("Starting AI Router pipeline. Input: %s, Output: %s", input_path, output_path)
    
    # 1. Load tasks
    try:
        with open(input_path, "r", encoding="utf-8") as f:
            tasks = json.load(f)
    except Exception as e:
        log.critical("Could not load tasks file from %s: %s", input_path, e)
        sys.exit(1)
        
    if not isinstance(tasks, list):
        log.critical("Tasks input is not a JSON list. Exiting.")
        sys.exit(1)
        
    log.info("Loaded %d tasks.", len(tasks))
    
    # 2. Seed empty answers for all task_ids
    results = {task.get("task_id", f"idx_{i}"): "" for i, task in enumerate(tasks)}
    write_results(results, output_path)
    
    # 3. Start local llama-server (Crashes main if it fails to start)
    log.info("Initializing local llama-server...")
    local_llm_server.start_server(timeout=90)
    
    # 4. Deduplicate tasks
    unique_groups = {}
    for task in tasks:
        prompt = task.get("prompt", "")
        unique_groups.setdefault(prompt, []).append(task)
        
    if len(unique_groups) < len(tasks):
        log.info("Deduplicated %d tasks into %d unique prompts.", len(tasks), len(unique_groups))
        
    # 5. Process loop
    try:
        for idx, (prompt, group) in enumerate(unique_groups.items(), 1):
            if deadline_reached():
                log.warning("Deadline reached. Stopping pipeline. Remaining prompts: %d", len(unique_groups) - idx + 1)
                break
                
            first_task = group[0]
            task_id = first_task.get("task_id", f"idx_{idx}")
            log.info("Solving prompt group %d/%d (represented by task_id: %s)", idx, len(unique_groups), task_id)
            
            # Classify
            category = classifier.classify(prompt)
            
            # Solve
            answer = solve(prompt, category)
            
            # Populate results for all matching tasks
            for t in group:
                tid = t.get("task_id", "")
                if tid:
                    results[tid] = answer
                    
            # Atomic flush
            write_results(results, output_path)
            
    except Exception as e:
        log.error("Unhandled exception in processing loop: %s", e)
        traceback.print_exc()
    finally:
        # Final flush
        write_results(results, output_path)
        log.info("Pipeline processing completed.")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log.critical("Pipeline crashed during initialization: %s", e)
        traceback.print_exc()
        sys.exit(1)
    sys.exit(0)

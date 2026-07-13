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
import fallback
import perplexity
import local_llm_server
import llm_client
import evaluator
from evaluator_helpers.correctness_evaluator import check_self_correctness
from evaluator_helpers.summarization_reclassifier import reclassify_summarization
from evaluator_helpers.factual_reclassifier import reclassify_factual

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
FLUSH_MARGIN_S = 30         # 30 seconds before budget ends
START_TIME = time.monotonic()

def deadline_reached() -> bool:
    if config.RUNTIME_BUDGET_S <= 0:
        return False
    return time.monotonic() - START_TIME > config.RUNTIME_BUDGET_S - FLUSH_MARGIN_S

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

# Track local server status
local_server_running = False

def solve(prompt: str, category: str, task_id: str = None) -> str:
    t_start = time.monotonic()
    try:
        return _solve_internal(prompt, category, task_id)
    finally:
        t_duration = time.monotonic() - t_start
        log.info("Total processing time for task_id='%s' from start to finish: %.3f seconds.", task_id or "unknown", t_duration)

def _solve_internal(prompt: str, category: str, task_id: str = None) -> str:
    """
    Route task through the appropriate pipeline:
    1. Try local LLM (if local_server_running is True and server process is alive).
    2. If local LLM fails/crashes, or is offline:
       - Use the modular fallback mechanism defined in the fallback package.
    """
    global local_server_running
    
    if not local_server_running:
        if local_llm_server.is_server_healthy():
            log.info("Local llama-server detected as healthy/online. Setting local_server_running = True.")
            local_server_running = True

    # Re-evaluate text summarization if local server is running
    if category == "text summarization" and local_server_running:
        if local_llm_server._process is not None and local_llm_server._process.poll() is not None:
            log.error("Detected local llama-server has exited mid-way. Marking local server as offline.")
            local_server_running = False
            local_llm_server.trigger_background_restart()
        else:
            category = reclassify_summarization(prompt)
            
    # Re-evaluate factual information if local server is running
    elif category == "factual information" and local_server_running:
        if local_llm_server._process is not None and local_llm_server._process.poll() is not None:
            log.error("Detected local llama-server has exited mid-way. Marking local server as offline.")
            local_server_running = False
            local_llm_server.trigger_background_restart()
        else:
            category = reclassify_factual(prompt)

    log.info("Processing task: category='%s'", category)
    
    sys_prompt = prompts_config.SYSTEM_PROMPTS.get(category, "")
    params = prompts_config.PARAMETERS.get(category, {})
    max_tokens = params.get("max_token", 150)
    temperature = params.get("temperature", 0.0)
    reasoning_effort = params.get("reasoning_effort", "none")
    
    messages = []
    if sys_prompt:
        messages.append({"role": "system", "content": sys_prompt})
    messages.append({"role": "user", "content": prompt})

    local_failed = False
    local_answer = ""
    
    # 2. Local LLM Attempt (gemma-4-e2b)
    if local_server_running:
        # Check if the process exited prematurely
        if local_llm_server._process is not None and local_llm_server._process.poll() is not None:
            log.error("Detected local llama-server has exited mid-way. Marking local server as offline.")
            local_server_running = False
            local_failed = True
            local_llm_server.trigger_background_restart()
        else:
            try:
                log.info("Calling local LLM...")
                if sys_prompt:
                    log.info("Local LLM Input - System Prompt: '%s' | User Prompt: '%s'", sys_prompt, prompt)
                else:
                    log.info("Local LLM Input - User Prompt: '%s'", prompt)
                    
                t_start = time.monotonic()
                local_resp = llm_client.chat_local(
                    model=config.LOCAL_MODEL_PATH,
                    messages=messages,
                    max_tokens=None,
                    temperature=None
                )
                t_duration = time.monotonic() - t_start
                log.info("Received response from local LLM server for task_id='%s' in %.3f seconds.", task_id or "unknown", t_duration)
                
                choices = local_resp.get("choices", [])
                if choices:
                    local_answer = choices[0]["message"]["content"].strip()
                    local_answer = evaluator.sanitize_unprintable(local_answer)
                    log.info("Local LLM Full Output Response: '%s'", local_answer)
                    
                    if evaluator.is_gibberish(local_answer):
                        log.warning("Local LLM response is detected as gibberish.")
                        local_failed = True
                    else:
                        # Check evaluator format check
                        passed, corrected_ans = evaluator.evaluate_and_correct(category, prompt, local_answer)
                        if passed:
                            log.info("Local LLM answer successfully passed evaluator gate.")
                            if config.USE_CORRECTNESS_JUDGE and category in ("logical/deductive reasoning", "mathematical reasoning"):
                                log.info("Performing self-correctness check for logical/mathematical task...")
                                is_correct = check_self_correctness(prompt, corrected_ans)
                                if is_correct:
                                    log.info("Local LLM judged its own response as correct. Returning.")
                                    return corrected_ans
                                else:
                                    log.warning("Local LLM judged its own response as incorrect. Routing to external model %s", config.EXTERNAL_MODEL_REASONING)
                                    return fallback.call_external_with_retry(
                                        category=category,
                                        prompt=prompt,
                                        messages=messages,
                                        max_tokens=max_tokens,
                                        temperature=temperature,
                                        reasoning_effort=reasoning_effort,
                                        model_override=config.EXTERNAL_MODEL_REASONING
                                    )
                            else:
                                return corrected_ans
                        elif evaluator.needs_answer_prefix(category, local_answer):
                            modified_answer = "Answer: " + local_answer
                            log.info("Local LLM evaluator failed due to missing 'Answer:'. Prepending 'Answer: ' and checking again.")
                            passed, corrected_mod_ans = evaluator.evaluate_and_correct(category, prompt, modified_answer)
                            if passed:
                                log.info("Modified local LLM answer successfully passed evaluator gate.")
                                if config.USE_CORRECTNESS_JUDGE and category in ("logical/deductive reasoning", "mathematical reasoning"):
                                    log.info("Performing self-correctness check for logical/mathematical task (modified answer)...")
                                    is_correct = check_self_correctness(prompt, corrected_mod_ans)
                                    if is_correct:
                                        log.info("Local LLM judged its modified response as correct. Returning.")
                                        return corrected_mod_ans
                                    else:
                                        log.warning("Local LLM judged its modified response as incorrect. Routing to external model %s", config.EXTERNAL_MODEL_REASONING)
                                        return fallback.call_external_with_retry(
                                            category=category,
                                            prompt=prompt,
                                            messages=messages,
                                            max_tokens=max_tokens,
                                            temperature=temperature,
                                            reasoning_effort=reasoning_effort,
                                            model_override=config.EXTERNAL_MODEL_REASONING
                                        )
                                else:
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
            except llm_client.StreamingTimeoutError as e:
                log.warning("Local LLM call timed out during streaming: %s. Escalating directly to external API without marking server offline.", e)
                local_failed = True
            except Exception as e:
                log.error("Local LLM call failed with error: %s", e)
                # Check if this was a connection error or if the process crashed
                # Do NOT set local_server_running to False if it is an HTTP error (e.g. status code response received)
                is_http_error = "HTTPError" in str(e)
                process_exited = (local_llm_server._process is not None and local_llm_server._process.poll() is not None)
                if process_exited or (not is_http_error):
                    log.error("Local llama-server process is dead or connection was refused/timed out. Marking local server as offline.")
                    local_server_running = False
                    local_llm_server.trigger_background_restart()
                local_failed = True
    else:
        log.info("Local LLM is offline. Bypassing local attempt.")
        local_failed = True
        
    # 3. Fallback / Escalation path
    if local_failed:
        return fallback.handle_fallback(
            category=category,
            prompt=prompt,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            reasoning_effort=reasoning_effort
        )

def main():
    global local_server_running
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
    
    # 3. Start local llama-server
    try:
        log.info("Initializing local llama-server...")
        local_llm_server.start_server(timeout=90)
        local_server_running = True
    except Exception as e:
        log.error("Local llama-server failed to start or crashed on startup: %s. Continuing with external LLM fallback routing.", e)
        local_server_running = False
    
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
            answer = solve(prompt, category, task_id=task_id)
            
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

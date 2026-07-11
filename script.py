import json
import logging
import sys
import os
os.environ["GGML_DETERMINISTIC"] = "1"

# Add current directory to python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import config
import local_llm_server
from llm_client import chat_local

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s')
log = logging.getLogger("grader")

def load_tasks(filepath):
    if not os.path.exists(filepath):
        log.error("Input file %s not found.", filepath)
        sys.exit(1)
    with open(filepath, 'r') as f:
        return json.load(f)

def main():
    input_file = "./input/tasks.json"
    output_file = "./graded.json"
    
    log.info("Loading tasks from %s", input_file)
    tasks = load_tasks(input_file)
    
    log.info("Starting local llama-server...")
    try:
        local_llm_server.start_server()
        
        graded_results = []
        system_prompt = (
            "Grade whether the following task is 'simple' or 'hard' for a small language model running on a CPU"
            "to correctly answer. Respond with exactly one word: 'simple' or 'hard'. Do not explain."
        )
        
        for i, task in enumerate(tasks):
            task_id = task.get("task_id")
            prompt = task.get("prompt")
            log.info("Grading task %d/%d (%s)...", i+1, len(tasks), task_id)
            
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ]
            
            grades = []
            for attempt in range(1, 4):
                try:
                    resp = chat_local(
                        model=config.LOCAL_MODEL_PATH,
                        messages=messages,
                        max_tokens=10,
                        temperature=0.7
                    )
                    choices = resp.get("choices", [])
                    if choices:
                        content = choices[0]["message"]["content"].strip().lower()
                        # Clean punctuation or quotes
                        content = content.replace(".", "").replace('"', "").replace("'", "").strip()
                        if "hard" in content:
                            grade = "hard"
                        elif "simple" in content:
                            grade = "simple"
                        else:
                            log.warning("Unexpected output for %s attempt %d: '%s'. Defaulting to hard.", task_id, attempt, content)
                            grade = "hard"
                    else:
                        log.warning("No choices returned for %s attempt %d. Defaulting to hard.", task_id, attempt)
                        grade = "hard"
                except Exception as e:
                    log.error("Failed to grade task %s attempt %d: %s", task_id, attempt, e)
                    grade = "hard"
                grades.append(grade)
                
            graded_results.append({
                "task_id": task_id,
                "prompt": prompt,
                "grade1": grades[0],
                "grade2": grades[1],
                "grade3": grades[2]
            })
            log.info("Task: %s | Grades: %s, %s, %s", task_id, grades[0], grades[1], grades[2])
            
        log.info("Writing graded results to %s", output_file)
        with open(output_file, 'w') as f:
            json.dump(graded_results, f, indent=2)
            
    finally:
        log.info("Stopping local llama-server...")
        local_llm_server._cleanup()
        log.info("Done.")

if __name__ == "__main__":
    main()

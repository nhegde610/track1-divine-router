"""
Build a routing test dataset from eval_dataset_1000.csv.

Emits test_dataset.json: a list of {task_id, prompt, expected_category} where
expected_category is the CSV's task_type mapped onto the router's category
vocabulary. Used by validate_routing.py to measure routing accuracy offline
(no API calls).
"""

import csv
import json

CSV_PATH = "eval_dataset_1000.csv"
OUT_PATH = "test_dataset.json"

# CSV task_type -> router category (see CATEGORY_MODEL / SIGNALS in main.py)
TASK_TYPE_TO_CATEGORY = {
    "code_generation": "codegen",
    "code_debugging": "debug",
    "entity_extraction": "ner",
    "factual_information": "factual",
    "text_summarization": "summarize",
    "sentiment_analysis": "sentiment",
    "mathematical_reasoning": "math",
    "logical_reasoning": "logic",
}


def main():
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    dataset = []
    for i, r in enumerate(rows):
        tt = r["task_type"]
        if tt not in TASK_TYPE_TO_CATEGORY:
            raise ValueError(f"unmapped task_type: {tt!r}")
        dataset.append({
            "task_id": f"eval-{i:04d}",
            "prompt": r["input"],
            "expected_category": TASK_TYPE_TO_CATEGORY[tt],
        })

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)
    print(f"wrote {len(dataset)} rows -> {OUT_PATH}")


if __name__ == "__main__":
    main()

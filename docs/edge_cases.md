# Edge Case Analysis & Architectural Decisions

This document analyzes how the AI Agent Router handles various edge case scenarios and documents the intentional design decisions of the system.

---

## 1. Handled Edge Cases & Intentional Decisions

### File System & Paths
- **Missing Mount Directories**: In dockerized environments, mounted volumes like `/input` or `/output` may fail to load. The function `get_input_output_paths()` in `main.py` verifies the existence of `/input/tasks.json` and attempts to create the parent directory of `/output/results.json`. If this fails, it recovers by falling back to `./input/tasks.json` and `./output/results.json`.
- **Atomic File Writing**: If the process crashes or is killed midway through writing, a standard write could leave `results.json` corrupted or empty. `main.py` writes output to `results.json.tmp` first, then uses `os.replace` to atomically rename it, ensuring no data loss.
- **Pre-seeding Output**: Before entering the processing loop, the orchestrator writes an output file populated with empty strings for all task IDs. This ensures that even if the pipeline crashes early, an output file exists.

### Task Execution & Optimization
- **Task Deduplication**: The input may contain identical prompts with different task IDs. The loop in `main.py` groups tasks sharing the same prompt, issues a single LLM request, and maps the output back to all associated task IDs.
- **Runtime Budget Tracking**: The container execution has a 9-minute limit. `main.py` tracks the execution time and breaks the processing loop 30 seconds before the deadline, allowing a clean shutdown and final write of all accumulated results.
- **Graceful Subprocess Termination**: A background server process could easily become a zombie process on crash. An `atexit` hook in `local_llm_server.py` registers the `_cleanup` function, which terminates and, if necessary, kills the `./llama-server` process on program exit.
- **Assumed Task IDs**: The codebase assumes task IDs are always present on tasks since they are populated and validated externally before being passed to the pipeline.

### Model Integration & Formatting
- **Local Reasoning Enabled**: The local model (`gemma-4-e2b`) runs with reasoning enabled and a full reasoning budget (`--reasoning-budget 2048` and `--reasoning on`). This is an intentional design choice to maximize output accuracy.
- **Sentiment Classification Prompting**: The system prompt for Sentiment Classification in `prompts_config.py` is left blank (`""`) by design. The actual prompt provides all necessary classification instructions, so no additional system prompt is needed.
- **Incomplete / Cut-off Local LLM Outputs**: If the local LLM runs out of tokens or cuts off inside a thinking block, `gemma_parser.py` parses the unclosed tags (e.g., missing `</thought>` or `<channel|>`) and retrieves the partial reasoning content. If the final answer content is empty, it copies the reasoning content into it to avoid returning blank results.
- **NER Label Variations & Typos**: The NER evaluator `_eval_ner_and_correct` automatically resolves:
  - **Label Variations**: Maps headers like `Person Name`, `Org`, `Loc`, and `Date` to their standard outputs (`person`, `organization`, `location`, `date`).
  - **Capitalization & Typos**: Uses a fuzzy sequence matcher (`find_closest_match`) to locate the closest substring in the original prompt and replace the output with it, fixing casing mistakes and minor spelling errors.
  - **Formatting**: Strips markdown bold indicators (e.g. `**Siemens**` -> `Siemens`) to ensure substring checks succeed.
- **External API Call Timeout & Retries**: External API requests in `llm_client.py` use a **2-minute (120-second) timeout**. If a request fails, the client waits for **exactly 10 seconds** before attempting a retry (for up to 3 attempts).
- **Math Validation Multi-digit & Float Parsing**: The math validator (`math_evaluator.py`) extracts the target sentence and checks for numeric values. If multiple numbers are present (e.g., in calculation steps), it avoids false validation failures by attempting to extract the number directly following an `Answer:` or `answer:` prefix, or falling back to the last number in the sentence. It correctly handles negative values and floating-point floats.
- **Algorithmic Fallbacks**:
  - **NLTK Auto-download**: The TextRank summarizer automatically downloads tokenizer corpora if they are missing locally.
  - **VADER Sentiment Load**: Gracefully disables local VADER sentiment analysis on loading failure instead of crashing the process.

---

## 2. Intentional Bypasses

- **Bypassed Perplexity Fallback**: We intentionally bypass the logprob perplexity escalation pathway because local model perplexity scores did not correlate well with output answer quality.
- **TextRank Summarization Fallback**: If the local LLM fails to summarize the text within constraints, the pipeline uses TextRank. If TextRank also fails, the pipeline escalates to Fireworks. This escalation chain is expected behavior.

---

## 3. Unhandled Edge Cases & Limitations

### NER Normalization Rejection
- **The Limitation**: Normalizations (e.g. extracting "Google LLC" when the prompt only contains "Google") are rejected. This is intentional to ensure exact extraction accuracy.

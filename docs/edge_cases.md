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
- **NER Label Variations, Typos, & Normalizations**: The NER evaluator `_eval_ner_and_correct` automatically resolves:
  - **Label Variations**: Maps headers like `Person Name`, `Org`, `Loc`, and `Date` to their standard outputs (`person`, `organization`, `location`, `date`).
  - **Capitalization, Spelling, & Typos**: Uses a fuzzy sequence matcher (`find_closest_match`) to locate the closest substring in the original prompt and replace the output with it, fixing casing mistakes and minor spelling errors (e.g., `"timothy cook"` $\rightarrow$ `"Tim Cook"`).
  - **Normalizations (Word-Dropping)**: Identifies candidate anchor words using a fuzzy match threshold ($\ge 0.7$) to tolerate typos within normalizations, then drops extra prepended or appended words that do not match the prompt (e.g. correcting `"Google LLC"`, `"Google Corporation"`, `"The Google"`, or `"The gogle"` to `"Google"`) while retaining correct adjacent prompt words.
  - **Formatting**: Strips markdown bold indicators (e.g. `**Siemens**` -> `Siemens`) to ensure substring checks succeed.
- **External API Call Timeout & Retries**: External API requests in `llm_client.py` use a **2-minute (120-second) timeout**. If a request fails, the client waits for **exactly 10 seconds** before attempting a retry (for up to 3 attempts). If a 400 or 422 error code occurs, the client automatically strips the `reasoning_effort` parameter and retries the request immediately.
- **Math Validation Multi-digit & Float Parsing**: The math validator (`math_evaluator.py`) extracts the target sentence and checks for numeric values. If multiple numbers are present (e.g., in calculation steps), it avoids false validation failures by attempting to extract the number directly following an `Answer:` or `answer:` prefix, or falling back to the last number in the sentence. It correctly handles negative values and floating-point floats.

### New Degradation & Sanitization Protections
- **Control Character Sanitization**: Replaces non-printable control characters and unicode replacement tokens (`\ufffd`) with spaces. This prevents system parser errors on downstream consumers.
- **Gibberish Detection Heuristics**: If the local or external model gets stuck in repetition loops (e.g., repeating the same word, 2-word phrase, or 3-word phrase multiple times, or repeating characters like `......`), it is immediately caught by `evaluator.is_gibberish()` and rejected, routing the task to the fallback pipeline. It also detects vowel-less consonant gibberish while exempting valid Base64 payloads.
- **Tree-sitter Syntax Parsing**: Fenced code blocks in languages other than Python (e.g. JavaScript, C++, SQL) are parsed using tree-sitter. If the code block contains syntax errors (like mismatched brackets or incomplete blocks), it is rejected. If no tree-sitter parser is available, it is accepted by default to avoid blocking valid responses.

### Algorithmic Fallbacks & Escalation Packages
- **Refactored Fallback Modules**: Extracted TextRank and TextBlob fallbacks into a modular `fallback` package.
- **TextRank NLTK Auto-download**: The TextRank summarizer automatically downloads tokenizer corpora if they are missing locally.
- **Local Fallback Evaluator Gate**: Local fallbacks (TextRank and TextBlob) outputs are passed through the evaluator. If they do not satisfy the category constraints, the router escalates to the external Fireworks API.
- **External Escalation Retry Loop**: Escalating to Fireworks triggers a 2-attempt loop in `local_llm_fallback.py`. If both attempts fail, the router returns an empty string `""` as a last resort instead of throwing an unhandled exception.
- **External Model Selection**: Maps categories to specific Fireworks endpoints:
  - `gemma-4-31b-it-nvfp4` for factual, ner, summarization, and sentiment classification.
  - `kimi-k2p7-code` for code generation and debugging.
  - `gemma-4-31b-it` for logic and math.

---

## 2. Intentional Bypasses

- **Bypassed Perplexity Fallback**: We intentionally bypass the logprob perplexity escalation pathway because local model perplexity scores did not correlate well with output answer quality.
- **TextRank Summarization Fallback**: If the local LLM fails to summarize the text within constraints, the pipeline uses TextRank. If TextRank also fails, the pipeline escalates to Fireworks. This escalation chain is expected behavior.



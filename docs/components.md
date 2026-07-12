# Codebase Components Reference

This document provides a detailed technical reference for all active modules in the AI Agent Router codebase. Dead or redundant files (such as `vader_sentiment.py` and `requirement.txt`) are excluded from this detailed breakdown.

---

## 1. Orchestration & Core

### [main.py](file:///home/dell/test/track1/main.py)
The central entry point of the pipeline. It coordinates configuration loading, subprocess setup, input tasks preparation, deduplication, error handling, budget tracking, and atomic result flushing.
- **Key Functions**:
  - `main()`: Sets up logging and file paths, seeds output results, starts the local server, manages the deduplicated loop, and coordinates clean shutdowns.
  - `solve(prompt: str, category: str) -> str`: Orchestrates the execution of a single task. First tries local LLM completion, runs control-character sanitization, performs a gibberish check, validates and resolves formatting/typos via `evaluator.evaluate_and_correct` (prepending "Answer: " as a prefix correction if needed), and falls back to `fallback.handle_fallback` if the local attempt fail.
  - `get_input_output_paths() -> (str, str)`: Resolves input/output file locations with fallback backups if expected directory mounts are missing.
  - `write_results(results: dict, output_path: str)`: Formats and serializes results atomically using temporary file renaming.
  - `deadline_reached() -> bool`: Returns `True` if the elapsed time is within 30 seconds of the 9-minute Docker timeout.

### [config.py](file:///home/dell/test/track1/config.py)
Stores global environment variables, model identifiers, API keys, URLs, and file paths.
- **Key Configurations**:
  - `LOCAL_MODEL_PATH`: Location of the local GGUF model weights file (default: `gemma-4-e2b-it.Q4_K_M.gguf`).
  - `LOCAL_LLM_URL`: API root for the local llama-server (default: `http://127.0.0.1:8080/v1`).
  - `FIREWORKS_API_KEY` & `FIREWORKS_BASE_URL`: Authentication details for Fireworks API.
  - `EXTERNAL_MODEL_CODE`: External model name for coding categories (`accounts/fireworks/models/kimi-k2p7-code`).
  - `EXTERNAL_MODEL_REASONING`: External model name for reasoning/factual categories (`accounts/fireworks/models/gemma-4-31b-it`).
  - `HIGH_PERPLEXITY_THRESHOLD`: Logprob perplexity limit to trigger fallbacks (default: `15.0`).

### [prompts_config.py](file:///home/dell/test/track1/prompts_config.py)
Defines prompt structures, generation parameter profiles, and local server startup options.
- **Key Configurations**:
  - `SYSTEM_PROMPTS`: Dict containing strict system instructions for each of the 8 task categories.
  - `PARAMETERS`: Dict containing category-specific LLM parameters (`max_token`, `temperature`, `reasoning_effort`).
  - `LLAMA_SERVER_FLAGS`: Dict mapping CLI flags used to spawn the background `llama-server` process (runs with reasoning budget `2048` and reasoning `on`).
  - `LOCAL_COMPLETION_URL`: Formatted endpoint pointing directly to the `/completion` handler of the local server.

---

## 2. Classification & Routing

### [classifier.py](file:///home/dell/test/track1/classifier.py)
A regex-based heuristic router that categorizes user prompts into one of the 8 target categories.
- **Key Functions**:
  - `classify(prompt: str) -> str`: Runs the input string against a series of ordered regex heuristics:
    1. **Code Generation**: Matches instructions requesting code creation.
    2. **Code Debugging/Generation**: Matches markdown triple backticks. If "buggy" terms are present, routes to `code debugging`, else `code generation`.
    3. **Text Summarization**: Matches summarization keywords OR matches long passages (>= 5 sentences) without instructional verbs at the beginning.
    4. **Keyword Matches**: Loops through compiled regex rules for `named entity recognition`, `Sentiment Classification`, `logical/deductive reasoning`, and `mathematical reasoning`.
    5. **Code Smell**: Matches loose programming keywords (e.g., `def `, `class `).
    6. **Fallback**: Returns `factual information` if no rule matches.

---

## 3. Output Validation & Evaluation Helpers

### [evaluator.py](file:///home/dell/test/track1/evaluator.py)
Acts as the central proxy for output checks and sanitizations. It runs pre-checks (sanitizing control characters and checking for gibberish) before delegating validation/correction requests to category-specific helper modules.
- **Key Functions**:
  - `evaluate_and_correct(category: str, prompt: str, answer: str) -> (bool, str)`: Central coordinator. Pre-checks for emptiness and gibberish, routes checks to specific sub-evaluators, and returns status with potentially corrected outputs.
  - `evaluate(category: str, prompt: str, answer: str) -> bool`: Wrapper returning status.
  - `is_gibberish(answer: str) -> bool`: Checks if the output exhibits repetition loops or character patterns indicative of LLM degradation.
  - `sanitize_unprintable(answer: str) -> str`: Replaces unprintable control characters and unicode replacement characters (`\ufffd`) with spaces.
  - `needs_answer_prefix(category: str, answer: str) -> bool`: Identifies if a factual or logical answer is missing a required `"Answer:"` prefix.

### [gibberish_detector.py](file:///home/dell/test/track1/evaluator_helpers/gibberish_detector.py)
Implements robust heuristic tests to flag degraded or corrupt model outputs:
- **Consecutive Character Repetition**: Flags outputs with >8 identical consecutive characters (excluding spaces, dashes, etc.).
- **Consecutive Word Loops**: Identifies single words repeated 5+ times, or 2-word/3-word phrases repeated 4+ times.
- **Vowel-less Words Check**: Inspects long words (>=50 chars) lacking any vowels. Excludes valid Base64 tokens.
- **Alphanumeric Ratio Check**: Flags outputs of length >=15 containing <8% alphanumeric characters.

### [codegen_evaluator.py](file:///home/dell/test/track1/evaluator_helpers/codegen_evaluator.py)
Extracts and validates python code generation by parsing the final fenced code block and verifying syntax compilation. Uses Pygments/Tree-sitter to validate non-python code languages.

### [codedebug_evaluator.py](file:///home/dell/test/track1/evaluator_helpers/codedebug_evaluator.py)
Extracts and validates python code debugging by parsing the final fenced code block and verifying syntax compilation. Uses Pygments/Tree-sitter to validate non-python code languages.

### [ner_evaluator.py](file:///home/dell/test/track1/evaluator_helpers/ner_evaluator.py)
Parses named entity recognition outputs, maps label variations to canonical forms, strips markdown bold wrappers, and aligns entities to the closest substring match in the prompt using sliding-window SequenceMatching.

### [sentiment_evaluator.py](file:///home/dell/test/track1/evaluator_helpers/sentiment_evaluator.py)
Validates that sentiment analysis outputs contain positive, negative, or neutral terms.

### [summarization_evaluator.py](file:///home/dell/test/track1/evaluator_helpers/summarization_evaluator.py)
Checks that text summarizations comply with word limit constraints and single-sentence constraints.

### [math_evaluator.py](file:///home/dell/test/track1/evaluator_helpers/math_evaluator.py)
Validates mathematical reasoning outputs by ensuring that the final sentence contains exactly one number sequence (including negative values and floats).

### [logic_evaluator.py](file:///home/dell/test/track1/evaluator_helpers/logic_evaluator.py)
Validates logical reasoning by asserting the presence of `"Answer:"` or `"Answer："` and checking prefix state.

### [factual_evaluator.py](file:///home/dell/test/track1/evaluator_helpers/factual_evaluator.py)
Validates factual information by asserting the presence of `"Answer:"` and checking prefix state.

---

## 4. API Clients & Servers

### [llm_client.py](file:///home/dell/test/track1/llm_client.py)
Executes HTTP requests to the local server or the external API.
- **Key Functions**:
  - `chat_local(model, messages, max_tokens, temperature) -> dict`: Compiles chat messages into a raw Gemma 4 text format, queries `/completion` with logprobs request (`n_probs: 5`), parses thinking steps, and maps the response into an OpenAI-compatible dict.
  - `chat_external(model, messages, max_tokens, temperature, reasoning_effort) -> dict`: Sends a chat request to Fireworks with a **2-minute (120-second) timeout** and a **10-second retry delay** on failure.
  - `_post_request(url, headers, payload, timeout, max_retries, retry_delay) -> dict`: Internal urllib wrapper featuring a 3-attempt retry loop with custom or exponential backoff. Retries without `reasoning_effort` if a 400 or 422 error is encountered.

### [local_llm_server.py](file:///home/dell/test/track1/local_llm_server.py)
Starts and terminates the local `./llama-server` process in the background.
- **Key Functions**:
  - `start_server(timeout: int) -> bool`: Spawns the server binary with flags, redirects output, and polls the health endpoint (`/health`) up to the timeout. Raises an exception if the process crashes or fails to boot.
  - `_cleanup()`: Terminates or kills the spawned server process. Registered with `atexit`.

### [gemma_parser.py](file:///home/dell/test/track1/gemma_parser.py)
Handles specialized Gemma 4 formatting, response parsing, and OpenAI schema translation.
- **Key Functions**:
  - `format_gemma_4_prompt(messages: list, enable_thinking: bool) -> str`: Joins system, user, and assistant turns into Gemma 4 formatting.
  - `parse_gemma_4_output(raw_text: str) -> dict`: Parses model output using regex patterns. Extracts thinking sections bounded by `<|channel>thought`, `<|think|>`, or `<thought>` tags and separates them from the final answer. Handles unclosed tags for cut-off responses.
  - `map_completion_to_openai(completion_response: dict, parsed_output: dict) -> dict`: Transforms the local completion results, token probabilities (`completion_probabilities`), and usage details into a standard OpenAI ChatCompletion schema.

---

## 5. Fallback Routing & Algorithms

### [fallback](file:///home/dell/test/track1/fallback) (Package)
Centralizes the routing logic and local algorithmic implementations used when local LLM inference fails or fails to validate.
- **Modules**:
  - `fallback/local_llm_fallback.py`: The coordinator for all fallback paths. Coordinates category-specific fallbacks (TextRank / TextBlob) and manages escalation to the external Fireworks API using a 2-attempt retry loop (with a 5-second wait between attempts) before falling back to an empty string.
  - `fallback/sentiment_fallback.py`: Implements TextBlob sentiment polarity analysis.
  - `fallback/summarization_fallback.py`: Implements Sumy TextRank-based extractive summarization with sentence count target detection.

### [sentiment_analyzer.py](file:///home/dell/test/track1/sentiment_analyzer.py)
Legacy compatibility wrapper that imports and exposes `get_sentiment` from the `fallback` package.

### [text_summarizer.py](file:///home/dell/test/track1/text_summarizer.py)
Legacy compatibility wrapper that imports and exposes `summarize` from the `fallback` package.

---

## 6. Utilities & Helpers

### [perplexity.py](file:///home/dell/test/track1/perplexity.py)
Calculates token perplexity using the logprobs returned from the local model.
- **Key Functions**:
  - `calculate_perplexity(response_data: dict) -> float`: Computes the exponential of the average negative logprobs. Tracks top-k entropy, low-confidence token occurrences (< 50% probability), and minimum token confidence. 
  - *Note: This module is tested but is not integrated into the main router loop in `main.py`.*

### [script.py](file:///home/dell/test/track1/script.py)
A standalone CLI utility used to grade tasks as "simple" or "hard" based on multiple attempts from the local LLM.
- **Key Functions**:
  - `main()`: Reads tasks, starts the local model, evaluates prompt complexity across 3 runs, writes outputs to `graded.json`, and shuts down.

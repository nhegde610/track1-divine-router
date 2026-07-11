# Implementation Plan - AI Agent Router with Local & External LLMs (Revised)

We are building a decoupled, modular router for an AI agent that routes prompts to either a local LLM running in-container (using llama.cpp) or external LLMs (on Fireworks API) based on the task classification and evaluation.

## User Feedback Incorporated

> [!IMPORTANT]
> - **Perplexity Logging**: Only calculated and logged for **local LLM** calls.
> - **Parameters**: 
>   - Fireworks Kimi (`kimi-k2p7-code`): `reasoning_effort="none"` to disable reasoning.
>   - Local llama.cpp (`gemma-4-e2b`): `--reasoning-budget 0` at startup to control/disable reasoning.
> - **High Perplexity Fallback**: If local LLM perplexity is high (e.g. > 15.0), fallback to the external model `gemma-4-31b-it`.
> - **Factual Information**: Checks if the answer *contains* `"Answer:"` instead of only starting with it.
> - **Mathematical Reasoning**: Check the last sentence of the answer for digits. If the last sentence has no digits, check the second-to-last sentence. If still not present or doesn't have exactly 1 number sequence (e.g. just a single number like 25), fallback to the external model `gemma-4-31b-it`.
> - **Client Decoupling**: Separate, isolated functions for local llama.cpp (`chat_local`) and external Fireworks (`chat_external`) calls.
> - **Docker & Builds**: Build configuration for Docker will be written but not executed.
> - **Local Installation**: We will install/compile `llama.cpp` locally in the workspace `.venv` or folder so we can test the local model.
> - **Decoupled Interfaces**: Modules designed as clean "input in, output out" functions with verbose logging.

## Proposed Module Structure

All files will be created in `/home/dell/test/track1`:

### 1. [config.py](file:///home/dell/test/track1/config.py)
Configuration definitions:
- `LOCAL_MODEL_PATH = "gemma-4-e2b-it.Q4_K_M.gguf"`
- `LOCAL_LLM_URL = "http://127.0.0.1:8080/v1"`
- `INPUT_PATH = "/input/tasks.json"`
- `OUTPUT_PATH = "/output/results.json"`
- `BACKUP_INPUT_PATH = "./input/tasks.json"`
- `BACKUP_OUTPUT_PATH = "./output/results.json"`
- `EXTERNAL_MODEL_CODE = "kimi-k2p7-code"`
- `EXTERNAL_MODEL_REASONING = "gemma-4-31b-it"`
- `HIGH_PERPLEXITY_THRESHOLD = 15.0`
- Reads `FIREWORKS_BASE_URL` and `FIREWORKS_API_KEY` from environment variables.

### 2. [prompts_config.py](file:///home/dell/test/track1/prompts_config.py)
System prompts and parameters for each category.
- `SYSTEM_PROMPTS = { ... }`
- `PARAMETERS = { ... }` (includes `max_token`, `temperature`, `reasoning_effort` / `thinking_budget_tokens`).

### 3. [classifier.py](file:///home/dell/test/track1/classifier.py)
Classifies a prompt using regex rules into one of the 8 exact categories.

### 4. [vader_sentiment.py](file:///home/dell/test/track1/vader_sentiment.py)
VADER sentiment analysis helper.

### 5. [sentiment_analyzer.py](file:///home/dell/test/track1/sentiment_analyzer.py)
TextBlob sentiment analyzer mapping text to `positive`, `negative`, or `neutral`.

### 6. [text_summarizer.py](file:///home/dell/test/track1/text_summarizer.py)
Extractive TextRank summarizer using `sumy` library.

### 7. [perplexity.py](file:///home/dell/test/track1/perplexity.py)
Computes perplexity from local LLM response `logprobs`.

### 8. [local_llm_server.py](file:///home/dell/test/track1/local_llm_server.py)
Manages the background execution of local `llama-server`. Checks its `/health` and crashes if startup fails.

### 9. [llm_client.py](file:///home/dell/test/track1/llm_client.py)
Isolated functions:
- `chat_local(...)` -> retrieves completion and logprobs from llama.cpp.
- `chat_external(...)` -> retrieves completion from Fireworks.

### 10. [evaluator.py](file:///home/dell/test/track1/evaluator.py)
Validation and post-processing/fallbacks:
- Extracts Python code and compiles it (Pygments + compile).
- Validates factual formats.
- Performs math digit extraction check on last/second-to-last sentences.
- Validates/formats NER outputs (JSON checks).

### 11. [main.py](file:///home/dell/test/track1/main.py)
Coordinates startup, loads inputs from `/input/tasks.json` (or backup), processes each task via the pipeline, and writes to `/output/results.json` (or backup).

## Verification Plan

### Automated Tests
- Create `test_pipeline.py` to test classification, textblob, textrank, evaluation, and perplexity computation.
- Run `python test_pipeline.py` to verify offline functionality.
- Test the full system with the local `tasks.json` to verify that `results.json` is generated correctly.

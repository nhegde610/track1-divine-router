# Codebase Overview: AI Agent Router

This documentation provides a high-level overview of the **AI Agent Router** system. The router is designed as a decoupled, modular pipeline that balances performance, cost, and latency by dynamically routing prompts between a local, containerized large language model (running via `llama.cpp`'s `llama-server` API) and external, high-performance LLMs (hosted on the Fireworks API), with secondary fallbacks to lightweight, deterministic algorithms (TextRank and TextBlob).

---

## System Architecture

The router acts as a gatekeeper and coordinator. It loads tasks, classifies them into specific domain categories, attempts to solve them locally with a small, lightweight model, validates the output format, and escalates to external APIs only if local validation fails.

### High-Level Task Routing Flow

```mermaid
graph TD
    A[Start: Load Tasks] --> B[Deduplicate Prompts]
    B --> C[Iterate Prompt Groups]
    C --> D[Classify Prompt Category]
    
    %% Routing logic
    D --> E{Category?}
    
    %% Default execution path
    E -->|All Categories| F[Attempt Local LLM: chat_local]
    
    %% Local evaluation
    F --> G{Local Success & Passed Format Evaluator?}
    G -->|Yes| H[Save Result]
    
    %% If evaluator fails, try auto-prefix modification (factual/logic)
    G -->|No| I{Missing Prefix?}
    I -->|Yes| J[Prepend 'Answer:' & Re-Evaluate]
    J -->|Passed| H
    J -->|Failed| K[Mark Local as Failed]
    I -->|No| K
    
    %% Fallback paths
    K --> L{Category for Fallback?}
    L -->|text summarization| M[Fallback to TextRank Summarizer]
    L -->|Sentiment Classification| N[Fallback to TextBlob Analyzer]
    L -->|Other Categories| O[Escalate to Fireworks API: chat_external]
    
    %% Fallback evaluation
    M --> P{Passed Evaluator?}
    P -->|Yes| H
    P -->|No| O
    
    N --> Q{Passed Evaluator?}
    Q -->|Yes| H
    Q -->|No| O
    
    %% Final output and loop
    O --> R[Return External Answer]
    R --> H
    H --> S[Atomic Flush to Output JSON]
    S --> T{All Prompts Solved or Near Deadline?}
    T -->|No| C
    T -->|Yes| U[Stop: Graceful Shutdown & Cleanup]
```

### Component Interdependency Map

The main coordinator (`main.py`) acts as the central hub, invoking helper modules and external services.

```mermaid
graph TD
    main[main.py: Orchestrator] --> config[config.py: Global Configurations]
    main --> prompts[prompts_config.py: Model & System Parameters]
    main --> classifier[classifier.py: Category Router]
    main --> evaluator[evaluator.py: Output Format Validator]
    main --> local_server[local_llm_server.py: Background Subprocess Manager]
    main --> client[llm_client.py: API Request client]
    
    %% Fallback modules
    main --> sumy[text_summarizer.py: TextRank Summarizer]
    main --> blob[sentiment_analyzer.py: TextBlob Analyzer]
    
    %% Client internal imports
    client --> gemma[gemma_parser.py: Prompt Formatter & Output Parser]
```

---

## Detailed Execution Lifecycle

1. **Pipeline Initialization**: 
   - `main.py` parses command-line arguments (like `--debug` to enable verbose execution and log to `logs.txt`).
   - Resolves mounting file paths dynamically using defaults from `config.py` (with fallback backup paths if expected paths do not exist).
   - Starts tracking a **9-minute** runtime budget.

2. **Local Server Setup**:
   - `local_llm_server.py` checks for local model weights file (`gemma-4-e2b-it.Q4_K_M.gguf`).
   - Spawns the `./llama-server` binary in a separate background subprocess using flags configured in `prompts_config.py`.
   - Polls the server's `/health` endpoint to block the main thread until the model is fully loaded and ready to accept requests.
   - Registers a cleanup handler via `atexit` to terminate the server subprocess on pipeline exit.

3. **Data Loading & Seeding**:
   - Loads a JSON list of tasks from the input path.
   - Creates the output directory structures if they are missing.
   - Seeds the output file with blank answers for all identified task IDs to guarantee an output presence even in the case of early crashes.

4. **Task Deduplication**:
   - Compares user prompt contents and groups tasks sharing the identical prompt. This prevents issuing expensive redundant requests to local and external LLMs.

5. **Core Processing Loop**:
   - For each unique prompt group, the system check if the 9-minute deadline is approaching.
   - Classifies the prompt into one of the 8 distinct categories.
   - Attempts local resolution using the quantized model. The LLM response is processed through the evaluator.
   - If local resolution fails validation, it executes fallback algorithms (TextRank/TextBlob) or escalates to Fireworks APIs (Kimi for code, Gemma 4 31B for others).
   - Results are written back to all tasks in the deduplicated group.
   - Flushes results atomically (writing to a `.tmp` file and renaming it) to prevent corruption.

6. **Cleanup**:
   - Shuts down the background `llama-server` process gracefully and exits.

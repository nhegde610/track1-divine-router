# Codebase Overview: AI Agent Router

This documentation provides a high-level overview of the **AI Agent Router** system. The router is designed as a decoupled, modular pipeline that balances performance, cost, and latency by dynamically routing prompts between a local, containerized large language model (running via `llama.cpp`'s `llama-server` API) and external, high-performance LLMs (hosted on the Fireworks API), with secondary fallbacks to lightweight, deterministic algorithms (TextRank and TextBlob).

---

## System Architecture

The router acts as a gatekeeper and coordinator. It loads tasks, classifies them into specific domain categories, attempts to solve them locally with a small, lightweight model, validates the output format, checks for gibberish and unprintable characters, and escalates to local fallback algorithms or external API endpoints only if local validation fails.

### Comprehensive Codebase Flowchart

Below is a detailed flowchart mapping the entire codebase, covering every major control logic branch, fallback mechanism, validation check, retry loop, and cleanup subprocess:

```mermaid
flowchart TD
    %% Global Nodes & Setup
    Start(["Start: main()"]) --> ParseArgs["Parse CLI Arguments (--debug)"]
    ParseArgs --> ResolvePaths["Resolve Input/Output Paths<br>(get_input_output_paths())"]
    ResolvePaths --> LoadTasks["Load tasks.json from Input Path"]
    LoadTasks --> SeedResults["Seed output results.json with empty answers"]
    
    SeedResults --> StartServer["Start llama-server<br>(local_llm_server.start_server())"]
    StartServer --> CheckWeights{"Model weights exist at LOCAL_MODEL_PATH?"}
    CheckWeights -->|No| RaiseError["Raise FileNotFoundError & Crash"]
    CheckWeights -->|Yes| SpawnServer["Spawn ./llama-server subprocess (DEVNULL redirects)"]
    SpawnServer --> RegisterCleanup["Register atexit _cleanup() handler"]
    RegisterCleanup --> PollHealth{"Poll /health endpoint<br>(up to 90s timeout)"}
    PollHealth -->|Exited / Timeout| ServerFail["Log error, set local_server_running = False"]
    PollHealth -->|200 OK| ServerSuccess["Set local_server_running = True"]
    
    ServerFail --> GroupTasks["Deduplicate tasks into unique prompt groups"]
    ServerSuccess --> GroupTasks
    
    %% Processing Loop
    GroupTasks --> LoopStart{"For each prompt group..."}
    LoopStart --> CheckDeadline{"Deadline reached?<br>(within 30s of 9 mins budget)"}
    CheckDeadline -->|Yes| LoopBreak["Break loop / Stop processing"]
    CheckDeadline -->|No| ClassifyPrompt["Classify prompt using classifier.classify()"]
    
    ClassifyPrompt --> GetParams["Get category parameters<br>(max_token, temperature, reasoning_effort)"]
    GetParams --> RunSolve["Execute solve(prompt, category)"]
    
    %% Solve execution flow
    RunSolve --> CheckLocalServer{"local_server_running?"}
    CheckLocalServer -->|No| LocalFailed["local_failed = True"]
    CheckLocalServer -->|Yes| PollProcess{"Poll llama-server subprocess"}
    PollProcess -->|Dead| SetServerOffline["Set local_server_running = False, local_failed = True"]
    PollProcess -->|Alive| CallLocalLLM["Call llm_client.chat_local()"]
    
    CallLocalLLM --> FormatPrompt["Format prompt with gemma_parser.format_gemma_4_prompt()"]
    FormatPrompt --> PostLocal["Post raw prompt to local /completion endpoint"]
    PostLocal -->|HTTPError / Connection Error| HandleLocalError{"Is HTTPError?"}
    HandleLocalError -->|Yes| LocalFailed
    HandleLocalError -->|No (Connection Refused/Timeout)| SetOfflineError["Set local_server_running = False, local_failed = True"]
    
    PostLocal -->|Success| ParseOutput["Parse output with gemma_parser.parse_gemma_4_output()"]
    ParseOutput --> MapOpenAI["Map response to OpenAI schema via map_completion_to_openai()"]
    MapOpenAI --> Sanitize["Sanitize control characters via evaluator.sanitize_unprintable()"]
    
    Sanitize --> CheckGibberish{"Is response gibberish via evaluator.is_gibberish()?"}
    CheckGibberish -->|Yes| LocalFailed
    CheckGibberish -->|No| EvalGate{"Validate via evaluator.evaluate_and_correct()"}
    
    EvalGate -->|Pass| ReturnLocal["Return corrected local answer"]
    EvalGate -->|Fail| CheckPrefix{"Category needs 'Answer:' prefix?"}
    CheckPrefix -->|No| LocalFailed
    CheckPrefix -->|Yes| PrependPrefix["Prepend 'Answer: ' to response"]
    PrependPrefix --> EvalGate2{"Validate modified via evaluator.evaluate_and_correct()"}
    EvalGate2 -->|Pass| ReturnLocalMod["Return corrected modified answer"]
    EvalGate2 -->|Fail| LocalFailed
    
    %% Fallback execution flow
    LocalFailed --> HandleFallback["Call fallback.handle_fallback()"]
    HandleFallback --> FallbackCategory{"Category?"}
    
    FallbackCategory -->|text summarization| TextRankFallback["Call fallback.summarize() (Sumy TextRank)"]
    TextRankFallback --> EvalTextRank{"Validate via evaluator.evaluate_and_correct()"}
    EvalTextRank -->|Pass| ReturnTextRank["Return TextRank summary"]
    EvalTextRank -->|Fail| ExternalEscalation["Escalate to External LLM"]
    
    FallbackCategory -->|Sentiment Classification| TextBlobFallback["Call fallback.get_sentiment() (TextBlob)"]
    TextBlobFallback --> EvalTextBlob{"Validate via evaluator.evaluate_and_correct()"}
    EvalTextBlob -->|Pass| ReturnTextBlob["Return sentiment classification"]
    EvalTextBlob -->|Fail| ExternalEscalation
    
    FallbackCategory -->|Other Categories| ExternalEscalation
    
    %% External escalation details
    ExternalEscalation --> CallExtWithRetry["Call fallback.call_external_with_retry()"]
    CallExtWithRetry --> MapExtModel["Get external model name via get_external_model(category)"]
    
    MapExtModel --> ExtAttempt1["Call llm_client.chat_external() (Attempt 1/2)"]
    ExtAttempt1 -->|Success| CheckExt1{"Is response gibberish or empty?"}
    CheckExt1 -->|No| ReturnExt["Return external response"]
    CheckExt1 -->|Yes| ExtAttempt2["Wait 5s, Call chat_external() (Attempt 2/2)"]
    
    ExtAttempt1 -->|Fail / Exception| ExtAttempt2
    ExtAttempt2 -->|Success| CheckExt2{"Is response gibberish or empty?"}
    CheckExt2 -->|No| ReturnExt
    CheckExt2 -->|Yes/Fail| ReturnEmpty["Return empty string as final resort"]
    
    %% Post-solve updates and loop continuation
    ReturnLocal --> SaveAnswer["Populate answer for all tasks in the group"]
    ReturnLocalMod --> SaveAnswer
    ReturnTextRank --> SaveAnswer
    ReturnTextBlob --> SaveAnswer
    ReturnExt --> SaveAnswer
    ReturnEmpty --> SaveAnswer
    
    SaveAnswer --> AtomicFlush["Atomic flush: write to results.json.tmp and replace results.json"]
    AtomicFlush --> LoopStart
    
    %% Shutdown
    LoopBreak --> FinalWrite["Final flush results to output results.json"]
    FinalWrite --> Exiting["Exit main()"]
    Exiting --> TriggerAtexit["Trigger atexit _cleanup()"]
    TriggerAtexit --> TerminateLlama["Terminate & Kill ./llama-server background process"]
    TerminateLlama --> End(["End"])
```

### Component Interdependency Map

The orchestrator (`main.py`) acts as the central hub, invoking helper modules, the fallback routing system, output format evaluation gates, and external services.

```mermaid
graph TD
    main[main.py: Orchestrator] --> config[config.py: Global Configurations]
    main --> prompts[prompts_config.py: Model & System Parameters]
    main --> classifier[classifier.py: Category Router]
    main --> evaluator[evaluator.py: Output Format Validator]
    main --> local_server[local_llm_server.py: Background Subprocess Manager]
    main --> client[llm_client.py: API Request Client]
    main --> fallback[fallback: Fallback Package Manager]
    
    %% Fallback package details
    fallback --> fallback_local[fallback/local_llm_fallback.py: Local LLM Fallback Coordinator]
    fallback --> fallback_sent[fallback/sentiment_fallback.py: TextBlob Sentiment Fallback]
    fallback --> fallback_sum[fallback/summarization_fallback.py: Sumy TextRank Summarizer Fallback]
    
    %% Legacy files importing from fallback
    sentiment_analyzer[sentiment_analyzer.py: Legacy Wrapper] --> fallback
    text_summarizer[text_summarizer.py: Legacy Wrapper] --> fallback
    
    %% Evaluator package details
    evaluator --> gibberish[evaluator_helpers/gibberish_detector.py: Gibberish & Unprintable Sanitizer]
    evaluator --> sub_eval[evaluator_helpers/codedebug_evaluator.py, codegen_evaluator.py, ...: Category Specific Evaluators]
    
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
   - For each unique prompt group, the system checks if the 9-minute deadline is approaching.
   - Classifies the prompt into one of the 8 distinct categories.
   - Attempts local resolution using the quantized model. The LLM response is processed through the evaluator for control characters and gibberish, then passed to category-specific format checks.
   - If local resolution fails validation, it executes fallback algorithms (`fallback.handle_fallback` which runs TextRank/TextBlob) or escalates to Fireworks APIs (Kimi for code, Gemma 4 31B for others).
   - Results are written back to all tasks in the deduplicated group.
   - Flushes results atomically (writing to a `.tmp` file and renaming it) to prevent corruption.

6. **Cleanup**:
   - Shuts down the background `llama-server` process gracefully and exits.

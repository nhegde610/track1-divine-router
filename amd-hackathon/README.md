# amd-hackathon

Track 1 agent: reads `input/tasks.json`, routes each task to a category-tuned
model + prompt, runs calls concurrently against Fireworks, and writes
`output/results.json` atomically before exit. Token-frugal by design.

## Logic flow

```mermaid
flowchart TD
    START([main: resolve SMALL/MID/CODE/BIG from ALLOWED_MODELS]) --> LOAD[/Load input/tasks.json<br/>seed each task_id with ""/]
    LOAD --> FAN[Fan out solve per task<br/>Semaphore = CONCURRENCY 12]

    FAN --> SCORE[score_categories:<br/>weighted regex signals + structural boosts]
    SCORE --> RANK[Rank scores; take top & second]
    RANK --> DEC{Confident winner?}

    DEC -->|top == 0| FACT1[factual · MODEL_MID]
    DEC -->|top - second < 2| AMB{Code structure present?}
    DEC -->|clear winner| WIN[top_cat · CATEGORY_MODEL]

    AMB -->|yes| CODEM[debug if in top 2 else codegen · MODEL_CODE]
    AMB -->|no| FACT2[factual · MODEL_MID]

    FACT1 --> LOOP
    FACT2 --> LOOP
    CODEM --> LOOP
    WIN --> LOOP

    LOOP{Deadline reached?} -->|yes| GIVEUP([Abandon task, keep ""])
    LOOP -->|still time| API[client.chat.completions.create<br/>temperature=0, max_tokens, 90s]
    API --> OUT{Outcome}

    OUT -->|success| CLEAN[clean → store result<br/>NER re-validated as JSON]
    OUT -->|ValueError| ESC[Escalate model<br/>SMALL/MID → MID_HQ → BIG]
    OUT -->|Exception| BACK[Backoff sleep min 2^n, 8s]

    ESC --> LOOP
    BACK --> LOOP

    CLEAN --> WRITE[/Atomic write output/results.json<br/>.tmp → validate → os.replace/]
```

### Model routing

| Category | Model |
|---|---|
| ner, sentiment, summarize | `MODEL_SMALL` |
| factual, math, logic | `MODEL_MID` |
| debug, codegen | `MODEL_CODE` |

`MODEL_BIG` is reserved for emergency escalation on invalid structured output.

## Run

```bash
python main.py
```

Requires `FIREWORKS_API_KEY`, `FIREWORKS_BASE_URL`, and `ALLOWED_MODELS`
(comma-separated model IDs) in the environment.

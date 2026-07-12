# 🧠 AI Router (Divine Router)

A robust, hybrid AI routing engine designed for efficient, fault-tolerant execution under strict runtime constraints. The system combines a local offline Large Language Model (LLM) with category-specific local fallbacks and external API escalation paths to guarantee high-quality answers while adhering to a 9-minute runtime budget.

---

## 🏗️ System Architecture

The router processes tasks sequentially, dynamically classifying prompt categories and applying a multi-tiered execution-validation lifecycle.

```mermaid
graph TD
    A[Start Pipeline] --> B[Load tasks.json]
    B --> C[Start Local llama-server]
    C --> D[Deduplicate Prompts]
    D --> E[For each Prompt Group...]
    E --> F[Classify Category]
    F --> G{Local Server Healthy?}
    G -- Yes --> H[Inference via Local LLM]
    H --> I{Pass Evaluator Gate?}
    I -- Yes --> J[Save Answer & Write Results]
    I -- No --> K[Gibberish/Format Failure]
    G -- No --> K
    K --> L{Category Fallback Available?}
    L -- Yes --> M[Execute Local Fallback LSA / TextBlob]
    M --> N{Pass Evaluator?}
    N -- Yes --> J
    N -- No --> O[Escalate to External LLM Fireworks]
    L -- No --> O
    O --> P{Success on Attempt 1 or 2?}
    P -- Yes --> J
    P -- No --> Q[Default to Empty String]
    Q --> J
    J --> R{Runtime Budget Exhausted?}
    R -- No --> E
    R -- Yes --> S[Final Flush & Exit]
```

---

## 🎥 Visual Assets & Documentation

To assist with onboarding and system understanding, the repository contains the following technical documentation assets:
- **[Codebase Flow Animation (codebase_flow.mp4)](codebase_flow.mp4)**: An animated lifecycle video showing how tasks flow through the classifier, the local GGUF server, validation gates, and external fallbacks/escalations.
- **[Codebase Technical Specification (codebase_overview.pdf)](codebase_overview.pdf)**: A high-fidelity PDF report detailing the router's architecture, design tradeoffs, execution budget constraints, and evaluation logic.

---

## ✨ Key Features

- **Offline-First local Inference:** Spawns a background `llama-server` process running a quantized model (`gemma-4-e2b-it.Q4_K_M.gguf`) with custom parameters and templating logic.
- **OpenAI-Compatible Local wrapper:** Features a dedicated parser (`gemma_parser.py`) supporting Gemma 4's native `<|think|>` channel and mapping its custom `completion_probabilities` logprobs format into standard OpenAI structures.
- **Heuristic Classifier:** Scans user prompts via regex rules to categorize them into one of 8 distinct task categories.
- **Tiered Evaluator Gate:** Automatically validates outputs with specific validators (e.g., AST/syntax compilation checking for Python/JS/C++ code, fuzzy normalization & anchoring for NER, prefix enforcing for factual/logical answers, and sentence/word-count constraint checking for text summaries).
- **Gibberish Detector:** Filters out degenerate LLM outputs (e.g., repetition loops, invalid base64, character spam, or vowel-less tokens) prior to evaluation.
- **Local Fallbacks:** Under offline or failure states, the router attempts fully local fallbacks:
  - **Sentiment Classification:** Handled locally via `TextBlob`.
  - **Text Summarization:** Handled locally via Latent Semantic Analysis (LSA) using `sumy` and `nltk`.
- **Fireworks AI Escalation:** Tasks failing local steps are escalated to external models (`kimi-k2p7-code` or `gemma-4-31b-it`) using exponential backoffs and retry mechanisms.
- **Atomic Writes & Budget Guard:** Flushes outputs atomically using temporary files to prevent corruption. Stops execution and exits gracefully 30 seconds before the 9-minute hard deadline.

---

## 📁 Repository Structure

```text
├── Dockerfile                  # Production container recipe compiling llama.cpp & dependencies
├── classifier.py               # Rule-based prompt classifier (8 categories)
├── config.py                   # System configuration & environment resolver
├── prompts_config.py           # Configuration of system prompts, parameters, and server flags
├── main.py                     # Main router engine and processing loop
├── local_llm_server.py         # Subprocess manager for background llama-server lifecycle
├── llm_client.py               # Local and external HTTP post helpers (urllib only)
├── gemma_parser.py             # Prompt formatting and thinking-channel output parser
├── perplexity.py               # Computes model perplexity & entropy from logprobs
├── evaluator.py                # Router gate entry point
├── evaluator_helpers/          # Individual category validation logic
│   ├── codegen_evaluator.py    # Code AST syntax compiler checks
│   ├── codedebug_evaluator.py  # Bug-fix compiler checks
│   ├── ner_evaluator.py        # Entity normalization and typo-tolerant string anchors
│   ├── sentiment_evaluator.py  # Sentiment output checking
│   ├── summarization_evaluator.py # Summary sentence/word length validation
│   ├── math_evaluator.py       # Final numeric sequence extraction & formatting
│   ├── logic_evaluator.py      # Logical answer format validation
│   ├── factual_evaluator.py    # Factual answer prefix checks
│   └── gibberish_detector.py   # Pattern rules matching repetition/spam
├── fallback/                   # Zero-network dependency fallback procedures
│   ├── local_llm_fallback.py   # Fallback coordinator & external escalator
│   ├── sentiment_fallback.py   # Sentiment classification via TextBlob
│   └── summarization_fallback.py # Text summarization via Sumy's LSA Summarizer
├── requirements.txt            # System dependencies
├── test_pipeline.py            # Comprehensive pytest suite
├── codebase_flow.mp4           # Animated video demonstrating codebase routing flow
└── codebase_overview.pdf       # Technical documentation and system architecture specification PDF
```

---

## ⚙️ Configuration & Environment Variables

Configure the system behavior by defining these variables in your shell environment or container runner:

| Variable | Description | Default |
|----------|-------------|---------|
| `LOCAL_MODEL_PATH` | Path to the quantized GGUF weights. | `gemma-4-e2b-it.Q4_K_M.gguf` |
| `LOCAL_LLM_URL` | Base URL endpoint for the local server. | `http://127.0.0.1:8080/v1` |
| `FIREWORKS_API_KEY` | Authentication key for Fireworks API calls. | *Empty* |
| `FIREWORKS_BASE_URL` | Base endpoint URL for Fireworks API. | `https://api.fireworks.ai/v1` |
| `INPUT_PATH` | Source path of input tasks JSON list. | `/input/tasks.json` |
| `OUTPUT_PATH` | Target path of output results JSON list. | `/output/results.json` |

---

## 🚀 Getting Started

### Prerequisites

The project requires Python 3.10+ and a Unix-like environment (or Docker).

### Option 1: Local Installation

1. Create a Python virtual environment and activate it:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
2. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Fetch required NLTK corpora and TextBlob models:
   ```bash
   python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
   python -m textblob.download_corpora
   ```
4. Place your input file at `./input/tasks.json` and start the main entry point:
   ```bash
   python main.py
   ```

### Option 2: Run via Docker

1. Build the Docker image:
   ```bash
   docker build -t ai-router .
   ```
2. Run the container, mounting the host input/output directories:
   ```bash
   docker run --rm \
     -v "$(pwd)/input:/input" \
     -v "$(pwd)/output:/output" \
     -e FIREWORKS_API_KEY="your_api_key_here" \
     ai-router
   ```

---

## 🧪 Testing

The router includes a comprehensive test suite covering categorization, local fallbacks, evaluation format gates, and perplexity calculation.

Run the tests using `pytest`:
```bash
./.venv/bin/pytest test_pipeline.py
```

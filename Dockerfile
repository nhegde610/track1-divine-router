# Stage 1: Compile llama-server
FROM python:3.10-slim AS llama-build

RUN apt-get update && apt-get install -y --no-install-recommends \
    git cmake build-essential ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN git clone --depth 1 https://github.com/ggml-org/llama.cpp /llama.cpp \
    && cmake -S /llama.cpp -B /llama.cpp/build \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_NATIVE=OFF \
    -DBUILD_SHARED_LIBS=OFF \
    -DLLAMA_CURL=OFF \
    && cmake --build /llama.cpp/build --target llama-server -j"$(nproc)"

# Stage 2: Runtime Environment
FROM python:3.10-slim

WORKDIR /app

# Install runtime dependencies (libgomp1 is required by llama.cpp)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Copy the compiled llama-server binary to /app/llama-server
COPY --from=llama-build /llama.cpp/build/bin/llama-server /app/llama-server
RUN chmod +x /app/llama-server

# Copy requirements and install python dependencies
COPY requirements.txt .
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git \
    && pip install --no-cache-dir -r requirements.txt huggingface_hub \
    && python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')" \
    && python -m textblob.download_corpora \
    && apt-get purge -y --auto-remove build-essential git \
    && rm -rf /var/lib/apt/lists/*

# Download local model weights from Hugging Face
RUN huggingface-cli download niranjanh123/gemma4-e2b-track1-GGUF gemma-4-e2b-it.Q4_K_M.gguf --local-dir /app --local-dir-use-symlinks False

# Copy only the relevant application modules
COPY config.py prompts_config.py classifier.py vader_sentiment.py \
    sentiment_analyzer.py text_summarizer.py perplexity.py \
    local_llm_server.py llm_client.py gemma_parser.py evaluator.py main.py ./
COPY fallback ./fallback
COPY evaluator_helpers ./evaluator_helpers

# Create input and output directories
RUN mkdir -p ./input
RUN mkdir -p ./output

# Make sure we point config to correct location (default in config is relative)
ENV LOCAL_MODEL_PATH=/app/gemma-4-e2b-it.Q4_K_M.gguf
ENV LOCAL_LLM_URL=http://127.0.0.1:8080/v1

CMD ["python3", "main.py"]

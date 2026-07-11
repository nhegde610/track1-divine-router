# Two-stage build: compile llama-server from source (portable CPU flags, static
# libs so the runtime stage needs no toolchain), then a slim runtime with the
# Gemma 4 E2B weights baked in. Q4_K_M is ~3.1GB -> image stays under the 10GB
# cap. Third-party Python deps stay pure Python (vaderSentiment, sumy, nltk).
FROM python:3.12-slim AS llama-build

RUN apt-get update && apt-get install -y --no-install-recommends \
        git cmake build-essential ca-certificates \
    && rm -rf /var/lib/apt/lists/*
# GGML_NATIVE=OFF: build for generic x86-64, not the build machine's CPU —
# the eval box's microarchitecture is unknown.
RUN git clone --depth 1 https://github.com/ggml-org/llama.cpp /llama.cpp \
    && cmake -S /llama.cpp -B /llama.cpp/build \
        -DCMAKE_BUILD_TYPE=Release \
        -DGGML_NATIVE=OFF \
        -DBUILD_SHARED_LIBS=OFF \
        -DLLAMA_CURL=OFF \
    && cmake --build /llama.cpp/build --target llama-server -j"$(nproc)"

FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Model weights first: this layer changes least often, so neither code edits
# nor requirements changes rebuild it. COPY'd from the repo's models/ dir
# (gitignored; fetch once with scripts/fetch_model.sh) so builds never
# re-download GBs and work offline on both arm64 and amd64.
# Swap models with: --build-arg MODEL_FILE=<file in models/>. Measured on the
# 8-task smoke set before changing this default: Qwen3.5-2B looked ideal on
# paper (1.3GB, stronger benchmarks) but decodes at 3 tok/s in llama.cpp (no
# optimized CPU kernels for its hybrid-attention arch yet) and leaks
# 'Thinking Process:' dumps past the gates; Gemma 4 E2B does 8-15 tok/s.
ARG MODEL_FILE=gemma-4-E2B-it-Q4_K_M.gguf
ENV MODEL_PATH=/models/${MODEL_FILE}
COPY models/${MODEL_FILE} /models/

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"

COPY --from=llama-build /llama.cpp/build/bin/llama-server /usr/local/bin/llama-server

COPY main.py inference.py classifier.py evaluator.py llm_http.py \
     local_sentiment.py local_summary.py local_llm.py entrypoint.sh .
RUN chmod +x entrypoint.sh

# No .env baked in; harness injects FIREWORKS_API_KEY / FIREWORKS_BASE_URL / ALLOWED_MODELS
CMD ["./entrypoint.sh"]

#!/bin/sh
# Start the in-container llama.cpp server (Gemma 4 E2B) in the background, then
# run the agent immediately: local_llm probes /health per task, so tasks that
# arrive while the model is still loading simply use the external API.
#
# Tuned for the 4GB/2-core eval box: small context (KV cache is RAM), 2 threads
# (main.py is blocked on HTTP while the server decodes, so they don't contend).

# MODEL_PATH is baked into the image env by the Dockerfile (ARG MODEL_FILE).
MODEL_PATH="${MODEL_PATH:?MODEL_PATH not set}"

if [ "${LOCAL_LLM:-1}" != "0" ] && [ -f "$MODEL_PATH" ]; then
    # --reasoning-budget 0: Gemma 4 E2B is a thinking model; without this every
    # token of a small max_tokens budget goes to reasoning_content and the
    # visible answer comes back empty.
    llama-server -m "$MODEL_PATH" \
        -c "${LOCAL_LLM_CTX:-2048}" \
        --threads "${LOCAL_LLM_THREADS:-2}" \
        --host 127.0.0.1 --port 8080 \
        --no-webui \
        --reasoning-budget 0 \
        >/tmp/llama-server.log 2>&1 &
    echo "llama-server starting (pid $!), model=$MODEL_PATH"

    # Optionally block until the model is loaded (secs). With few tasks the
    # whole run can finish before the model loads and the local rung never
    # fires; waiting spends startup time to make every task local-eligible.
    WAIT="${LOCAL_LLM_WAIT_READY:-0}"
    i=0
    while [ "$i" -lt "$WAIT" ]; do
        if curl -sf http://127.0.0.1:8080/health >/dev/null 2>&1; then
            echo "llama-server ready after ${i}s"
            break
        fi
        i=$((i + 2))
        sleep 2
    done
else
    echo "local llm disabled or model missing; running external-only"
fi

exec python main.py

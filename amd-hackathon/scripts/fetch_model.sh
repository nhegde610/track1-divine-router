#!/bin/sh
# One-time fetch of the local-rung model into models/ (gitignored). The
# Dockerfile COPYs it from there so image builds never re-download GBs.
# Usage: fetch_model.sh [FILE] [HF_REPO]   (defaults match the Dockerfile ARG)
set -eu

cd "$(dirname "$0")/.."
NAME="${1:-gemma-4-E2B-it-Q4_K_M.gguf}"
REPO="${2:-unsloth/gemma-4-E2B-it-GGUF}"
FILE="models/$NAME"
URL="https://huggingface.co/$REPO/resolve/main/$NAME"

if [ -f "$FILE" ]; then
    echo "$FILE already present ($(du -h "$FILE" | cut -f1)); nothing to do"
    exit 0
fi
mkdir -p models
echo "downloading $URL"
curl -fL --retry 3 -o "$FILE" "$URL"
echo "done: $FILE"

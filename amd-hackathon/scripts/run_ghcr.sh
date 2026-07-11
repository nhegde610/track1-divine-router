#!/bin/sh
# Pull and run the published agent image against a tasks file.
#
#   scripts/run_ghcr.sh [TASKS_FILE] [IMAGE_TAG]
#
# Defaults: input/sample_tasks.json and :latest. Results land in output/.
# External-API credentials are read from .env in the repo root (the file uses
# `export KEY="value"` shell format, so it is sourced, not --env-file'd).
set -eu

cd "$(dirname "$0")/.."
TASKS="$(cd "$(dirname "${1:-input/sample_tasks.json}")" && pwd)/$(basename "${1:-input/sample_tasks.json}")"
IMAGE="ghcr.io/shivansh-bajaj/amd-hackathon:${2:-latest}"

[ -f "$TASKS" ] || { echo "tasks file not found: $TASKS" >&2; exit 1; }
if [ -f .env ]; then
    # shellcheck disable=SC1091
    . ./.env
fi
: "${FIREWORKS_BASE_URL:?set in .env or environment}"
: "${FIREWORKS_API_KEY:?set in .env or environment}"
: "${ALLOWED_MODELS:?set in .env or environment}"

mkdir -p output
docker pull --platform linux/amd64 "$IMAGE"

# -m 4g --cpus 2 mirrors the eval box. LOCAL_LLM_WAIT_READY makes the container
# wait (a few seconds) for the local model before task 1, so short runs still
# exercise the local rung.
docker run --rm --platform linux/amd64 -m 4g --cpus 2 \
    -e FIREWORKS_BASE_URL="$FIREWORKS_BASE_URL" \
    -e FIREWORKS_API_KEY="$FIREWORKS_API_KEY" \
    -e ALLOWED_MODELS="$ALLOWED_MODELS" \
    -e LOCAL_LLM_WAIT_READY="${LOCAL_LLM_WAIT_READY:-60}" \
    -v "$TASKS":/input/tasks.json:ro \
    -v "$(pwd)/output":/output \
    "$IMAGE"

echo
echo "=== output/results.json ==="
cat output/results.json

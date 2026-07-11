import os
import logging

log = logging.getLogger("router.config")

# Local LLM config
LOCAL_MODEL_PATH = os.environ.get("LOCAL_MODEL_PATH", "gemma-4-e2b-it.Q4_K_M.gguf")
LOCAL_LLM_URL = os.environ.get("LOCAL_LLM_URL", "http://127.0.0.1:8080/v1")

# External Fireworks API config
FIREWORKS_API_KEY = os.environ.get("FIREWORKS_API_KEY", "")
FIREWORKS_BASE_URL = os.environ.get("FIREWORKS_BASE_URL", "")

# External model names
EXTERNAL_MODEL_CODE = os.environ.get("EXTERNAL_MODEL_CODE", "accounts/fireworks/models/kimi-k2p7-code")
EXTERNAL_MODEL_REASONING = os.environ.get("EXTERNAL_MODEL_REASONING", "accounts/fireworks/models/gemma-4-31b-it")

# File paths
INPUT_PATH = "/input/tasks.json"
OUTPUT_PATH = "/output/results.json"
BACKUP_INPUT_PATH = "./input/tasks.json"
BACKUP_OUTPUT_PATH = "./output/results.json"

# Perplexity threshold for local LLM fallback
HIGH_PERPLEXITY_THRESHOLD = float(os.environ.get("HIGH_PERPLEXITY_THRESHOLD", "15.0"))

log.info("Configuration loaded: LOCAL_MODEL_PATH=%s, LOCAL_LLM_URL=%s, FIREWORKS_BASE_URL=%s, HIGH_PERPLEXITY_THRESHOLD=%s",
         LOCAL_MODEL_PATH, LOCAL_LLM_URL, FIREWORKS_BASE_URL, HIGH_PERPLEXITY_THRESHOLD)

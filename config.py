import os
import logging

log = logging.getLogger("router.config")

# Local LLM config
LOCAL_MODEL_PATH = os.environ.get("LOCAL_MODEL_PATH", "gemma-4-e2b-it.Q4_K_M.gguf")
LOCAL_LLM_URL = os.environ.get("LOCAL_LLM_URL", "http://127.0.0.1:8080/v1")

# External Fireworks API config
FIREWORKS_API_KEY = os.environ.get("FIREWORKS_API_KEY", "")
FIREWORKS_BASE_URL = os.environ.get("FIREWORKS_BASE_URL", "")



# Parse ALLOWED_MODELS if provided in the environment
allowed_models_env = os.environ.get("ALLOWED_MODELS", "")
if allowed_models_env:
    allowed_list = [m.strip() for m in allowed_models_env.split(",") if m.strip()]
    for model in allowed_list:
        model_lower = model.lower()
        if "kimi" in model_lower or "code" in model_lower:
            EXTERNAL_MODEL_CODE = model
        elif "nvfp4" in model_lower:
            EXTERNAL_MODEL_DEFAULT = model
        elif "31b-it" in model_lower or "gemma-4-31b" in model_lower:
            EXTERNAL_MODEL_REASONING = model

# External model names
EXTERNAL_MODEL_CODE = os.environ.get("EXTERNAL_MODEL_CODE", "kimi-k2p7-code")
EXTERNAL_MODEL_REASONING = os.environ.get("EXTERNAL_MODEL_REASONING", "gemma-4-31b-it")
EXTERNAL_MODEL_DEFAULT = os.environ.get("EXTERNAL_MODEL_DEFAULT", "gemma-4-26b-a4b-it")

# File paths
INPUT_PATH = "/input/tasks.json"
OUTPUT_PATH = "/output/results.json"
BACKUP_INPUT_PATH = "./input/tasks.json"
BACKUP_OUTPUT_PATH = "./output/results.json"

# Runtime constraints
RUNTIME_BUDGET_S = int(os.environ.get("RUNTIME_BUDGET_S", 580)) #  Set to 0 to disable.

# Correctness judge configuration
USE_CORRECTNESS_JUDGE = False

# Streaming chunk latency constraints
STREAMING_TIMEOUT_S = float(os.environ.get("STREAMING_TIMEOUT_S", 20.0)) # Threshold in seconds. Set to 0 to disable.

log.info("Configuration loaded: LOCAL_MODEL_PATH=%s, LOCAL_LLM_URL=%s, FIREWORKS_BASE_URL=%s",
         LOCAL_MODEL_PATH, LOCAL_LLM_URL, FIREWORKS_BASE_URL)


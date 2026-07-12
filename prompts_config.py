import logging
import config

log = logging.getLogger("router.prompts_config")

SYSTEM_PROMPTS = {
    "code debugging": (
        "Fix logic keeping signature/structure. "
        "Output ONE fenced block: fixed code + 1 assert. No prose."
    ),
    "code generation": (
        "Implement function exactly. "
        "Output ONE fenced block: imports, function, 1 assert. No prose."
    ),
    "mathematical reasoning": (
        "Solve briefly. End with 'Answer: <number>'."
    ),
    "Sentiment Classification": "",
    "text summarization": (
        "Output summary only. Strictly obey limits. No preamble or prefixes."
    ),
    "named entity recognition": (
        "Extract named entities verbatim from the user text. "
        "Output one entity per line in exactly this format, nothing else:\n"
        "person: <name>\n"
        "location: <name>\n"
        "organization: <name>\n"
        "date: <date>"
    ),
    "logical/deductive reasoning": (
        "Deduce briefly. End with 'Answer: <conclusion>'."
    ),
    "factual information": (
        "Answer accurately in 1-3 sentences."
    )
}

PARAMETERS = {
    "code debugging": {
        "max_token": 300,
        "temperature": 0.0,
        "reasoning_effort": "none"
    },
    "code generation": {
        "max_token": 400,
        "temperature": 0.0,
        "reasoning_effort": "none"
    },
    "mathematical reasoning": {
        "max_token": 250,
        "temperature": 0.0,
        "reasoning_effort": "none"
    },
    "Sentiment Classification": {
        "max_token": 30,
        "temperature": 0.0,
        "reasoning_effort": "none"
    },
    "text summarization": {
        "max_token": 120,
        "temperature": 0.0,
        "reasoning_effort": "none"
    },
    "named entity recognition": {
        "max_token": 90,
        "temperature": 0.0,
        "reasoning_effort": "none"
    },
    "logical/deductive reasoning": {
        "max_token": 250,
        "temperature": 0.0,
        "reasoning_effort": "none"
    },
    "factual information": {
        "max_token": 100,
        "temperature": 0.0,
        "reasoning_effort": "none"
    }
}

LLAMA_SERVER_FLAGS = {
    "-m": config.LOCAL_MODEL_PATH,
    "-c": "2048",
    "--threads": "2",
    "--host": "127.0.0.1",
    "--port": "8080",
    "--no-webui": None,
    "--reasoning-budget": "2048",
    "--reasoning": "on",
    "--temp": "1.0",
    "--top-k": "64",
    "--top-p": "0.95",
    "--seed": "42"
}

log.info("Prompts and parameters configured for %d categories.", len(SYSTEM_PROMPTS))

# Local llama-server completion API URL
LOCAL_COMPLETION_URL = config.LOCAL_LLM_URL.replace("/v1", "").rstrip("/") + "/completion"

"""Local llama.cpp rung: try a small in-container model (Gemma 4 E2B) before
paying for the external API. llama-server exposes an OpenAI-compatible
/v1/chat/completions, so the existing llm_http client is reused verbatim.

Every local answer still passes through evaluator.evaluate in main.solve; one
that fails the gate falls through to the external model, so this rung can only
save tokens, never lose an answer (a miss costs its wall-clock, nothing else).

The server loads the model for ~a minute after container start, so readiness is
probed lazily per task (cheap /health GET, cached) instead of blocking startup:
early tasks simply go external. Three consecutive call failures disable the
rung for the rest of the run (server dead/thrashing -> stop burning budget).
"""

import logging
import os
import re
import time
import urllib.request

import llm_http
import inference

log = logging.getLogger("track1.local_llm")

BASE_URL = os.environ.get("LOCAL_LLM_URL", "http://127.0.0.1:8080/v1")
# llama-server serves whatever single model it was started with; this name is
# only used in logs. Defaults to the served model file's basename.
MODEL = os.environ.get("LOCAL_LLM_MODEL") or os.path.splitext(
    os.path.basename(os.environ.get("MODEL_PATH", "local-llm")))[0]
ENABLED = os.environ.get("LOCAL_LLM", "1").lower() not in ("0", "false", "no")

# Local-first for every category: each attempt is evaluator-gated, so a bad
# local answer falls through to the external model. Caveats: 'factual' has a
# no-op gate (always True) so a wrong local answer IS kept, and math/logic
# gates only check shape (a number / an 'Answer:' line), not correctness —
# we trade some accuracy there for tokens. Tune via LOCAL_LLM_CATS.
CATEGORIES = {c.strip() for c in os.environ.get(
    "LOCAL_LLM_CATS",
    "sentiment,ner,summarization,factual,math,logic,code_debug,code_gen"
).split(",") if c.strip()}

MAX_PROMPT = int(os.environ.get("LOCAL_LLM_MAX_PROMPT", "800"))  # chars; CPU prefill is slow
TIMEOUT = int(os.environ.get("LOCAL_LLM_TIMEOUT", "150"))        # secs; ~5-10 tok/s on 2 cores,
# sized so a code_gen budget (700 tok) can mostly finish; a timeout counts
# toward the failure breaker, so chronically slow categories disable themselves.
_HEALTH_RECHECK_S = 15
_FAILS_TO_DISABLE = 3

_state = {"ready": False, "fails": 0, "next_check": 0.0}

# Local overrides of inference.SYSTEM_PROMPTS: a 2B model reads instructions
# literally, so notation like "One per line: 'Type: text'" (which big models
# parse fine) comes back as literal "Type: Person: ..." lines. Spell the exact
# output shape instead, and forbid the think-aloud preamble small models add.
LOCAL_SYSTEM_PROMPTS = {
    "ner": ("Extract named entities verbatim from the user text. Output one "
            "entity per line in exactly this format, nothing else:\n"
            "Person: <name>\nOrganization: <name>\nLocation: <name>\nDate: <date>"),
    "summarization": ("Write ONLY the summary itself — no analysis, no plan, no "
                      "preamble. If asked for one sentence, write exactly one "
                      "sentence. Strictly obey any stated length limit."),
    "factual": ("Answer directly and factually in 1-3 sentences. State the "
                "answer itself — never describe what you are going to explain."),
}

# 2B models sometimes emit their plan as the answer ("The user is asking...,
# I need to explain..."). evaluator.evaluate can't catch this for factual (its
# gate is a no-op) or summarization (word-count only), so the local rung
# rejects meta-monologue itself — but ONLY for those weak-gated categories:
# for math/logic the same opener is a legitimate worked solution whose real
# gate is the trailing 'Answer:' line.
_META_ANSWER = re.compile(
    r"^\s*(the user (is asking|wants)|i need to|i should|i will|let me|we need to)",
    re.IGNORECASE)
_META_CHECKED_CATS = {"factual", "summarization"}


def _healthy() -> bool:
    url = BASE_URL.rsplit("/v1", 1)[0] + "/health"
    try:
        with urllib.request.urlopen(url, timeout=2) as resp:
            return resp.status == 200
    except Exception:
        return False


def can_handle(prompt: str, category: str) -> bool:
    """True when a local attempt is worth its wall-clock right now."""
    if not ENABLED or _state["fails"] >= _FAILS_TO_DISABLE:
        return False
    if category not in CATEGORIES or not prompt or len(prompt) > MAX_PROMPT:
        return False
    if not _state["ready"]:
        now = time.monotonic()
        if now < _state["next_check"]:
            return False
        _state["ready"] = _healthy()
        if not _state["ready"]:
            _state["next_check"] = now + _HEALTH_RECHECK_S
            log.info("local llm not ready yet; using external for now")
    return _state["ready"]


def answer(prompt: str, category: str) -> str:
    """One local attempt, same prompts/budgets as the external call. No retries:
    on this box a retry costs more wall-clock than falling through to the API."""
    system = LOCAL_SYSTEM_PROMPTS.get(category) or inference.SYSTEM_PROMPTS.get(
        category, inference.SYSTEM_PROMPTS["factual"])
    msgs = [{"role": "system", "content": system},
            {"role": "user", "content": prompt}]
    max_tokens = inference.BUDGETS.get(category, 200)
    try:
        out = llm_http.chat(BASE_URL, MODEL, msgs, max_tokens,
                            timeout=TIMEOUT, max_retries=1)
        _state["fails"] = 0
        if category in _META_CHECKED_CATS and _META_ANSWER.match(out):
            log.info("local answer is meta-monologue cat=%s; rejecting", category)
            return ""  # empty fails main's gate -> falls through to external
        return out
    except Exception:
        _state["fails"] += 1
        if _state["fails"] >= _FAILS_TO_DISABLE:
            log.warning("local llm disabled after %d consecutive failures", _state["fails"])
        raise

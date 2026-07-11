import logging
import os
import re

import llm_http

log = logging.getLogger("track1.inference")

BUDGETS = {
    "sentiment": 30, "ner": 90, "factual": 100, "summarization": 120,
    "math": 250, "logic": 250, "code_debug": 300, "code_gen": 400,
}

# --- model ranking (pathfinder-style: rank by size once, then index in) -----
# Size = the largest "<n>b" in the id (26b, 31b). Unsized ids (minimax-m3,
# kimi-k2p7) have no benchmarkable size -> treated as frontier-class (biggest).
# Code models sort first on a size tie so the code branch finds them.
_SIZE = re.compile(r"(\d+)\s*b\b", re.I)


def _size_of(model: str):
    sizes = [int(n) for n in _SIZE.findall(model)]
    primary = max(sizes) if sizes else 9999
    secondary = -1 if "cod" in model.lower() else 0
    return (primary, secondary)


class _Config:
    """Read env once, lazily. Kept off import so a misconfigured environment
    degrades gracefully instead of crashing before any output is written."""
    ready = False
    base = key = None
    allowed = []

    @classmethod
    def load(cls):
        if cls.ready:
            return
        cls.base = os.environ["FIREWORKS_BASE_URL"]
        cls.key = os.environ["FIREWORKS_API_KEY"]
        cls.allowed = [m.strip() for m in os.environ["ALLOWED_MODELS"].split(",") if m.strip()]
        if not cls.allowed:
            raise RuntimeError("ALLOWED_MODELS is empty")
        cls.ready = True
        log.info("ranked models: %s", sorted(cls.allowed, key=_size_of))


_SMALL_CATS = {"sentiment", "ner", "summarization", "factual"}
_LONG_PROMPT = 800   # chars: a long prompt is hard regardless of category -> strongest


def pick_model(category: str, escalated: bool, prompt: str = "") -> str:
    override = os.environ.get("MODEL")  # test override: force one model
    if override:
        return override
    ranked = sorted(_Config.allowed, key=_size_of)   # smallest -> largest
    if escalated or len(prompt) > _LONG_PROMPT:
        return ranked[-1]                            # strongest for retry / long input
    if category in ("code_gen", "code_debug"):
        for m in ranked:
            if "cod" in m.lower():
                return m
        return ranked[-1]
    if category in _SMALL_CATS:
        return ranked[0]                             # cheapest for easy tasks
    return ranked[-1]                                # math/logic: strongest


# --- category-tuned system prompts -----------------------------------------
# Terse to save input tokens; each keeps the format contract the grader and
# evaluator.evaluate depend on (code carries an assert; math/logic end 'Answer:').
SYSTEM_PROMPTS = {
    "code_debug": "Fix logic keeping signature/structure. Output ONE fenced block: fixed code + 1 assert. No prose.",
    "code_gen": "Implement function exactly. Output ONE fenced block: imports, function, 1 assert. No prose.",
    "math": "Solve briefly. End with 'Answer: <number>'.",
    "sentiment": "Start with Positive/Negative/Neutral, then a short reason.",
    "summarization": "Output summary only. Strictly obey limits. No preamble or prefixes.",
    "ner": "Extract verbatim Person, Organization, Location, Date. One per line: 'Type: text'.",
    "logic": "Deduce briefly. End with 'Answer: <conclusion>'.",
    "factual": "Answer accurately in 1-3 sentences.",
}

def answer(prompt: str, category: str, escalated: bool = False) -> str:
    """Ask one model for an answer. On escalation, use the strongest model and a
    doubled token budget. Always sends reasoning_effort='none' to keep recorded
    tokens down; llm_http strips it only when a model rejects the param (400/422)."""
    _Config.load()
    model = pick_model(category, escalated, prompt)
    system = SYSTEM_PROMPTS.get(category, SYSTEM_PROMPTS["factual"])
    msgs = [{"role": "system", "content": system},
            {"role": "user", "content": prompt}]
    max_tokens = BUDGETS.get(category, 400) * (2 if escalated else 1)
    extra = {"reasoning_effort": "none"}
    try:
        return llm_http.chat(_Config.base, model, msgs, max_tokens,
                             api_key=_Config.key, extra=extra)
    except Exception:
        return llm_http.chat(_Config.base, model, msgs, max_tokens,
                             api_key=_Config.key, extra=extra)


def init():
    """Eager config load so misconfiguration surfaces in main's try/except."""
    _Config.load()

"""Dependency-free chat client: stdlib urllib only, so nothing in the grading
image can be missing or version-mismatched. Blocking POST with retry+backoff on
transient errors; genuine 4xx re-raise (they won't fix themselves)."""

import json
import logging
import random
import time
import urllib.error
import urllib.request

log = logging.getLogger("track1.http")

# Transient statuses worth retrying (rate limit, overload, gateway).
_RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504}


def _chat_url(base_url: str) -> str:
    # Tolerate BASE_URL as the API base (.../v1) OR the full endpoint
    # (.../v1/chat/completions): only append the path if it isn't there.
    b = base_url.rstrip("/")
    return b if b.endswith("/chat/completions") else b + "/chat/completions"


def _post_once(url: str, payload: dict, headers: dict, timeout: int) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def chat(base_url, model, messages, max_tokens, api_key=None, temperature=0.0,
         extra=None, timeout=60, max_retries=4) -> str:
    """POST /chat/completions and return the assistant text. Retries transient
    errors with exponential backoff; strips an unsupported reasoning_effort on
    400/422 and retries once without it."""
    url = _chat_url(base_url)
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if extra:
        payload.update(extra)
    # The default Python-urllib UA is 403'd by some WAFs (Fireworks front-end).
    headers = {"Content-Type": "application/json", "User-Agent": "hermes/1.0"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    last = None
    for attempt in range(max_retries):
        try:
            data = _post_once(url, payload, headers, timeout)
            msg = data["choices"][0]["message"]
            # reasoning models may put the text in reasoning_content
            return msg.get("content") or msg.get("reasoning_content") or ""
        except urllib.error.HTTPError as e:
            last = e
            if e.code in (400, 422) and payload.pop("reasoning_effort", None) is not None:
                continue  # unsupported reasoning param -> retry immediately without it
            if e.code not in _RETRY_STATUS:
                raise
            delay = min(2 ** attempt, 8) + random.uniform(0, 1.0)
            ra = e.headers.get("Retry-After") if e.headers else None
            if ra and ra.isdigit():
                delay = max(delay, int(ra))
            log.warning("HTTP %s (attempt %d/%d), backoff %.1fs", e.code, attempt + 1, max_retries, delay)
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last = e
            delay = min(2 ** attempt, 8) + random.uniform(0, 1.0)
            log.warning("network error %s (attempt %d/%d), backoff %.1fs", e, attempt + 1, max_retries, delay)
        time.sleep(delay)
    raise last if last else RuntimeError("request failed with no exception")

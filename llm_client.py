import json
import urllib.request
import urllib.error
import time
import logging
import config
import prompts_config
import gemma_parser

class StreamingTimeoutError(Exception):
    """Raised when streaming from the local LLM exceeds the configurable threshold."""
    pass

log = logging.getLogger("router.llm_client")

def _post_request_local(url: str, headers: dict, payload: dict, timeout: int = 90, max_retries: int = 3, retry_delay: float = None) -> dict:
    """
    HTTP helper for local llama.cpp completion API with SSE streaming parsing and backoff retries.
    """
    streaming_timeout = getattr(config, "STREAMING_TIMEOUT_S", 0.0)
    init_timeout = streaming_timeout if streaming_timeout > 0 else timeout

    for attempt in range(1, max_retries + 1):
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        log.debug("Sending POST to %s (attempt %d/%d). Payload: %s", url, attempt, max_retries, list(payload.keys()))
        t_start = time.monotonic()
        first_chunk_received = False
        try:
            with urllib.request.urlopen(req, timeout=init_timeout) as response:
                full_content = ""
                chunks = []
                for line in response:
                    streaming_timeout = getattr(config, "STREAMING_TIMEOUT_S", 0.0)
                    if streaming_timeout > 0:
                        elapsed = time.monotonic() - t_start
                        remaining = streaming_timeout - elapsed
                        if remaining <= 0:
                            raise StreamingTimeoutError(f"Streaming total duration ({elapsed:.3f}s) exceeded threshold ({streaming_timeout}s)")
                        try:
                            response.fp.raw._sock.settimeout(remaining)
                        except Exception:
                            pass

                    line = line.decode("utf-8").strip()
                    if not line:
                        continue
                    if line.startswith("data: "):
                        if not first_chunk_received:
                            t_first = time.monotonic() - t_start
                            log.info("Time to first response chunk (streaming): %.3f seconds", t_first)
                            first_chunk_received = True
                        
                        data_str = line[len("data: "):].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk_json = json.loads(data_str)
                            chunks.append(chunk_json)
                            full_content += chunk_json.get("content", "")
                        except Exception as e:
                            log.debug("Failed to parse SSE JSON chunk: %s", e)
                
                if not chunks:
                    raise RuntimeError("No chunks received during streaming.")
                
                final_resp = chunks[-1].copy()
                final_resp["content"] = full_content
                
                # Accumulate completion_probabilities if present
                completion_probabilities = []
                for chunk in chunks:
                    if "completion_probabilities" in chunk:
                        probs = chunk["completion_probabilities"]
                        if isinstance(probs, list):
                            completion_probabilities.extend(probs)
                if completion_probabilities:
                    final_resp["completion_probabilities"] = completion_probabilities
                
                return final_resp

        except StreamingTimeoutError:
            log.warning("Streaming timeout threshold hit. Escalating immediately.")
            raise
        except Exception as e:
            elapsed = time.monotonic() - t_start
            if streaming_timeout > 0 and elapsed >= (streaming_timeout - 1.0):
                log.warning("Socket read timeout close to streaming threshold. Raising StreamingTimeoutError.")
                raise StreamingTimeoutError(f"Streaming total duration ({elapsed:.3f}s) exceeded threshold ({streaming_timeout}s)") from e

            if attempt == max_retries:
                log.error("Failed to POST local LLM server after %d attempts. Error: %s", max_retries, e)
                raise
                
        # Wait before retry
        backoff_sec = retry_delay if retry_delay is not None else (attempt * 2.0)
        log.info("Retrying in %.1fs...", backoff_sec)
        time.sleep(backoff_sec)

def _post_request_external(url: str, headers: dict, payload: dict, timeout: int = 120, max_retries: int = 3, retry_delay: float = 10.0) -> dict:
    """
    HTTP helper for external Fireworks API (non-streaming).
    """
    for attempt in range(1, max_retries + 1):
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        log.debug("Sending POST to %s (attempt %d/%d). Payload: %s", url, attempt, max_retries, list(payload.keys()))
        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                resp_bytes = response.read()
                resp_str = resp_bytes.decode("utf-8")
                return json.loads(resp_str)
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8")
            except Exception:
                pass
            log.warning("HTTPError %d on attempt %d: %s. Response body: %s", e.code, attempt, e.reason, err_body)
            if e.code in (400, 422) and payload.pop("reasoning_effort", None) is not None:
                log.info("Detected 400/422 error. Retrying without reasoning_effort immediately.")
                continue
            if attempt == max_retries:
                raise RuntimeError(f"HTTPError {e.code} on {url}: {err_body or e.reason}")
        except Exception as e:
            log.warning("Exception on attempt %d for %s: %s", attempt, url, e)
            if attempt == max_retries:
                raise RuntimeError(f"Failed to post to {url} after {max_retries} attempts: {e}")
                
        # Wait before retry
        backoff_sec = retry_delay if retry_delay is not None else (attempt * 2.0)
        log.info("Retrying in %.1fs...", backoff_sec)
        time.sleep(backoff_sec)

def chat_local(model: str, messages: list, max_tokens: int = 150, temperature: float = 0.0) -> dict:
    """
    Make a POST request to local llama.cpp completion API using custom Gemma 4 templating and parsing.
    """
    url = prompts_config.LOCAL_COMPLETION_URL
    headers = {"Content-Type": "application/json"}
    
    # 1. Format the raw prompt using Gemma 4 chat template
    prompt = gemma_parser.format_gemma_4_prompt(messages)
    
    # 2. Build completion payload
    payload = {
        "prompt": prompt,
        "n_probs": 5,
        "t_max_predict_ms": 45000,
        "stream": True
    }
    if temperature is not None:
        payload["temperature"] = temperature
    if max_tokens is not None:
        payload["n_predict"] = max_tokens
        
    log.info("Making local LLM call to model '%s' via /completion endpoint (requesting logprobs via n_probs)", model)
    raw_response = _post_request_local(url, headers, payload)
    
    # 3. Parse reasoning content and final answer
    raw_text = raw_response.get("content", "")
    parsed_output = gemma_parser.parse_gemma_4_output(raw_text)
    
    # 4. Map the completion response back to standard OpenAI chat completion format
    mapped_response = gemma_parser.map_completion_to_openai(raw_response, parsed_output)
    return mapped_response

def chat_external(model: str, messages: list, max_tokens: int = 150, temperature: float = 0.0, reasoning_effort: str = None) -> dict:
    """
    Make a POST request to external Fireworks OpenAI-compatible API.
    Does NOT request logprobs, but passes reasoning_effort if specified.
    """
    base_url = config.FIREWORKS_BASE_URL or "https://api.fireworks.ai/v1"
    # Tolerate BASE_URL as the API base (.../v1) OR the full endpoint
    # (.../v1/chat/completions): only append the path if it isn't there.
    b = base_url.rstrip("/")
    url = b if b.endswith("/chat/completions") else b + "/chat/completions"
    
    api_key = config.FIREWORKS_API_KEY
    if not api_key:
        raise ValueError("FIREWORKS_API_KEY is blank or missing. Cannot invoke external LLM.")
        
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
        "User-Agent": "Divine/1.0"
    }
    
    payload = {
        "model": model,
        "messages": messages
    }
    if temperature is not None:
        payload["temperature"] = temperature
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort
        
    log.info("Making external LLM call to model '%s' at %s (reasoning_effort=%s)", model, url, reasoning_effort)
    return _post_request_external(url, headers, payload, timeout=120, max_retries=3, retry_delay=10.0)

"""Evaluator: a cheap, zero-token gate on the model's first answer.

For each category it checks the answer against the grader's expected SHAPE — code
must parse and actually run, math/logic must carry a final value, NER must quote
entities present in the input, a summary must obey a stated length limit. If the
gate fails, main escalates (re-asks a stronger model with a bigger budget).

This is a PRECISION filter, not a correctness proof: it should reject clearly
malformed/empty answers and pass plausible ones. A false pass just skips an
escalation; a false reject only costs one extra call.
"""

import os
import re
import subprocess
import sys
import tempfile
import textwrap

_CODE_BLOCK = re.compile(r"```(?:python)?\s*\n(.*?)```", re.S)
_NER_LINE = re.compile(r"(?im)^[\s*-]*(person|organi[sz]ation|location|date)\s*[:\-]\s*(.+?)\s*$")
_WORD_LIMIT = re.compile(r"(?:in |at most |no more than |under |fewer than |maximum (?:of )?)(\d+) words", re.I)
_ONE_SENTENCE = re.compile(r"\bone sentence\b", re.I)
_ANSWER_LINE = re.compile(r"(?i)\banswer\s*[:：]")
_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def _extract_code(text):
    blocks = _CODE_BLOCK.findall(text)
    return textwrap.dedent(blocks[-1]) if blocks else None


def _eval_code(answer):
    """Only trust Python we can actually execute; other languages pass on a
    parse-free sniff so we never reject valid non-Python code we can't run."""
    code = _extract_code(answer)
    if not code:
        return False
    try:
        compile(code, "<generated>", "exec")
    except SyntaxError:
        return False
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code)
        path = f.name
    try:
        r = subprocess.run([sys.executable, path], capture_output=True,
                           timeout=5, env={"PATH": os.environ.get("PATH", "")})
        return r.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    except Exception:
        return False
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def _eval_ner(prompt, answer):
    pairs = _NER_LINE.findall(answer)
    if not pairs:
        return False
    low = prompt.lower()
    return all(text.lower().strip(".") in low for _, text in pairs)


def _eval_sentiment(answer):
    head = answer.strip().lower()[:30]
    return any(head.startswith(l) or f" {l}" in head[:15]
               for l in ("positive", "negative", "neutral"))


def _eval_summary(prompt, answer):
    if not answer.strip():
        return False
    m = _WORD_LIMIT.search(prompt)
    if m:
        return len(answer.split()) <= int(m.group(1))
    if _ONE_SENTENCE.search(prompt):
        parts = [s for s in re.split(r"(?<=[.!?])\s+", answer.strip()) if s]
        return len(parts) == 1
    return True


def _eval_math(answer):
    return bool(_NUM.findall(answer.replace(",", "")))


def _eval_logic(answer):
    return bool(_ANSWER_LINE.search(answer))


def evaluate(category, prompt, answer) -> bool:
    """Return True if the answer looks good enough to keep as-is."""
    if not answer or not answer.strip():
        return False
    if category in ("code_gen", "code_debug"):
        return _eval_code(answer)
    if category == "ner":
        return _eval_ner(prompt, answer)
    if category == "sentiment":
        return _eval_sentiment(answer)
    if category == "summarization":
        return _eval_summary(prompt, answer)
    if category == "math":
        return _eval_math(answer)
    if category == "logic":
        return _eval_logic(answer)
    return True

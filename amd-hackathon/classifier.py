"""Zero-token task classifier: a single priority-ordered pass of regex
heuristics, first match wins, falling back to FACTUAL (the most general
handler). No scoring, no LLM call.

Categories are keyed to remote.HINTS / evaluator.evaluate:
    factual, math, sentiment, summarization, ner, code_debug, code_gen, logic
"""

import re

CATEGORIES = ["factual", "math", "sentiment", "summarization", "ner",
              "code_debug", "code_gen", "logic"]

# --- code detection --------------------------------------------------------
_CODE_FENCE = re.compile(r"```")
_CODE_HINT = re.compile(
    r"\b(def |class |function |return |import |#include|public |private |void |"
    r"console\.log|printf|System\.out)\b|=>|;\s*$",
    re.MULTILINE)
_BUGGY = re.compile(
    r"\b(bug|debug|fix|fixes|fixed|error|wrong|broken|incorrect|traceback|"
    r"exception|does ?n'?t work|isn'?t working|corrected?)\b", re.IGNORECASE)
_WRITE_CODE = re.compile(
    r"\b(write|create|implement|build|generate|produce|complete|give me|need)\b"
    r".{0,40}\b(function|method|class|program|script|code|routine|snippet)\b",
    re.IGNORECASE)

# --- ordered keyword rules (first match wins) ------------------------------
_RULES = [
    ("summarization", re.compile(
        r"\bsummari[sz]e\b|\bsummary\b|\btl;?dr\b|\bcondense\b|\bshorten\b|"
        r"\bkey points\b|\bthe gist\b|\bmain (idea|point|takeaway)\b|"
        r"\bin (one|a single|two|three|\d+) (sentence|word|line)s?\b", re.IGNORECASE)),
    ("ner", re.compile(
        r"\bnamed entit|\bextract\b.{0,80}\bfrom\b|"
        r"\bextract\b.{0,40}(entit|name|person|organi|location|date)|"
        r"\blist (all )?(the )?(people|organi[sz]ations?|locations?|dates?)\b", re.IGNORECASE)),
    ("sentiment", re.compile(
        r"\bsentiment\b|\bpositive or negative\b|\bemotional tone\b|"
        r"\bclassify the (tone|emotion|sentiment)\b|\btone of (this|the|that)\b", re.IGNORECASE)),
    ("logic", re.compile(
        r"\bchoices?\s*[:：]|\(\s*[A-E]\s*\)|\bwhich of the following\b|"
        r"\bpuzzle\b|\bwho (is|owns|sits|lives|has|drinks)\b|\bexactly one\b|"
        r"\bconstraints?\b|\bdeduce\b|\bif and only if\b", re.IGNORECASE)),
    ("math", re.compile(
        r"\bcalculate\b|\bcompute\b|\bhow (much|many)\b|\bpercent|\b\d+\s*%|"
        r"\bsum of\b|\baverage\b|\bsolve for\b|\bvalue of\b|\bremainder\b|"
        r"\d+\s*[+\-*/x×÷]\s*\d+|\$[^$]+\$|\\frac|\\sqrt|\\sum|\\int", re.IGNORECASE)),
]

_SENT_RE = re.compile(r"[.!?]+")
_MC = re.compile(r"\bchoices?\s*[:：]|\(\s*[A-E]\s*\)")
_SUMMARY_KW = re.compile(
    r"\bsummari[sz]e\b|\bsummary\b|\btl;?dr\b|\bcondense\b|\bthe gist\b|"
    r"\bmain (idea|point|takeaway)\b|\bin (one|a single|two|three|\d+) "
    r"(sentence|word|line)s?\b", re.IGNORECASE)
# A task instruction in the HEAD is the tell that a long passage is NOT raw text
# to summarize: sentiment/ner/math/logic announce themselves up front, while a
# summarization prompt is just the article (narrative, no instruction).
_HEAD_INSTRUCTION = re.compile(
    r"\b(classif|sentiment|extract|identif|list|calculat|comput|solve|"
    r"which|what|who|whose|where|when|why|how (many|much)|fix|debug|correct|"
    r"write|implement|translate|convert|choose|select|determine|find)\b",
    re.IGNORECASE)


def classify(prompt: str) -> str:
    """Best-guess category in one heuristic pass."""
    text = prompt or ""

    # 1. Explicit code signals first.
    if _WRITE_CODE.search(text):
        return "code_gen"
    if _CODE_FENCE.search(text):
        return "code_debug" if _BUGGY.search(text) else "code_gen"

    # 2. Summarization: explicit instruction, OR a long multi-sentence passage
    #    whose head carries no task instruction (a bare article).
    if _SUMMARY_KW.search(text):
        return "summarization"
    if (len(_SENT_RE.findall(text)) >= 5
            and not text.rstrip().endswith("?")
            and not _HEAD_INSTRUCTION.search(text[:150])
            and not _MC.search(text)):
        return "summarization"

    # 3. Explicit keyword rules (before the loose code smell, so a NER/logic
    #    passage containing ';'/'return'/'=>' isn't mistaken for code).
    for cat, rx in _RULES:
        if rx.search(text):
            return cat

    # 4. Loose code smell, only after no keyword matched.
    if _CODE_HINT.search(text):
        return "code_debug" if _BUGGY.search(text) else "code_gen"

    return "factual"

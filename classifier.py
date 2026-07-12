import re
import logging

log = logging.getLogger("router.classifier")

CATEGORIES = [
    "factual information",
    "mathematical reasoning",
    "Sentiment Classification",
    "text summarization",
    "named entity recognition",
    "code debugging",
    "logical/deductive reasoning",
    "code generation"
]

# --- code detection --------------------------------------------------------
_CODE_FENCE = re.compile(r"```")
_CODE_HINT = re.compile(
    r"\b(def |class |function |return |import |#include|public |private |void |"
    r"console\.log|printf|System\.out)\b|=>|;\s*$",
    re.MULTILINE
)
_BUGGY = re.compile(
    r"\b(bug|debug|fix|fixes|fixed|error|wrong|broken|incorrect|traceback|"
    r"exception|does ?n'?t work|isn'?t working|corrected?)\b", re.IGNORECASE
)
_WRITE_CODE = re.compile(
    r"\b(write|create|implement|build|generate|produce|complete|give me|need)\b"
    r".{0,40}\b(function|method|class|program|script|code|routine|snippet)\b",
    re.IGNORECASE
)
_DEBUG_CODE = re.compile(
    r"\b(buggy|bug|debug|fix|correct|wrong|broken|incorrect|error)\b"
    r".{0,40}\b(code|program|script|function|method|snippet|routine)\b"
    r"|\b(code|program|script|function|method|snippet|routine)\b"
    r".{0,40}\b(buggy|bug|debug|fix|correct|wrong|broken|incorrect|error)\b",
    re.IGNORECASE
)


# --- ordered keyword rules (first match wins) ------------------------------
_RULES = [
    ("text summarization", re.compile(
        r"\bsummari[sz]e\b|\bsummary\b|\btl;?dr\b|\bcondense\b|\bshorten\b|"
        r"\bkey points\b|\bthe gist\b|\bmain (idea|point|takeaway)\b|"
        r"\bin (one|a single|two|three|\d+) (sentence|word|line)s?\b", re.IGNORECASE)),
    ("named entity recognition", re.compile(
        r"\bnamed entit|\bextract\b.{0,80}\bfrom\b|"
        r"\bextract\b.{0,40}(entit|name|person|organi|location|date)|"
        r"\blist (all )?(the )?(people|organi[sz]ations?|locations?|dates?)\b", re.IGNORECASE)),
    ("Sentiment Classification", re.compile(
        r"\bsentiment\b|\bpositive or negative\b|\bemotional tone\b|"
        r"\bclassify the (tone|emotion|sentiment)\b|\btone of (this|the|that)\b", re.IGNORECASE)),
    ("logical/deductive reasoning", re.compile(
        r"\bchoices?\s*[:：]|\(\s*[A-E]\s*\)|\bwhich of the following\b|"
        r"\bpuzzle\b|\bwho (is|owns|sits|lives|has|drinks)\b|\bexactly one\b|"
        r"\bconstraints?\b|\bdeduce\b|\bif and only if\b", re.IGNORECASE)),
    ("mathematical reasoning", re.compile(
        r"\bcalculate\b|\bcompute\b|\bhow (much|many)\b|\bpercent|\b\d+\s*%|"
        r"\bsum of\b|\baverage\b|\bsolve for\b|\bvalue of\b|\bremainder\b|"
        r"\d+\s*[+\-*/x×÷]\s*\d+|\$[^$]+\$|\\frac|\\sqrt|\\sum|\\int", re.IGNORECASE)),
]

_SENT_RE = re.compile(r"[.!?]+")
_MC = re.compile(r"\bchoices?\s*[:：]|\(\s*[A-E]\s*\)")
_SUMMARY_KW = re.compile(
    r"\bsummari[sz]e\b|\bsummary\b|\btl;?dr\b|\bcondense\b|\bthe gist\b|"
    r"\bmain (idea|point|takeaway)\b|\bin (one|a single|two|three|\d+) "
    r"(sentence|word|line)s?\b", re.IGNORECASE
)
_HEAD_INSTRUCTION = re.compile(
    r"\b(classif|sentiment|extract|identif|list|calculat|comput|solve|"
    r"which|what|who|whose|where|when|why|how (many|much)|fix|debug|correct|"
    r"write|implement|translate|convert|choose|select|determine|find)\b",
    re.IGNORECASE
)

def classify(prompt: str) -> str:
    """Best-guess category in one heuristic pass, returning one of the 8 exact categories."""
    text = prompt or ""
    log.debug("Classifying prompt: %s...", text[:100].replace('\n', ' '))

    # 1. Explicit code signals first.
    if _DEBUG_CODE.search(text):
        log.info("Prompt classified as 'code debugging' (matched _DEBUG_CODE)")
        return "code debugging"
    if _WRITE_CODE.search(text):
        log.info("Prompt classified as 'code generation' (matched _WRITE_CODE)")
        return "code generation"
    if _CODE_FENCE.search(text):
        category = "code debugging" if _BUGGY.search(text) else "code generation"
        log.info("Prompt classified as '%s' (matched _CODE_FENCE)", category)
        return category

    # 2. Summarization: explicit instruction, OR a long multi-sentence passage
    #    whose head carries no task instruction (a bare article).
    if _SUMMARY_KW.search(text):
        log.info("Prompt classified as 'text summarization' (matched _SUMMARY_KW)")
        return "text summarization"
    if (len(_SENT_RE.findall(text)) >= 5
            and not text.rstrip().endswith("?")
            and not _HEAD_INSTRUCTION.search(text[:150])
            and not _MC.search(text)):
        log.info("Prompt classified as 'text summarization' (long passage without header instruction)")
        return "text summarization"

    # 3. Explicit keyword rules (before the loose code smell)
    for cat, rx in _RULES:
        if rx.search(text):
            log.info("Prompt classified as '%s' (matched keyword rule)", cat)
            return cat

    # 4. Loose code smell, only after no keyword matched.
    if _CODE_HINT.search(text):
        category = "code debugging" if _BUGGY.search(text) else "code generation"
        log.info("Prompt classified as '%s' (matched loose code smell)", category)
        return category

    log.info("Prompt classified as 'factual information' (fallback)")
    return "factual information"

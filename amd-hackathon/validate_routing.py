"""
Validate the zero-token router's category accuracy against test_dataset.json.

Makes NO API calls: it evaluates the deterministic router (main.route), whose
first return value is the top-scoring category. Ambiguous tasks (which at
runtime would go to the LLM tie-breaker) are additionally reported so the
regex-only ceiling is visible separately from the tie-break's potential.

Usage:  python validate_routing.py
"""

import json
import logging
import os
from collections import Counter, defaultdict

# main.py reads these at import time; dummy values are fine — we never call out.
os.environ.setdefault("FIREWORKS_API_KEY", "dummy")
os.environ.setdefault("FIREWORKS_BASE_URL", "https://example.invalid")
os.environ.setdefault("ALLOWED_MODELS", "a4b,31b-it,kimi,minimax")

logging.disable(logging.CRITICAL)  # silence main's per-task INFO logs

import main  # noqa: E402

DATA_PATH = "test_dataset.json"
CATEGORIES = ["ner", "sentiment", "summarize", "factual",
              "math", "logic", "debug", "codegen"]


def main_eval():
    with open(DATA_PATH, encoding="utf-8") as f:
        data = json.load(f)

    correct = 0
    ambiguous = 0
    ambiguous_correct = 0
    confusion = defaultdict(Counter)          # expected -> Counter(predicted)
    per_cat_total = Counter()

    for row in data:
        expected = row["expected_category"]
        predicted, _model, candidates = main.route(row["prompt"])
        per_cat_total[expected] += 1
        confusion[expected][predicted] += 1
        if predicted == expected:
            correct += 1
        if candidates is not None:
            ambiguous += 1
            if predicted == expected:
                ambiguous_correct += 1

    total = len(data)
    print(f"\nRouting accuracy: {correct}/{total} = {correct / total:.1%}")
    print(f"Ambiguous (would hit LLM tie-break): {ambiguous}/{total} = {ambiguous / total:.1%}")
    if ambiguous:
        print(f"  of which top-guess already correct: {ambiguous_correct}/{ambiguous} "
              f"= {ambiguous_correct / ambiguous:.1%}")

    # ---- per-category precision / recall ----
    print("\nPer-category (recall = correct within true class):")
    print(f"  {'category':<11}{'recall':>9}{'support':>9}")
    for cat in CATEGORIES:
        support = per_cat_total[cat]
        hit = confusion[cat][cat]
        rec = hit / support if support else 0.0
        print(f"  {cat:<11}{rec:>8.1%}{support:>9}")

    # ---- confusion matrix (rows = expected, cols = predicted) ----
    print("\nConfusion matrix (row = true, col = predicted):")
    header = "true\\pred".ljust(11) + "".join(c[:5].rjust(7) for c in CATEGORIES)
    print("  " + header)
    for cat in CATEGORIES:
        cells = "".join(str(confusion[cat][p]).rjust(7) for p in CATEGORIES)
        print("  " + cat.ljust(11) + cells)


if __name__ == "__main__":
    main_eval()

"""Unit tests for the offline logic: classifier and evaluator. No network — the
inference layer is exercised end-to-end separately against the live endpoint.

Run: python -m pytest test_pipeline.py -q   (or: python test_pipeline.py)
"""

import classifier
import evaluator


# --------------------------------------------------------------- classifier ----

CLASSIFY_CASES = [
    ("Explain how photosynthesis works.", "factual"),
    ("What is the difference between HTTP and HTTPS?", "factual"),
    ("A shirt costs $80 discounted by 25%. Calculate the final price.", "math"),
    ("Compute the average of 4, 8, and 12.", "math"),
    ("Classify the sentiment of this review: it was great.", "sentiment"),
    ("Summarise the following passage in one sentence: ...", "summarization"),
    ("Extract all named entities from the text below.", "ner"),
    ("Which of the following is prime? (A) 4 (B) 7 (C) 9", "logic"),
    ("Write a function is_even(n) that returns True for even integers.", "code_gen"),
    ("Fix the bug in this code:\n```python\ndef d(x): return x+2\n```", "code_debug"),
]


def test_classify():
    for prompt, expected in CLASSIFY_CASES:
        got = classifier.classify(prompt)
        assert got == expected, f"{prompt!r}: expected {expected}, got {got}"


# ---------------------------------------------------------------- evaluator ----

EVAL_CASES = [
    # (category, prompt, answer, expected_pass)
    ("math", "x?", "The total is 5+5=10\nAnswer: 66", True),
    ("math", "x?", "I cannot solve this", False),
    ("logic", "x?", "...\nAnswer: Cara", True),
    ("logic", "x?", "Cara owns the cat", False),
    ("sentiment", "x?", "Negative. The phrase 'useless' drives it.", True),
    ("sentiment", "x?", "This review seems bad", False),
    ("ner", "Tim Cook joined Apple.", "Person: Tim Cook\nOrganization: Apple", True),
    ("ner", "Tim Cook joined Apple.", "Person: Elon Musk", False),
    ("summarization", "Summarise in at most 5 words:", "one two three four five", True),
    ("summarization", "Summarise in at most 5 words:", "one two three four five six", False),
    ("code_gen", "x", "```python\ndef add(a, b):\n    return a + b\nassert add(1, 2) == 3\n```", True),
    ("code_gen", "x", "```python\ndef add(a, b):\n    return a - b\nassert add(1, 2) == 3\n```", False),
    ("code_debug", "x", "```python\nprint(nope)\n```", False),
    ("factual", "x", "Photosynthesis converts light into chemical energy.", True),
    ("factual", "x", "", False),
]


def test_evaluate():
    for cat, prompt, answer, expected in EVAL_CASES:
        got = evaluator.evaluate(cat, prompt, answer)
        assert got == expected, f"{cat} {answer!r}: expected {expected}, got {got}"


# ------------------------------------------------------------ local sentiment ----

def test_local_sentiment():
    import local_sentiment as ls
    if ls._analyzer is None:
        print("(vader not installed; skipping local_sentiment tests)")
        return
    # short + clearly-signed -> a confident label
    assert ls.classify("Absolutely wonderful, I loved every minute!") == "positive"
    assert ls.classify("Terrible. A complete waste of time and money.") == "negative"
    # too long -> defer to the LLM (None) even if clearly positive
    assert ls.classify("great " * 200) is None
    # neutral/ambiguous short text -> defer to the LLM (None), never guess
    assert ls.classify("The movie is 90 minutes long.") is None


# ------------------------------------------------------------- local summary ----

def test_local_summary():
    import local_summary as ls
    if ls._summarizer is None:
        print("(sumy not installed; skipping local_summary tests)")
        return
    # too long -> defer to the LLM (None)
    assert ls.summarize("word " * 200) is None
    # short multi-sentence text -> returns one of its sentences (extractive)
    text = ("The council approved the new budget on Monday. "
            "It funds three new schools and a hospital wing. "
            "Opposition members voted against the plan.")
    out = ls.summarize(text)
    assert out and out in text  # extractive: the summary is a source sentence


if __name__ == "__main__":
    test_classify()
    test_evaluate()
    test_local_sentiment()
    test_local_summary()
    print(f"OK: {len(CLASSIFY_CASES)} classify + {len(EVAL_CASES)} evaluate cases passed")

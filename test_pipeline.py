import pytest
import classifier
import sentiment_analyzer
import text_summarizer
import perplexity
import evaluator

def test_classifier():
    # Test text summarization detection
    assert classifier.classify("Summarise the key events of French Revolution in two sentences.") == "text summarization"
    # Test Sentiment Classification detection
    assert classifier.classify("What is the sentiment of the following feedback?") == "Sentiment Classification"
    # Test mathematical reasoning detection
    assert classifier.classify("Calculate the sum of all prime numbers between 1 and 20.") == "mathematical reasoning"
    # Test code debugging detection
    assert classifier.classify("debug python code: return sum(c.isdigit() for c in p) / max(len(p), 1) not working") == "code debugging"
    # Test code generation detection
    assert classifier.classify("Write a python script to calculate factorial of a number.") == "code generation"
    # Test named entity recognition detection
    assert classifier.classify("Extract the person and location from the sentence: John visited Paris.") == "named entity recognition"
    # Test logical/deductive reasoning detection
    assert classifier.classify("If A is taller than B, and B is taller than C, who is the tallest?") == "logical/deductive reasoning"
    # Test factual information fallback
    assert classifier.classify("Explain photosynthesis.") == "factual information"

def test_sentiment_analyzer():
    assert sentiment_analyzer.get_sentiment("I absolutely love this amazing product!") == "positive"
    assert sentiment_analyzer.get_sentiment("This is the worst experience of my life.") == "negative"
    assert sentiment_analyzer.get_sentiment("The sky is blue today.") == "neutral"

def test_text_summarizer():
    text = (
        "Artificial intelligence is intelligence demonstrated by machines, as opposed to the natural intelligence displayed by animals including humans. "
        "AI research has been defined as the field of study of intelligent agents, which refers to any system that perceives its environment and takes actions that maximize its chance of achieving its goals. "
        "The term 'artificial intelligence' had previously been used to describe machines that mimic and display human cognitive skills."
    )
    summary = text_summarizer.summarize(text)
    assert len(summary) > 0
    assert "intelligence" in summary.lower()

def test_perplexity():
    # Mock data for new format
    mock_new = {
        "choices": [
            {
                "logprobs": {
                    "content": [
                        {"token": "A", "logprob": 0.0},
                        {"token": "B", "logprob": -0.5},
                        {"token": "C", "logprob": -1.0}
                    ]
                }
            }
        ]
    }
    # average logprob = -0.5, perplexity = exp(0.5) = 1.6487
    perp = perplexity.calculate_perplexity(mock_new)
    assert abs(perp - 1.6487) < 0.01

def test_evaluator_factual():
    assert evaluator.evaluate("factual information", "prompt", "Answer: This is a correct fact.") is True
    assert evaluator.evaluate("factual information", "prompt", "This contains Answer: inside.") is True
    assert evaluator.evaluate("factual information", "prompt", "This is missing the target.") is False

def test_evaluator_code():
    code_pass = "```python\ndef foo():\n    return 42\n```"
    assert evaluator.evaluate("code generation", "prompt", code_pass) is True
    code_fail = "```python\ndef foo()\n    return 42\n```"  # Syntax error
    assert evaluator.evaluate("code generation", "prompt", code_fail) is False

def test_evaluator_math():
    # Last sentence has digits, exactly 1 number sequence
    ans1 = "Step 1: 10 + 15 = 25.\nAnswer: 25."
    assert evaluator.evaluate("mathematical reasoning", "prompt", ans1) is True
    
    # Last sentence has digits, but more than 1 number sequence (fails)
    ans2 = "The results are 25 and 30."
    assert evaluator.evaluate("mathematical reasoning", "prompt", ans2) is False
    
    # Last sentence has no digits, but second-to-last sentence has digits and exactly 1 sequence
    ans3 = "The result is 42.\nTherefore, we are finished."
    assert evaluator.evaluate("mathematical reasoning", "prompt", ans3) is True
    
    # No digits anywhere (fails)
    ans4 = "The answer is correct."
    assert evaluator.evaluate("mathematical reasoning", "prompt", ans4) is False

    # Last sentence has digits, exactly 1 number sequence (floating point / negative check)
    ans_float = "At $2.40 per cup, the cost is $18.00.\nAnswer: 18.0"
    assert evaluator.evaluate("mathematical reasoning", "prompt", ans_float) is True


import pytest
import classifier
import fallback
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
    # Test code debugging for smoke-debug-02
    assert classifier.classify("Fix the following buggy code and explain what was wrong:\nfor i in range(len(items)):\n    if items[i] == target:\n        items.remove(items[i])") == "code debugging"
    # Test code generation detection
    assert classifier.classify("Write a python script to calculate factorial of a number.") == "code generation"
    # Test named entity recognition detection
    assert classifier.classify("Extract the person and location from the sentence: John visited Paris.") == "named entity recognition"
    # Test logical/deductive reasoning detection
    assert classifier.classify("If A is taller than B, and B is taller than C, who is the tallest?") == "logical/deductive reasoning"
    # Test factual information fallback
    assert classifier.classify("Explain photosynthesis.") == "factual information"

def test_sentiment_analyzer():
    assert fallback.get_sentiment("I absolutely love this amazing product!") == "positive"
    assert fallback.get_sentiment("This is the worst experience of my life.") == "negative"
    assert fallback.get_sentiment("The sky is blue today.") == "neutral"

def test_text_summarizer():
    text = (
        "Artificial intelligence is intelligence demonstrated by machines, as opposed to the natural intelligence displayed by animals including humans. "
        "AI research has been defined as the field of study of intelligent agents, which refers to any system that perceives its environment and takes actions that maximize its chance of achieving its goals. "
        "The term 'artificial intelligence' had previously been used to describe machines that mimic and display human cognitive skills."
    )
    # Test LSA summarization with 1 sentence
    summary_1 = fallback.summarize("Summarise in one sentence: " + text)
    assert len(summary_1) > 0
    
    # Test LSA summarization with 2 sentences
    summary_2 = fallback.summarize("Summarise in 2 sentences: " + text)
    assert len(summary_2) > 0

def test_evaluator_summarization():
    # 1. Test word limit constraint
    assert evaluator.evaluate("text summarization", "Summarise this under 5 words.", "Hello world, this is a test.") is False
    assert evaluator.evaluate("text summarization", "Summarise this under 10 words.", "Hello world, this is a test.") is True
    
    # 2. Test one sentence constraint
    assert evaluator.evaluate("text summarization", "in one sentence: summarize.", "This is sentence one. This is sentence two.") is False
    assert evaluator.evaluate("text summarization", "in one sentence: summarize.", "This is exactly one sentence.") is True
    
    # 3. Test dynamic sentence count constraint
    assert evaluator.evaluate("text summarization", "summarise in three sentences.", "Sentence one. Sentence two.") is False
    assert evaluator.evaluate("text summarization", "summarise in three sentences.", "Sentence one. Sentence two. Sentence three.") is True
    
    # 4. Test bullet point constraint (should ignore formatting/line checks and pass)
    assert evaluator.evaluate("text summarization", "summarise in three bullet points.", "Just a plain paragraph summary.") is True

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
    assert evaluator.evaluate("factual information", "prompt", "ans: This is correct.") is True
    assert evaluator.evaluate("factual information", "prompt", "answer- This is correct.") is True
    assert evaluator.evaluate("factual information", "prompt", "answer? This is correct.") is True
    assert evaluator.evaluate("factual information", "prompt", "Answer:") is False
    assert evaluator.evaluate("factual information", "prompt", "ans:    ") is False

def test_evaluator_logic():
    assert evaluator.evaluate("logical/deductive reasoning", "prompt", "Answer: This is logic.") is True
    assert evaluator.evaluate("logical/deductive reasoning", "prompt", "ans: This is logic.") is True
    assert evaluator.evaluate("logical/deductive reasoning", "prompt", "answer- This is logic.") is True
    assert evaluator.evaluate("logical/deductive reasoning", "prompt", "answer? This is logic.") is True
    assert evaluator.evaluate("logical/deductive reasoning", "prompt", "No target here.") is False
    assert evaluator.evaluate("logical/deductive reasoning", "prompt", "Answer:") is False
    assert evaluator.evaluate("logical/deductive reasoning", "prompt", "ans-   ") is False

def test_evaluator_code():
    # 1. Python Code Blocks
    # Labeled python block - passes if compiles
    code_pass = "```python\ndef foo():\n    return 42\n```"
    assert evaluator.evaluate("code generation", "prompt", code_pass) is True
    
    # Labeled python block - fails if it does not compile
    code_fail = "```python\ndef foo()\n    return 42\n```"  # Syntax error
    assert evaluator.evaluate("code generation", "prompt", code_fail) is False

    # Unlabeled python block - passes if compiles (recognized via python indicators)
    code_unlabeled_pass = "```\ndef foo():\n    return 42\n```"
    assert evaluator.evaluate("code generation", "prompt", code_unlabeled_pass) is True

    # Unlabeled python block - fails if it doesn't compile (recognized via python indicators)
    code_unlabeled_fail = "```\ndef foo()\n    return 42\n```"
    assert evaluator.evaluate("code generation", "prompt", code_unlabeled_fail) is False

    # 2. Other Languages (using Tree-sitter)
    # Labeled JS block - passes if valid JS
    code_js_pass = "```javascript\nconst x = 10;\nfunction bar() {\n  return x;\n}\n```"
    assert evaluator.evaluate("code generation", "prompt", code_js_pass) is True

    # Labeled JS block - fails if invalid JS (syntax error)
    code_js_fail = "```javascript\nconst x =\n```"
    assert evaluator.evaluate("code generation", "prompt", code_js_fail) is False

    # Labeled C++ block - passes if valid C++
    code_cpp_pass = "```cpp\n#include <iostream>\nint main() {\n    return 0;\n}\n```"
    assert evaluator.evaluate("code generation", "prompt", code_cpp_pass) is True

    # Labeled C++ block - fails if invalid C++
    code_cpp_fail = "```cpp\nint main(\n```"
    assert evaluator.evaluate("code generation", "prompt", code_cpp_fail) is False

    # 3. Undetermined Language (Fails)
    # Unlabeled non-python block - fails since it has no python indicators and cannot determine language
    code_unlabeled_js = "```\nlet x = 10;\nfunction bar() {\n  return x;\n}\n```"
    assert evaluator.evaluate("code generation", "prompt", code_unlabeled_js) is False

    # Labeled text block - fails because it is TextLexer (unable to determine language)
    code_text = "```text\nJust plain text information.\n```"
    assert evaluator.evaluate("code generation", "prompt", code_text) is False

    # Generic text that defaults to TextLexer - fails
    code_generic = "```\njust some random words without any syntax structure\n```"
    assert evaluator.evaluate("code generation", "prompt", code_generic) is False

    # 4. Unsupported Language (Passes by default)
    # SQL block - passes since SQL parser is not in tree-sitter-languages (falls back to True)
    code_sql = "```sql\nSELECT name FROM users WHERE id = 1;\n```"
    assert evaluator.evaluate("code generation", "prompt", code_sql) is True

    # 5. Empty and None cases
    # Empty code block - fails
    code_empty = "```python\n```"
    assert evaluator.evaluate("code generation", "prompt", code_empty) is False

    # No code block - fails
    code_none = "This is just text explaining how it works."
    assert evaluator.evaluate("code generation", "prompt", code_none) is False

def test_evaluator_math():
    # Last sentence has digits, exactly 1 number sequence
    ans1 = "Step 1: 10 + 15 = 25.\nAnswer: 25."
    assert evaluator.evaluate("mathematical reasoning", "prompt", ans1) is True
    
    # Last sentence has digits, and more than 1 number sequence (now passes using last number fallback)
    ans2 = "The results are 25 and 30."
    assert evaluator.evaluate("mathematical reasoning", "prompt", ans2) is True
    
    # Last sentence has digits, and more than 1 number sequence, but has explicit Answer prefix
    ans2_pref = "Answer: 25 since 20 + 5 = 25."
    assert evaluator.evaluate("mathematical reasoning", "prompt", ans2_pref) is True
    
    # Prefix variant tests: ans:, answer-, answer?, ans-, ans?
    assert evaluator.evaluate("mathematical reasoning", "prompt", "ans: 25 since 20 + 5 = 25.") is True
    assert evaluator.evaluate("mathematical reasoning", "prompt", "answer- 25 since 20 + 5 = 25.") is True
    assert evaluator.evaluate("mathematical reasoning", "prompt", "answer? 25 since 20 + 5 = 25.") is True
    assert evaluator.evaluate("mathematical reasoning", "prompt", "ans- 25 since 20 + 5 = 25.") is True
    assert evaluator.evaluate("mathematical reasoning", "prompt", "ans? 25 since 20 + 5 = 25.") is True

    # Skipping intermediate characters:
    assert evaluator.evaluate("mathematical reasoning", "prompt", "Answer of the calculation: 25.5 since 20 + 5.5 = 25.5") is True
    assert evaluator.evaluate("mathematical reasoning", "prompt", "the answer should be 42 since 40 + 2 = 42") is True
    assert evaluator.evaluate("mathematical reasoning", "prompt", "ans: the value is -12 since -10 - 2 = -12") is True

    # Last sentence has no digits, but second-to-last sentence has digits and exactly 1 sequence
    ans3 = "The result is 42.\nTherefore, we are finished."
    assert evaluator.evaluate("mathematical reasoning", "prompt", ans3) is True
    
    # No digits anywhere (fails)
    ans4 = "The answer is correct."
    assert evaluator.evaluate("mathematical reasoning", "prompt", ans4) is False

    # Last sentence has digits, exactly 1 number sequence (floating point / negative check)
    ans_float = "At $2.40 per cup, the cost is $18.00.\nAnswer: -18.0"
    assert evaluator.evaluate("mathematical reasoning", "prompt", ans_float) is True


def test_evaluator_ner():
    prompt = "Angela Merkel met with representatives of Siemens in Berlin on 12 January 2020."
    
    # 1. Exact match
    ans1 = "person: Angela Merkel\norganization: Siemens\nlocation: Berlin\ndate: 12 January 2020"
    passed, corrected = evaluator.evaluate_and_correct("named entity recognition", prompt, ans1)
    assert passed is True
    assert corrected == ans1
    
    # 2. Case variations and label mapping
    ans2 = "Person Name: angela merkel\nOrg: siemens\nLoc: berlin\nDate: 12 january 2020"
    passed, corrected = evaluator.evaluate_and_correct("named entity recognition", prompt, ans2)
    assert passed is True
    assert "person: Angela Merkel" in corrected
    assert "organization: Siemens" in corrected
    assert "location: Berlin" in corrected
    assert "date: 12 January 2020" in corrected
    
    # 3. Typos and markdown formatting
    ans3 = "- person: **Angela Merkl**\n- org: Siemens Corp"
    passed, corrected = evaluator.evaluate_and_correct("named entity recognition", prompt, ans3)
    assert passed is True
    assert "person: Angela Merkel" in corrected
    assert "organization: Siemens" in corrected

    # 4. Closest string match (e.g. prompt has 'Tim Cook', answer has 'timothy cook')
    prompt_tim = "Tim Cook is the CEO of Apple."
    ans_tim = "Person Name: timothy cook\nOrganization: Apple"
    passed, corrected = evaluator.evaluate_and_correct("named entity recognition", prompt_tim, ans_tim)
    assert passed is True
    assert "person: Tim Cook" in corrected
    assert "organization: Apple" in corrected




def test_chat_local_none_params(monkeypatch):
    import llm_client
    
    payloads = []
    def mock_post_request(url, headers, payload, timeout=90, max_retries=3):
        payloads.append(payload)
        # return a dict mapping OpenAI expected choices or compatible response
        return {"choices": [{"message": {"content": "dummy"}}]}
        
    monkeypatch.setattr(llm_client, "_post_request", mock_post_request)
    
    # Call chat_local with None values
    llm_client.chat_local(model="test_model", messages=[], max_tokens=None, temperature=None)
    
    assert len(payloads) == 1
    payload = payloads[0]
    assert "n_predict" not in payload
    assert "temperature" not in payload
    
    # Call with non-None values
    llm_client.chat_local(model="test_model", messages=[], max_tokens=100, temperature=0.5)
    assert len(payloads) == 2
    payload_2 = payloads[1]
    assert payload_2["n_predict"] == 100
    assert payload_2["temperature"] == 0.5


def test_gemma_parser_format_prompt():
    import gemma_parser
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there!"},
        {"role": "user", "content": "How are you?"}
    ]
    
    # Test with thinking enabled
    prompt_with_think = gemma_parser.format_gemma_4_prompt(messages, enable_thinking=True)
    assert "<|turn>system\n<|think|>\nYou are helpful.\n<turn|>" in prompt_with_think
    assert "<|turn>user\nHello<turn|>" in prompt_with_think
    assert "<|turn>model\nHi there!<turn|>" in prompt_with_think
    assert "<|turn>user\nHow are you?<turn|>" in prompt_with_think
    assert prompt_with_think.endswith("<|turn>model\n")

    # Test with thinking disabled
    prompt_no_think = gemma_parser.format_gemma_4_prompt(messages, enable_thinking=False)
    assert "<|turn>system\nYou are helpful.\n<turn|>" in prompt_no_think
    assert "<|think|>" not in prompt_no_think
    
    # Test without system message
    messages_no_sys = [
        {"role": "user", "content": "Hello"}
    ]
    prompt_no_sys = gemma_parser.format_gemma_4_prompt(messages_no_sys, enable_thinking=False)
    assert "<|turn>system" not in prompt_no_sys
    assert "<|turn>user\nHello<turn|>\n<|turn>model\n" in prompt_no_sys


def test_gemma_parser_parse_output():
    import gemma_parser
    
    # Case 1: Channel thought tags
    text_1 = "<|channel>thought\nThinking hard...\n<channel|>\nHello, user!"
    res_1 = gemma_parser.parse_gemma_4_output(text_1)
    assert res_1["reasoning_content"] == "Thinking hard..."
    assert res_1["content"] == "Hello, user!"
    
    # Case 2: Think tag
    text_2 = "<|think|>\nStill thinking...\n<turn|>\nHi there"
    res_2 = gemma_parser.parse_gemma_4_output(text_2)
    assert res_2["reasoning_content"] == "Still thinking..."
    assert res_2["content"] == "Hi there"
    
    # Case 3: Markdown thought tags
    text_3 = "<thought>\nThought text\n</thought>\nAnswer text"
    res_3 = gemma_parser.parse_gemma_4_output(text_3)
    assert res_3["reasoning_content"] == "Thought text"
    assert res_3["content"] == "Answer text"
    
    # Case 4: No thought tags
    text_4 = "Straight answer only."
    res_4 = gemma_parser.parse_gemma_4_output(text_4)
    assert res_4["reasoning_content"] is None
    assert res_4["content"] == "Straight answer only."
    
    # Case 5: Unfinished thought
    text_5 = "<|channel>thought\nStarted thinking but cut off..."
    res_5 = gemma_parser.parse_gemma_4_output(text_5)
    assert res_5["reasoning_content"] == "Started thinking but cut off..."
    assert res_5["content"] == "Started thinking but cut off..."

    # Case 6: Channel variation with model closing tag
    text_6 = "<|channel>\nSentiment: Positive\nReason: ...\nmodel\nActual answer here."
    res_6 = gemma_parser.parse_gemma_4_output(text_6)
    assert res_6["reasoning_content"] == "Sentiment: Positive\nReason: ..."
    assert res_6["content"] == "Actual answer here."


def test_gemma_parser_map_completion():
    import gemma_parser
    raw_response = {
        "model": "gemma-4",
        "tokens_evaluated": 15,
        "tokens_predicted": 25,
        "logprobs": {
            "tokens": [" Paris"],
            "token_logprobs": [-0.5314],
            "top_logprobs": [
                {" Paris": -0.5314, " Lyon": -2.7322}
            ]
        }
    }
    parsed = {
        "reasoning_content": "Thought text",
        "content": "Paris"
    }
    
    mapped = gemma_parser.map_completion_to_openai(raw_response, parsed)
    assert mapped["object"] == "chat.completion"
    assert mapped["usage"]["prompt_tokens"] == 15
    assert mapped["usage"]["completion_tokens"] == 25
    choice = mapped["choices"][0]
    assert choice["message"]["role"] == "assistant"
    assert choice["message"]["content"] == "Paris"
    assert choice["message"]["reasoning_content"] == "Thought text"
    
    # Check logprobs content mapping
    lp_content = choice["logprobs"]["content"]
    assert len(lp_content) == 1
    assert lp_content[0]["token"] == " Paris"
    assert lp_content[0]["logprob"] == -0.5314
    top_lp = lp_content[0]["top_logprobs"]
    # Dictsort guarantees Lyon is second because L is before P (or depending on sort, let's just search)
    tokens = [t["token"] for t in top_lp]
    assert " Paris" in tokens
    assert " Lyon" in tokens

    # Test native completion_probabilities format
    raw_response_native = {
        "model": "gemma-4",
        "tokens_evaluated": 10,
        "tokens_predicted": 20,
        "completion_probabilities": [
            {
                "content": " Paris",
                "probs": [
                    {"prob": 0.5877, "tok_str": " Paris"},
                    {"prob": 0.065, "tok_str": " Lyon"}
                ]
            }
        ]
    }
    mapped_native = gemma_parser.map_completion_to_openai(raw_response_native, parsed)
    assert mapped_native["object"] == "chat.completion"
    choice_native = mapped_native["choices"][0]
    lp_content_native = choice_native["logprobs"]["content"]
    assert len(lp_content_native) == 1
    assert lp_content_native[0]["token"] == " Paris"
    import math
    assert abs(lp_content_native[0]["logprob"] - math.log(0.5877)) < 1e-5
    top_lp_native = lp_content_native[0]["top_logprobs"]
    tokens_native = [t["token"] for t in top_lp_native]
    assert " Paris" in tokens_native
    assert " Lyon" in tokens_native


def test_fallback_routing(monkeypatch):
    import main
    import llm_client
    import fallback
    import time
    
    # Mock time.sleep to avoid waiting during tests
    monkeypatch.setattr(time, "sleep", lambda x: None)
    
    # 1. Test external model selection for all 8 categories
    assert fallback.get_external_model("factual information") == "gemma-4-31b-it-nvfp4"
    assert fallback.get_external_model("named entity recognition") == "gemma-4-31b-it-nvfp4"
    assert fallback.get_external_model("text summarization") == "gemma-4-31b-it-nvfp4"
    assert fallback.get_external_model("Sentiment Classification") == "gemma-4-31b-it-nvfp4"
    
    assert fallback.get_external_model("code generation") == "kimi-k2p7-code"
    assert fallback.get_external_model("code debugging") == "kimi-k2p7-code"
    
    assert fallback.get_external_model("logical/deductive reasoning") == "gemma-4-31b-it"
    assert fallback.get_external_model("mathematical reasoning") == "gemma-4-31b-it"
    
    # 2. Test Sentiment Classification uses TextBlob fallback first (no external LLM call)
    monkeypatch.setattr(main, "local_server_running", False)
    external_calls = []
    
    def mock_chat_external(model, messages, max_tokens=150, temperature=0.0, reasoning_effort=None):
        external_calls.append(model)
        return {"choices": [{"message": {"content": f"external response for {model}"}}]}
        
    monkeypatch.setattr(llm_client, "chat_external", mock_chat_external)
    
    # Call solve for sentiment classification (should use fallback first and return it)
    ans_sentiment = main.solve("I love this!", "Sentiment Classification")
    assert ans_sentiment == "positive"  # textblob result for "I love this!"
    assert len(external_calls) == 0  # No external LLM calls made because fallback succeeded
    
    # 3. Test factual information has no fallback and routes directly to external
    ans_factual = main.solve("Explain math.", "factual information")
    assert ans_factual == "external response for gemma-4-31b-it-nvfp4"
    assert len(external_calls) == 1
    assert external_calls[-1] == "gemma-4-31b-it-nvfp4"
    
    # 4. Test external retry logic on failure
    external_fail_attempts = 0
    def mock_chat_external_fail(model, messages, max_tokens=150, temperature=0.0, reasoning_effort=None):
        nonlocal external_fail_attempts
        external_fail_attempts += 1
        if external_fail_attempts == 1:
            raise RuntimeError("Temporary API Error")
        return {"choices": [{"message": {"content": "success on retry"}}]}
        
    monkeypatch.setattr(llm_client, "chat_external", mock_chat_external_fail)
    ans_retry = main.solve("Explain physics.", "factual information")
    assert ans_retry == "success on retry"
    assert external_fail_attempts == 2  # 1st fail, 2nd success
    
    # 5. Test double external failure returns empty string
    def mock_chat_external_always_fail(model, messages, max_tokens=150, temperature=0.0, reasoning_effort=None):
        raise RuntimeError("Persistent API Error")
        
    monkeypatch.setattr(llm_client, "chat_external", mock_chat_external_always_fail)
    ans_always_fail = main.solve("Explain history.", "factual information")
    assert ans_always_fail == ""


def test_gibberish_detector(monkeypatch):
    import evaluator
    import main
    import llm_client
    import time
    
    # Mock time.sleep to avoid delays
    monkeypatch.setattr(time, "sleep", lambda x: None)
    
    # 1. Test basic gibberish rules (is_gibberish, sanitize_unprintable)
    # Valid texts should pass (is_gibberish is False)
    assert not evaluator.is_gibberish("Hello world, this is a clean sentence.")
    assert not evaluator.is_gibberish("def hello_world():\n    return 'Hello, World!'")
    assert not evaluator.is_gibberish("^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\\.[a-zA-Z]{2,}$")
    
    # Valid base64 should pass
    base64_str = "SGVsbG8gd29ybGQsIHRoaXMgaXMgYSBjbGVhbiBiYXNlNjQgc3RyaW5nIHdpdGggbW9yZSB0aGFuIDUwIGNoYXJhY3RlcnMgdG8gdGVzdCE="
    assert len(base64_str) >= 50
    assert not evaluator.is_gibberish(base64_str)
    
    # Gibberish: repeated characters (excluding separators like '-' or '=')
    assert evaluator.is_gibberish("aaaaaaaaaxxxxxx")  # repeated 'a' 9+ times
    
    # Gibberish: repeating words
    assert evaluator.is_gibberish("yes yes yes yes yes yes")
    assert evaluator.is_gibberish("code error code error code error code error")
    
    # Gibberish: vowel-less long word (>= 50 chars)
    vowel_less_long = "bcdfghjklmnpqrstvwxzbcdfghjklmnpqrstvwxzbcdfghjklmnpqrstvwxz" # length 60, 0 vowels
    assert len(vowel_less_long) >= 50
    assert evaluator.is_gibberish(vowel_less_long)
    
    # Gibberish: low alphanumeric ratio
    assert evaluator.is_gibberish("%$#@!&*()_+{}[]|")
    
    # Sanitization checks: unprintable characters replaced with space
    dirty_str = "Hello\x00World\ufffd!"
    clean_str = evaluator.sanitize_unprintable(dirty_str)
    assert clean_str == "Hello World !"
    
    # 2. Verify main.py uses gibberish detection to reject local LLM response
    monkeypatch.setattr(main, "local_server_running", True)
    
    # Mock chat_local to return gibberish
    def mock_chat_local_gibberish(model, messages, max_tokens=None, temperature=None):
        return {"choices": [{"message": {"content": "aaaaaaaaaxxxxxx"}}]}
    monkeypatch.setattr(llm_client, "chat_local", mock_chat_local_gibberish)
    
    # Mock chat_external to return a valid response when we fall back to it
    external_called = []
    def mock_chat_external_valid(model, messages, max_tokens=150, temperature=0.0, reasoning_effort=None):
        external_called.append(model)
        return {"choices": [{"message": {"content": "Answer: Valid external response"}}]}
    monkeypatch.setattr(llm_client, "chat_external", mock_chat_external_valid)
    
    # When local LLM returns gibberish, solve() should reject it and fallback to external LLM
    ans = main.solve("What is 2+2?", "factual information")
    assert ans == "Answer: Valid external response"
    assert len(external_called) == 1
    
    # 3. Verify local_llm_fallback.py handles gibberish on external calls (retry and empty string)
    monkeypatch.setattr(main, "local_server_running", False) # bypass local LLM
    
    external_calls_count = 0
    def mock_chat_external_gibberish(model, messages, max_tokens=150, temperature=0.0, reasoning_effort=None):
        nonlocal external_calls_count
        external_calls_count += 1
        return {"choices": [{"message": {"content": "aaaaaaaaaxxxxxx"}}]}
    monkeypatch.setattr(llm_client, "chat_external", mock_chat_external_gibberish)
    
    # Because external LLM returns gibberish twice, it should retry once and finally return empty string
    ans_fail = main.solve("Explain quantum theory.", "factual information")
    assert ans_fail == ""
    assert external_calls_count == 2






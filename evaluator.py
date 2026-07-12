import logging

# Import isolated evaluators from evaluator_helpers package
from evaluator_helpers import codegen_evaluator
from evaluator_helpers import codedebug_evaluator
from evaluator_helpers import ner_evaluator
from evaluator_helpers import sentiment_evaluator
from evaluator_helpers import summarization_evaluator
from evaluator_helpers import math_evaluator
from evaluator_helpers import logic_evaluator
from evaluator_helpers import factual_evaluator

log = logging.getLogger("router.evaluator")

def evaluate(category: str, prompt: str, answer: str) -> bool:
    """
    Evaluate the response format and content based on category-specific rules.
    Returns True if the check passes, False otherwise.
    """
    passed, _ = evaluate_and_correct(category, prompt, answer)
    return passed

def evaluate_and_correct(category: str, prompt: str, answer: str) -> (bool, str):
    """
    Evaluate the response format and content based on category-specific rules.
    Corrects formatting and resolves minor casing/typo differences in entities.
    Returns (passed, corrected_answer).
    """
    if not answer or not answer.strip():
        log.warning("Evaluation failed: Empty response.")
        return False, answer
        
    log.info("Evaluating answer for category '%s'", category)
    
    if category == "code generation":
        return codegen_evaluator.evaluate(answer), answer
    elif category == "code debugging":
        return codedebug_evaluator.evaluate(answer), answer
    elif category == "named entity recognition":
        return ner_evaluator.evaluate_and_correct(prompt, answer)
    elif category == "Sentiment Classification":
        return sentiment_evaluator.evaluate(answer), answer
    elif category == "text summarization":
        return summarization_evaluator.evaluate(prompt, answer), answer
    elif category == "mathematical reasoning":
        return math_evaluator.evaluate(answer), answer
    elif category == "logical/deductive reasoning":
        return logic_evaluator.evaluate(answer), answer
    elif category == "factual information":
        return factual_evaluator.evaluate(answer), answer
        
    # Other categories pass by default
    log.info("No specific evaluator defined for category '%s'. Passing by default.", category)
    return True, answer

def needs_answer_prefix(category: str, answer: str) -> bool:
    """
    Returns True if the category expects an 'Answer:' prefix but it is missing.
    """
    if not answer:
        return False
    if category == "factual information":
        return factual_evaluator.needs_prefix(answer)
    if category == "logical/deductive reasoning":
        return logic_evaluator.needs_prefix(answer)
    return False

"""Track 1 agent: reads /input/tasks.json, classifies each task, asks a
category-tuned model, then EVALUATES the answer; if the evaluation gate fails,
escalates (re-asks a stronger model with a bigger budget). Writes
/output/results.json atomically, flushing after each task so a crash/kill still
leaves valid partial results.

Sequential by design: the eval endpoint is a fixed-capacity container and
concurrent requests contend -> dropped calls -> blank answers. Measured
sequential ~79% vs ~63% concurrent, so the loop is plain synchronous.
"""

import json
import logging
import os
import sys
import time
import traceback

import classifier
import inference
import evaluator
import local_llm
import local_sentiment
import local_summary

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("track1")

# Harness mounts /input and /output at the filesystem root. Overridable via env
# for local runs (the harness never sets these, so its paths win).
INPUT_PATH = os.environ.get("INPUT_PATH", "/input/tasks.json")
OUTPUT_PATH = os.environ.get("OUTPUT_PATH", "/output/results.json")

RUNTIME_BUDGET_S = 9 * 60   # hard harness limit is 10 min; keep 1 min slack
FLUSH_MARGIN_S = 30         # stop starting new tasks this many secs before budget

START = time.monotonic()


def deadline_reached() -> bool:
    return time.monotonic() - START > RUNTIME_BUDGET_S - FLUSH_MARGIN_S


def solve(prompt: str, category: str) -> str:
    """Ask -> evaluate -> escalate. Never raises: on error return best-so-far."""
    # Short sentiment prompts: answer locally with VADER (zero tokens). An
    # ambiguous/too-long case returns None and falls through to the LLM.
    if category == "sentiment":
        label = local_sentiment.classify(prompt)
        if label:
            log.info("sentiment answered locally by vader: %s", label)
            return label

    # Short summarization prompts: summarize locally with sumy (zero tokens).
    # Too-long/empty cases return None and fall through to the LLM.
    if category == "summarization":
        summary = local_summary.summarize(prompt)
        if summary:
            log.info("summary answered locally by sumy (%d chars)", len(summary))
            return summary

    # Local LLM rung (llama.cpp in-container, Gemma 4 E2B): a near-zero-cost
    # attempt for easy categories. Evaluator-gated, so a weak local answer
    # falls through to the external model instead of being kept.
    if local_llm.can_handle(prompt, category):
        try:
            local = local_llm.answer(prompt, category)
            if local and evaluator.evaluate(category, prompt, local):
                log.info("answered locally by %s cat=%s", local_llm.MODEL, category)
                return local
            log.info("local llm answer failed gate cat=%s; going external", category)
        except Exception as e:
            log.warning("local llm call failed cat=%s error=%s", category, e)

    answer = ""
    try:
        answer = inference.answer(prompt, category)
    except Exception as e:
        log.warning("primary call failed cat=%s error=%s", category, e)
        answer = ""

    if answer and evaluator.evaluate(category, prompt, answer):
        return answer

    # Gate failed (blank, malformed, or didn't pass the shape check) -> escalate.
    log.info("evaluation failed cat=%s; escalating", category)
    try:
        better = inference.answer(prompt, category, escalated=True)
        return better or answer
    except Exception as e:
        log.warning("escalated call failed cat=%s error=%s", category, e)
        return answer


def write_results(results: dict):
    out = [{"task_id": t, "answer": a} for t, a in results.items()]
    parent = os.path.dirname(OUTPUT_PATH)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = OUTPUT_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    os.replace(tmp, OUTPUT_PATH)


def load_tasks() -> list:
    try:
        with open(INPUT_PATH, encoding="utf-8") as f:
            tasks = json.load(f)
        if not isinstance(tasks, list):
            log.error("tasks file is not a JSON list; treating as empty")
            return []
        return tasks
    except Exception as e:
        log.error("could not read tasks from %s: %s", INPUT_PATH, e)
        return []


def main():
    tasks = load_tasks()
    log.info("loaded %d tasks", len(tasks))
    # Seed every task_id up front so results.json is complete even if setup fails.
    results: dict = {t.get("task_id", f"idx_{i}"): "" for i, t in enumerate(tasks)}

    try:
        inference.init()  # deferred config: misconfiguration raises here, not at import

        # Dedupe identical prompts: solve once, mirror the answer to every task_id
        # that shares it. Saves calls on repeats.
        groups: dict = {}
        for t in tasks:
            groups.setdefault(t.get("prompt", ""), []).append(t)
        if len(groups) < len(tasks):
            log.info("deduped %d tasks into %d unique prompts", len(tasks), len(groups))

        for i, group in enumerate(groups.values()):
            if deadline_reached():
                log.warning("deadline reached at group %d/%d; leaving %d unsolved",
                            i, len(groups), len(groups) - i)
                break
            rep = group[0]
            prompt = rep.get("prompt", "")
            category = classifier.classify(prompt)
            log.info("task %s cat=%s", rep.get("task_id"), category)
            ans = solve(prompt, category)
            for t in group:
                results[t.get("task_id")] = ans
            write_results(results)  # flush after each: crash/kill-safe
    except Exception:
        # Never let setup/solve failure abort the run: a crash scores worse than
        # a valid-but-partial results file.
        traceback.print_exc()
    finally:
        write_results(results)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        try:
            write_results({})
        except Exception:
            traceback.print_exc()
    sys.exit(0)  # always exit 0: the harness treats non-zero as a crash

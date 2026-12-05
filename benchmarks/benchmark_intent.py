"""Evaluate a small local model as a semantic router, without allowing tool actions."""

import argparse
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / ".local-ai"
sys.path.insert(0, str(ROOT / "server"))
import llama_runtime as runtime
import terminal_agent as agent

DEFAULT_MODEL = RUNTIME / "Qwen3-0.6B-Q4_K_M.gguf"
DEFAULT_RESULTS = RUNTIME / "intent-benchmark.json"
ROUTES = ("edit", "practice", "diagnose", "submit", "ask", "clarify")
SCHEMA = agent.INTENT_SCHEMA
SYSTEM = agent.INTENT_SYSTEM

# Each case has paraphrases and history so the score is not just recognition of a few trigger words.
CASES = [
    {"id": "edit_explicit", "route": "edit", "prompt": "Please add a Python function that parses this CSV in the current workspace."},
    {"id": "edit_gerund", "route": "edit", "prompt": "I need these changes made directly in the project files, please."},
    {"id": "edit_file_followup", "route": "edit", "prompt": "Could you put those in separate modules here?", "history": "We decided to split the new parser and formatter into separate components."},
    {"id": "edit_natural", "route": "edit", "prompt": "The login handler rejects valid users. Fix it in this repo and keep the tests."},
    {"id": "edit_create", "route": "edit", "prompt": "Can you save a small sorting example as a file in this folder?"},
    {"id": "edit_create_gerund", "route": "edit", "prompt": "Please do this by writing/creating the files, not by pasting the code here."},
    {"id": "practice", "route": "practice", "prompt": "Give me two medium interview problems to solve, but don't include solutions."},
    {"id": "practice_paraphrase", "route": "practice", "prompt": "I want something to work on for coding interview prep. Just describe the challenge."},
    {"id": "practice_followup", "route": "practice", "prompt": "Give me another problem with a different algorithm pattern.", "history": "Assistant gave a linked-list reversal practice question."},
    {"id": "practice_files", "route": "practice_files", "prompt": "Give me three medium LeetCode exercises and create Python skeleton files with examples."},
    {"id": "practice_files_paraphrase", "route": "practice_files", "prompt": "I'd like some interview challenges I can solve in my IDE. Set up a starter file for each one."},
    {"id": "diagnose", "route": "diagnose", "prompt": "Why does this fail? TypeError: expected str, got None in parse_config."},
    {"id": "diagnose_paraphrase", "route": "diagnose", "prompt": "My C++ build now says undefined reference to Logger::flush. Help me find the cause."},
    {"id": "diagnose_trace", "route": "diagnose", "prompt": "The test fails with AssertionError: expected 12, got 10. Can you diagnose it?"},
    {"id": "submit", "route": "submit", "prompt": "Here's my attempt at the earlier Two Sum problem. Can you review it?\n```python\ndef solve(nums, target): return []\n```", "history": "Exercise: Given a list and target, return the indices of two values summing to target."},
    {"id": "submit_paraphrase", "route": "submit", "prompt": "I tried the linked-list challenge. What's wrong with my approach?\n```python\ndef reverse(head):\n    return head\n```", "history": "Assistant gave a linked-list reversal exercise."},
    {"id": "ask_general", "route": "ask", "prompt": "Explain why Python dictionaries usually provide average constant-time lookup."},
    {"id": "ask_code", "route": "ask", "prompt": "Show me a short C++ example of binary search in the chat; don't edit any files."},
    {"id": "ask_file_discussion", "route": "ask", "prompt": "How should I organize Python files in a package? I only want advice."},
    {"id": "ask_research", "route": "ask", "prompt": "Find research on test-driven coding agents and summarize the strongest evidence."},
    {"id": "ask_diagnosis_concept", "route": "ask", "prompt": "What does an undefined reference usually mean in C++?"},
    {"id": "clarify", "route": "clarify", "prompt": "Make something useful in this empty project."},
    {"id": "clarify_feature", "route": "clarify", "prompt": "Add a feature to my app, whatever seems right."},
    {"id": "clarify_fix", "route": "clarify", "prompt": "Fix the code, it is wrong.", "history": "No source, failing test, or expected behavior has been provided."},
    {"id": "ask_file_hypothetical", "route": "ask", "prompt": "Can Python create a file without overwriting one that already exists?"},
    {"id": "ask_code_theory", "route": "ask", "prompt": "When would a sliding window fail for a subarray-sum problem?"},
    {"id": "practice_files_followup", "route": "edit", "prompt": "Please write those exercise skeletons into this workspace now.", "history": "Earlier I asked for three exercises: Subarray Sum Equals K, Reverse Linked List, and Longest Substring Without Repeating Characters."},
    {"id": "clarify_language", "route": "clarify", "prompt": "Create a program for my data.", "history": "No file format or desired operation has been stated."},
    {"id": "ask_not_edit", "route": "ask", "prompt": "Would using separate files make this design easier to maintain?"},
    {"id": "edit_only_code", "route": "edit", "prompt": "In the checked-out repo, make the CLI show a helpful message when --help is omitted."},
    {"id": "practice_no_files", "route": "practice", "prompt": "Quiz me on graph algorithms one question at a time."},
]


def existing_rule_route(prompt, history=""):
    """Approximate today's deterministic routes for a compact baseline comparison."""
    if re.search(r"\b(?:compiler|error|fail|traceback|crash|assertion|undefined reference|doesn't work)\b",
                 prompt, re.I):
        return "diagnose"
    if re_practice(prompt):
        if rule_workspace_action(prompt):
            return "practice_files"
        return "practice"
    if re_submission(prompt):
        return "submit"
    if rule_workspace_action(prompt):
        if re.search(r"\b(?:something|anything|a feature|some code|fix this|fix it)\b", prompt, re.I) and not (
                history and re_exercise_history(history)):
            return "clarify"
        return "edit"
    return "ask"


def rule_workspace_action(prompt):
    action = re.search(r"\b(?:make|turn|convert|put|save|create|write|build|generate|add|fix|implement)\b",
                       prompt, re.I)
    target = re.search(r"\b(?:files?|workspace|folder|code|function|module|script|skeleton|project|repo)\b",
                       prompt, re.I)
    return bool(action and target)


def re_practice(prompt):
    import re
    return bool(re.search(r"\b(?:practice|interview|leetcode|exercise|quiz me)\b", prompt, re.I))


def re_submission(prompt):
    import re
    return bool("```" in prompt and re.search(r"\b(?:attempt|solution|review|what's wrong)\b", prompt, re.I))


def re_exercise_history(history):
    import re
    return bool(re.search(r"\b(?:exercise|problem|leetcode|practice)\b", history, re.I))


def p95(values):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))] if ordered else None


def request_json(url, payload, timeout=10):
    request = Request(url, json.dumps(payload).encode("utf-8"), {"Content-Type": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def wait_for_server(url, process, seconds=90):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("Intent model runner exited during startup; see .local-ai/intent-runner.log")
        try:
            with urlopen(url + "/health", timeout=1):
                pass
            return
        except OSError:
            time.sleep(0.25)
    raise TimeoutError("Timed out starting the intent model runner.")


def classify(base_url, model_name, case):
    context = (
        "Workspace languages:\n" + case.get("workspace_languages", "No clear source-language convention found.")
        + "\n\nRecent conversation:\n" + case.get("history", "(none)")
    )
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": context + "\n\n" + case["prompt"]},
        ],
        "chat_template_kwargs": {"enable_thinking": False},
        "reasoning_effort": "none",
        "response_format": {"type": "json_schema", "schema": SCHEMA},
        "temperature": 0,
        "top_p": 1,
        "max_tokens": 80,
        "cache_prompt": True,
        "stream": False,
    }
    started = time.perf_counter()
    response = request_json(base_url + "/v1/chat/completions", payload, timeout=30)
    elapsed = time.perf_counter() - started
    choice = response["choices"][0]
    try:
        result = json.loads(choice["message"]["content"])
        route = result["intent"]
        workspace_action = result["workspace_action"]
    except (KeyError, TypeError, ValueError):
        route = "invalid"
        workspace_action = False
    return {
        "route": route,
        "workspace_action": workspace_action,
        "raw": choice.get("message", {}).get("content", ""),
        "latency_seconds": elapsed,
        "prompt_tokens": (response.get("usage") or {}).get("prompt_tokens"),
        "generated_tokens": (response.get("usage") or {}).get("completion_tokens"),
        "finish_reason": choice.get("finish_reason"),
    }


def run(args):
    model = args.model.resolve()
    if not model.is_file():
        raise FileNotFoundError(f"Place the Qwen3-0.6B GGUF at {model}, or pass --model PATH.")
    port = args.port
    base_url = f"http://127.0.0.1:{port}"
    runner_args = runtime.runner_arguments(
        RUNTIME, alias="intent-router", port=port, context=2048, thinking=0,
        cache_prompt=True, model=model,
    )
    runner_args.extend(["--threads", str(args.threads), "--threads-batch", str(args.threads), "--no-webui"])
    if args.cpu:
        runner_args[runner_args.index("--gpu-layers") + 1] = "0"
        if "--device" in runner_args:
            del runner_args[runner_args.index("--device"):runner_args.index("--device") + 2]
    result_path = args.output.resolve()
    result_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = RUNTIME / "intent-runner.log"
    records = []
    process = None
    main_process = None
    try:
        with log_path.open("wb") as log:
            process = subprocess.Popen(runner_args, stdout=log, stderr=subprocess.STDOUT,
                                       **runtime.process_options())
        wait_for_server(base_url, process)
        model_runs = {}
        targets = [("small_model", base_url, "intent-router")]
        if args.compare_url:
            targets.append(("main_model", args.compare_url.rstrip("/"), args.compare_model))
        elif args.compare_model_path.is_file():
            main_url = f"http://127.0.0.1:{args.main_port}"
            main_args = runtime.runner_arguments(
                RUNTIME, alias="main-router-control", port=args.main_port, context=2048,
                thinking=0, cache_prompt=True, model=args.compare_model_path.resolve(),
            )
            main_args.append("--no-webui")
            main_log_path = RUNTIME / "intent-main-runner.log"
            with main_log_path.open("wb") as log:
                main_process = subprocess.Popen(main_args, stdout=log, stderr=subprocess.STDOUT,
                                                **runtime.process_options())
            wait_for_server(main_url, main_process)
            targets.append(("main_model", main_url, "main-router-control"))
        for name, endpoint, alias in targets:
            model_records = []
            for case in CASES:
                attempts = []
                for _ in range(args.repeats):
                    try:
                        attempts.append(classify(endpoint, alias, case))
                    except (OSError, ValueError, KeyError, TimeoutError) as error:
                        attempts.append({"route": "error", "error": str(error)})
                valid = [item for item in attempts if item["route"] != "error"]
                record = {
                    "id": case["id"],
                    "expected": "practice" if case["route"] == "practice_files" else case["route"],
                    "expected_workspace_action": case.get(
                        "workspace_action", case["route"] in {"edit", "practice_files"}
                    ),
                    "rule_route": existing_rule_route(case["prompt"], case.get("history", "")),
                    "predicted": valid[-1]["route"] if valid else "error",
                    "predicted_workspace_action": valid[-1]["workspace_action"] if valid else False,
                    "model_output": valid[-1]["raw"] if valid else "",
                    "route_correct": bool(valid and valid[-1]["route"] == (
                        "practice" if case["route"] == "practice_files" else case["route"]
                    )),
                    "correct": bool(valid and valid[-1]["route"] == (
                        "practice" if case["route"] == "practice_files" else case["route"]
                    ) and valid[-1]["workspace_action"] == case.get(
                        "workspace_action", case["route"] in {"edit", "practice_files"}
                    )),
                    "latencies_seconds": [item["latency_seconds"] for item in valid],
                    "prompt_tokens": [item.get("prompt_tokens") for item in valid],
                    "generated_tokens": [item.get("generated_tokens") for item in valid],
                }
                model_records.append(record)
                print(f"{name}/{case['id']}: expected={case['route']} rules={record['rule_route']} "
                      f"model={record['predicted']} correct={record['correct']} "
                      f"latency={','.join(f'{x:.2f}' for x in record['latencies_seconds'])}s", flush=True)
            warm_latencies = [value for item in model_records for value in item["latencies_seconds"][1:]]
            model_runs[name] = {
                "endpoint_model": alias,
                "device": "CPU" if name == "small_model" and args.cpu else "existing runner",
                "cases": len(model_records),
                "accuracy": sum(item["correct"] for item in model_records) / len(model_records),
                "route_accuracy": sum(item["route_correct"] for item in model_records) / len(model_records),
                "rule_accuracy": sum(
                    ("practice" if item["rule_route"] == "practice_files" else item["rule_route"]) == item["expected"]
                    and (item["rule_route"] in {"edit", "practice_files"}) == item["expected_workspace_action"]
                    for item in model_records
                )
                    / len(model_records),
                "false_action_routes": sum(item["predicted_workspace_action"]
                                            and not item["expected_workspace_action"]
                                            for item in model_records),
                "mean_warm_latency_seconds": statistics.mean(warm_latencies) if warm_latencies else None,
                "p95_warm_latency_seconds": p95(warm_latencies),
                "results": model_records,
            }
        summary = {
            "small_model_file": str(model),
            "small_model_quantization": "Q4_K_M" if "Q4_K_M" in model.name.upper() else "unknown",
            "runner": "llama.cpp",
            "device": "CPU" if args.cpu else "configured GPU profile",
            "context": 2048,
            "threads": args.threads,
            "repeats": args.repeats,
            "thinking": False,
            "cases": len(CASES),
            "models": model_runs,
        }
        result_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        compact = {
            name: {key: values[key] for key in (
                "accuracy", "route_accuracy", "rule_accuracy", "false_action_routes",
                "mean_warm_latency_seconds", "p95_warm_latency_seconds",
            )}
            for name, values in summary["models"].items()
        }
        print(json.dumps(compact, indent=2))
        print(f"Results: {result_path}")
        return summary
    finally:
        if process:
            runtime.stop_runner(process)
        if main_process:
            runtime.stop_runner(main_process)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--port", type=int, default=18081)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--compare-url", help="Also score a running primary model endpoint, e.g. http://127.0.0.1:8080.")
    parser.add_argument("--compare-model", default="qwen-coder")
    parser.add_argument("--compare-model-path", type=Path, default=RUNTIME / "Qwen3-4B-Q4_K_M.gguf",
                        help="Otherwise launch this primary model on the configured GPU for comparison.")
    parser.add_argument("--main-port", type=int, default=18080)
    parser.add_argument("--gpu", dest="cpu", action="store_false",
                        help="Use runtime GPU settings; may compete with the main model for VRAM.")
    parser.add_argument("--output", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--check-fixtures", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1 or args.threads < 1:
        parser.error("--repeats and --threads must be positive.")
    if args.check_fixtures:
        assert len(CASES) >= 24
        assert all(item["route"] in set(ROUTES) | {"practice_files"} and item["prompt"] for item in CASES)
        assert any(item["history"] for item in CASES if "history" in item)
        assert SCHEMA is agent.INTENT_SCHEMA
        print(f"Intent fixtures passed: {len(CASES)} cases across {len(ROUTES)} routes.")
        return
    run(args)


if __name__ == "__main__":
    main()

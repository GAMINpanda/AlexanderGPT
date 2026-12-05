"""Compare text and JSON task envelopes for local structured request interpretation."""

import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / ".local-ai"
sys.path.insert(0, str(ROOT / "server"))
import llama_runtime as runtime

DEFAULT_SMALL = RUNTIME / "Qwen3-0.6B-Q4_K_M.gguf"
DEFAULT_MAIN = RUNTIME / "Qwen3-4B-Q4_K_M.gguf"
DEFAULT_OUTPUT = RUNTIME / "task-spec-benchmark.json"

FIELDS = {
    "intent": ["explain", "code", "edit", "diagnose", "practice", "submit", "research", "clarify", "general"],
    "domain": ["programming", "research", "general"],
    "response_length": ["short", "medium", "long"],
    "technical_depth": ["beginner", "intermediate", "advanced"],
    "provide_code": "boolean",
    "requires_research": "boolean",
    "requires_clarification": "boolean",
}
SCHEMA = {
    "type": "object",
    "properties": {name: ({"type": "string", "enum": values} if isinstance(values, list)
                   else {"type": values}) for name, values in FIELDS.items()},
    "required": list(FIELDS),
    "additionalProperties": False,
}
SYSTEM = (
    "Classify the user's request into a compact task profile. Do not answer the request or perform actions. "
    "Use the recent conversation only to resolve references. intent is the requested outcome; domain is its "
    "subject area. response_length is the requested or useful answer size. technical_depth is the level the "
    "user asks for or the task requires. provide_code is true only when code should appear in the response or "
    "be created as a requested artifact. requires_research is true for an explicit request to search the web, "
    "cite research, or verify time-sensitive/uncertain facts. requires_clarification is true only when an "
    "essential choice or requirement is missing and cannot reasonably be inferred from the request/history. "
    "Choose clarify for that case. Return only the required schema."
)

# Hand-labeled cases span direct coding, programming help, research, general questions,
# conversation references, and requests where clarification or a side effect matters.
CASES = [
    {"id": "explain_dict", "request": "Explain why Python dictionaries usually provide average constant-time lookup.",
     "history": "", "expected": {"intent": "explain", "domain": "programming", "response_length": "medium", "technical_depth": "advanced", "provide_code": False, "requires_research": False, "requires_clarification": False}},
    {"id": "code_cpp", "request": "Show me a short C++ example of binary search in chat; do not edit files.",
     "history": "", "expected": {"intent": "code", "domain": "programming", "response_length": "short", "technical_depth": "intermediate", "provide_code": True, "requires_research": False, "requires_clarification": False}},
    {"id": "edit_rust", "request": "Create a Rust module here that lists project files, with a small test.",
     "history": "Workspace has a Cargo.toml and src/main.rs.", "expected": {"intent": "edit", "domain": "programming", "response_length": "short", "technical_depth": "intermediate", "provide_code": True, "requires_research": False, "requires_clarification": False}},
    {"id": "edit_vague", "request": "Make something useful in this empty project.",
     "history": "", "expected": {"intent": "clarify", "domain": "programming", "response_length": "short", "technical_depth": "intermediate", "provide_code": False, "requires_research": False, "requires_clarification": True}},
    {"id": "diagnose_trace", "request": "The test fails with AssertionError: expected 12, got 10. Can you diagnose it?",
     "history": "", "expected": {"intent": "diagnose", "domain": "programming", "response_length": "medium", "technical_depth": "intermediate", "provide_code": False, "requires_research": False, "requires_clarification": False}},
    {"id": "diagnose_cpp", "request": "My C++ build says undefined reference to Logger::flush. Help me find the cause.",
     "history": "", "expected": {"intent": "diagnose", "domain": "programming", "response_length": "medium", "technical_depth": "advanced", "provide_code": False, "requires_research": False, "requires_clarification": False}},
    {"id": "practice", "request": "Give me two medium interview problems to solve, without solutions.",
     "history": "", "expected": {"intent": "practice", "domain": "programming", "response_length": "medium", "technical_depth": "intermediate", "provide_code": False, "requires_research": False, "requires_clarification": False}},
    {"id": "practice_files", "request": "Give me three medium LeetCode exercises and create Python skeleton files with examples.",
     "history": "", "expected": {"intent": "practice", "domain": "programming", "response_length": "long", "technical_depth": "intermediate", "provide_code": True, "requires_research": False, "requires_clarification": False}},
    {"id": "submit", "request": "I tried the linked-list challenge. What's wrong with my approach?",
     "history": "Assistant gave a linked-list reversal exercise.", "expected": {"intent": "submit", "domain": "programming", "response_length": "medium", "technical_depth": "intermediate", "provide_code": False, "requires_research": False, "requires_clarification": False}},
    {"id": "research_explicit", "request": "Find recent research on test-driven coding agents and summarize the strongest evidence with links.",
     "history": "", "expected": {"intent": "research", "domain": "research", "response_length": "long", "technical_depth": "advanced", "provide_code": False, "requires_research": True, "requires_clarification": False}},
    {"id": "research_current", "request": "What is the latest stable Python release? Please verify online.",
     "history": "", "expected": {"intent": "research", "domain": "general", "response_length": "short", "technical_depth": "beginner", "provide_code": False, "requires_research": True, "requires_clarification": False}},
    {"id": "general_greeting", "request": "Hi, can you help me think through a problem?",
     "history": "", "expected": {"intent": "general", "domain": "general", "response_length": "short", "technical_depth": "beginner", "provide_code": False, "requires_research": False, "requires_clarification": False}},
    {"id": "general_advice", "request": "How should I organize my week so I can study after work?",
     "history": "", "expected": {"intent": "general", "domain": "general", "response_length": "medium", "technical_depth": "beginner", "provide_code": False, "requires_research": False, "requires_clarification": False}},
    {"id": "explain_algorithm", "request": "When would a sliding window fail for a subarray-sum problem? Keep it concise.",
     "history": "", "expected": {"intent": "explain", "domain": "programming", "response_length": "short", "technical_depth": "advanced", "provide_code": False, "requires_research": False, "requires_clarification": False}},
    {"id": "code_simple", "request": "Write a tiny Python function that returns the larger of two numbers.",
     "history": "", "expected": {"intent": "code", "domain": "programming", "response_length": "short", "technical_depth": "beginner", "provide_code": True, "requires_research": False, "requires_clarification": False}},
    {"id": "ask_code_theory", "request": "What does an undefined reference usually mean in C++? Explain the linker stage too.",
     "history": "", "expected": {"intent": "explain", "domain": "programming", "response_length": "medium", "technical_depth": "advanced", "provide_code": False, "requires_research": False, "requires_clarification": False}},
    {"id": "clarify_feature", "request": "Add a feature to my app, whatever seems right.",
     "history": "", "expected": {"intent": "clarify", "domain": "programming", "response_length": "short", "technical_depth": "intermediate", "provide_code": False, "requires_research": False, "requires_clarification": True}},
    {"id": "edit_followup", "request": "Please write those exercise skeletons into this workspace now.",
     "history": "Earlier I asked for three exercises: Subarray Sum Equals K, Reverse Linked List, and Longest Substring Without Repeating Characters.", "expected": {"intent": "edit", "domain": "programming", "response_length": "medium", "technical_depth": "intermediate", "provide_code": True, "requires_research": False, "requires_clarification": False}},
    {"id": "research_explain", "request": "Explain what CAKE proposes. Search for the paper and distinguish its claims from your interpretation.",
     "history": "", "expected": {"intent": "research", "domain": "research", "response_length": "medium", "technical_depth": "advanced", "provide_code": False, "requires_research": True, "requires_clarification": False}},
    {"id": "ask_no_research", "request": "Can Python create a file without overwriting one that already exists?",
     "history": "", "expected": {"intent": "explain", "domain": "programming", "response_length": "short", "technical_depth": "intermediate", "provide_code": False, "requires_research": False, "requires_clarification": False}},
]


def request_json(url, payload, timeout=45):
    request = Request(url, json.dumps(payload).encode("utf-8"), {"Content-Type": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def wait_for_server(url, process, seconds=90):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("Model runner exited during startup; inspect task-spec-runner logs.")
        try:
            with urlopen(url + "/health", timeout=1):
                return
        except OSError:
            time.sleep(0.25)
    raise TimeoutError("Timed out waiting for llama-server.")


def build_input(case, input_format):
    values = {"user_request": case["request"], "recent_conversation": case["history"] or "(none)"}
    if input_format == "json":
        return json.dumps(values, ensure_ascii=False, separators=(",", ":"))
    return f"Recent conversation:\n{values['recent_conversation']}\n\nUser request:\n{values['user_request']}"


def classify(base_url, model_name, case, input_format):
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": build_input(case, input_format)},
        ],
        "chat_template_kwargs": {"enable_thinking": False},
        "reasoning_effort": "none",
        "response_format": {"type": "json_schema", "schema": SCHEMA},
        "temperature": 0,
        "top_p": 1,
        "max_tokens": 100,
        "cache_prompt": True,
        "stream": False,
    }
    started = time.perf_counter()
    response = request_json(base_url + "/v1/chat/completions", payload)
    elapsed = time.perf_counter() - started
    choice = response["choices"][0]
    try:
        parsed = json.loads(choice["message"]["content"])
        valid = set(parsed) == set(FIELDS) and all(
            parsed[key] in values if isinstance(values, list) else isinstance(parsed[key], bool)
            for key, values in FIELDS.items()
        )
    except (KeyError, TypeError, ValueError):
        parsed, valid = {}, False
    expected = case["expected"]
    field_correct = {key: bool(valid and parsed.get(key) == expected[key]) for key in FIELDS}
    return {
        "input_format": input_format,
        "valid_schema": valid,
        "field_correct": field_correct,
        "exact_correct": valid and all(field_correct.values()),
        "prediction": parsed,
        "latency_seconds": elapsed,
        "prompt_tokens": (response.get("usage") or {}).get("prompt_tokens"),
        "generated_tokens": (response.get("usage") or {}).get("completion_tokens"),
        "finish_reason": choice.get("finish_reason"),
    }


def run_model(model_path, alias, port, cpu, threads, repeats, cases):
    model_path = model_path.resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")
    base_url = f"http://127.0.0.1:{port}"
    runner_args = runtime.runner_arguments(
        RUNTIME, alias=alias, port=port, context=2048, thinking=0,
        cache_prompt=True, model=model_path,
    )
    runner_args.extend(["--threads", str(threads), "--threads-batch", str(threads), "--no-webui"])
    if cpu:
        index = runner_args.index("--gpu-layers")
        runner_args[index + 1] = "0"
        if "--device" in runner_args:
            index = runner_args.index("--device")
            del runner_args[index:index + 2]
    log_path = RUNTIME / f"{alias}-runner.log"
    results = {fmt: [] for fmt in ("text", "json")}
    process = None
    try:
        with log_path.open("wb") as log:
            process = subprocess.Popen(runner_args, stdout=log, stderr=subprocess.STDOUT,
                                       **runtime.process_options())
        wait_for_server(base_url, process)
        # Interleave formats to reduce warm-up/order bias while preserving the same fixed case order.
        for case in cases:
            for input_format in ("text", "json"):
                attempts = []
                for _ in range(repeats):
                    try:
                        attempts.append(classify(base_url, alias, case, input_format))
                    except (OSError, ValueError, KeyError, TimeoutError) as error:
                        attempts.append({"error": str(error), "valid_schema": False, "exact_correct": False,
                                         "field_correct": {key: False for key in FIELDS}})
                results[input_format].append({"id": case["id"], "expected": case["expected"],
                                              "attempts": attempts})
                valid = [a for a in attempts if "error" not in a]
                last = valid[-1] if valid else {}
                print(f"{alias}/{input_format}/{case['id']}: exact={last.get('exact_correct', False)} "
                      f"schema={last.get('valid_schema', False)} latency={last.get('latency_seconds', 0):.2f}s",
                      flush=True)
    finally:
        if process:
            runtime.stop_runner(process)
    summary = {}
    for input_format, records in results.items():
        attempts = [attempt for record in records for attempt in record["attempts"] if "error" not in attempt]
        field_scores = {
            field: sum(attempt["field_correct"][field] for attempt in attempts) / len(attempts)
            if attempts else 0.0 for field in FIELDS
        }
        latency = [attempt["latency_seconds"] for attempt in attempts]
        input_tokens = [attempt["prompt_tokens"] for attempt in attempts if attempt["prompt_tokens"] is not None]
        output_tokens = [attempt["generated_tokens"] for attempt in attempts if attempt["generated_tokens"] is not None]
        summary[input_format] = {
            "cases": len(records), "attempts": len(attempts),
            "schema_valid_rate": sum(attempt["valid_schema"] for attempt in attempts) / len(attempts) if attempts else 0,
            "exact_accuracy": sum(attempt["exact_correct"] for attempt in attempts) / len(attempts) if attempts else 0,
            "field_accuracy": field_scores,
            "mean_latency_seconds": statistics.mean(latency) if latency else None,
            "mean_prompt_tokens": statistics.mean(input_tokens) if input_tokens else None,
            "mean_generated_tokens": statistics.mean(output_tokens) if output_tokens else None,
            "results": records,
        }
    return {"model": str(model_path), "device": "CPU" if cpu else "configured GPU profile",
            "context": 2048, "threads": threads, "repeats": repeats, "formats": summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--small-model", type=Path, default=DEFAULT_SMALL)
    parser.add_argument("--main-model", type=Path, default=DEFAULT_MAIN)
    parser.add_argument("--small-port", type=int, default=18081)
    parser.add_argument("--main-port", type=int, default=18080)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--small-only", action="store_true")
    parser.add_argument("--main-only", action="store_true")
    parser.add_argument("--check-fixtures", action="store_true")
    args = parser.parse_args()
    if args.check_fixtures:
        assert len(CASES) >= 20
        assert all(set(case["expected"]) == set(FIELDS) for case in CASES)
        assert all(case["expected"]["requires_clarification"] == (case["expected"]["intent"] == "clarify")
                   for case in CASES)
        print(f"Task-spec fixtures passed: {len(CASES)} cases, {len(FIELDS)} fields, text/JSON envelope variants.")
        return
    if args.repeats < 1 or args.threads < 1:
        parser.error("--repeats and --threads must be positive")
    if args.small_only and args.main_only:
        parser.error("--small-only and --main-only cannot be combined")
    summaries = {}
    if not args.main_only:
        summaries["qwen3_0_6b"] = run_model(args.small_model, "task-spec-small", args.small_port,
                                            True, args.threads, args.repeats, CASES)
    if not args.small_only:
        summaries["qwen3_4b"] = run_model(args.main_model, "task-spec-main", args.main_port,
                                          False, args.threads, args.repeats, CASES)
    report = {"experiment": "natural-language text envelope vs JSON envelope",
              "output_schema": SCHEMA, "case_count": len(CASES), "models": summaries}
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for model, data in summaries.items():
        print(f"{model}: " + json.dumps({fmt: {key: value for key, value in summary.items()
                                                   if key != "results"}
                                                for fmt, summary in data["formats"].items()}, indent=2))
    print(f"Results: {output}")


if __name__ == "__main__":
    main()

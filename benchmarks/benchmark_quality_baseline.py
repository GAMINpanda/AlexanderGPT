"""Equal-evidence Qwen direct-call vs terminal-agent task-quality benchmark."""

import argparse
import ast
from contextlib import ExitStack
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import urlopen
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
import terminal_agent as agent


FILES = {
    "README.md": "# Sample services\nA small Python service and C++ logger.\n",
    "src/__init__.py": "",
    "src/auth.py": (
        "def login_handler(username, password):\n"
        "    if not username or not password:\n"
        "        return {\"status\": \"invalid\"}\n"
        "    return {\"status\": \"ok\", \"user\": username}\n"
    ),
    "src/pricing.py": (
        "def calculate_total(price, discount):\n"
        "    if price < 0 or discount < 0:\n"
        "        raise ValueError(\"Amounts must be non-negative\")\n"
        "    return price + discount\n"
    ),
    "tests/__init__.py": "",
    "tests/test_pricing.py": (
        "import unittest\nfrom src.pricing import calculate_total\n\n"
        "class PricingTests(unittest.TestCase):\n"
        "    def test_discount_is_subtracted(self):\n"
        "        self.assertEqual(calculate_total(100, 10), 90)\n\n"
        "    def test_zero_amounts(self):\n"
        "        self.assertEqual(calculate_total(0, 0), 0)\n\n"
        "    def test_negative_amount_is_rejected(self):\n"
        "        with self.assertRaises(ValueError):\n"
        "            calculate_total(-1, 0)\n"
    ),
    "include/logger.hpp": (
        "#pragma once\nclass Logger {\npublic:\n    void flush();\n};\n"
    ),
    "src/logger.cpp": (
        '#include "logger.hpp"\n'
        "void Logger::flush() {}\n"
    ),
    "src/main.cpp": (
        '#include "logger.hpp"\nint main() { Logger logger; logger.flush(); }\n'
    ),
    "CMakeLists.txt": (
        "cmake_minimum_required(VERSION 3.16)\nproject(sample)\n"
        "add_executable(sample src/main.cpp)\n"
    ),
}

TASKS = {
    "simple_explanation": {
        "kind": "answer",
        "prompt": "In one short sentence, what does a stack do in programming?",
        "checks": (r"last in.{0,8}first out|LIFO",),
    },
    "general_explanation": {
        "kind": "answer",
        "prompt": "Why is binary search O(log n), and what condition does its input need to satisfy?",
        "checks": (r"sorted", r"halve|half|halves", r"log\s*n|logarithmic"),
    },
    "repository_navigation": {
        "kind": "answer",
        "prompt": "Where is login_handler defined, and what does it return for missing credentials and for a valid username?",
        "checks": (r"src[/\\]auth\.py", r"login_handler", r"invalid", r"status.{0,12}ok|ok.{0,12}status", r"user"),
        "query": "Find login_handler and explain its behavior.",
    },
    "python_diagnosis": {
        "kind": "answer",
        "prompt": (
            "A test expects calculate_total(100, 10) to be 90 but gets 110. Diagnose the likely cause from the code "
            "and suggest the smallest useful next check. Do not edit files."
        ),
        "checks": (r"pricing\.py", r"price\s*\+\s*discount|addition|add(?:s|ing)", r"subtract|minus|price\s*-\s*discount"),
        "query": "Diagnose calculate_total test expects 90 but actual result 110.",
    },
    "cpp_linker_diagnosis": {
        "kind": "answer",
        "prompt": (
            "The linker reports an undefined reference to Logger::flush(), although the header declares it and "
            "src/logger.cpp defines it. What is the most likely project-level cause here, and what should I check next?"
        ),
        "checks": (r"logger\.cpp", r"cmake|build|target", r"compile|link|include|add_executable"),
        "query": "Logger::flush undefined reference implementation source CMake target build.",
    },
    "verified_edit": {
        "kind": "edit",
        "prompt": (
            "Fix calculate_total in src/pricing.py so discount is subtracted from price. Keep the signature and "
            "negative-amount validation. Make the existing tests pass."
        ),
        "checks": (),
    },
}

# Evaluation-only gold routes. This arm measures downstream workflow cost when
# routing is perfect; it is an oracle upper bound, not a deployable router.
ORACLE_ROUTES = {
    "simple_explanation": {
        "intent": "ask", "task": "", "question": "", "workspace_action": False,
        "workspace_lookup": "none", "language": "", "add_test": False,
    },
    "general_explanation": {
        "intent": "ask", "task": "", "question": "", "workspace_action": False,
        "workspace_lookup": "none", "language": "", "add_test": False,
    },
    "repository_navigation": {
        "intent": "ask", "task": "", "question": "", "workspace_action": False,
        "workspace_lookup": "search", "language": "Python", "add_test": False,
    },
    "python_diagnosis": {
        "intent": "diagnose", "task": "Diagnose calculate_total test failure.", "question": "",
        "workspace_action": False, "workspace_lookup": "search", "language": "Python", "add_test": False,
    },
    "cpp_linker_diagnosis": {
        "intent": "diagnose", "task": "Diagnose Logger::flush linker failure.", "question": "",
        "workspace_action": False, "workspace_lookup": "search", "language": "C++", "add_test": False,
    },
    "verified_edit": {
        "intent": "edit", "task": TASKS["verified_edit"]["prompt"], "question": "",
        "workspace_action": True, "workspace_lookup": "search", "language": "Python", "add_test": False,
    },
}

DIRECT_EDIT_SCHEMA = {
    "type": "object",
    "properties": {
        "path": {"type": "string", "enum": ["src/pricing.py"]},
        "content": {"type": "string"},
    },
    "required": ["path", "content"],
    "additionalProperties": False,
}


class Meter:
    def __init__(self, seed):
        self.seed = seed
        self.calls = []
        self.original_complete = agent.chat.complete
        self.original_backend = agent.chat.backend
        self.stack = ExitStack()
        self.stack.enter_context(patch.object(agent.chat, "complete", self.complete))
        self.stack.enter_context(patch.object(agent.chat, "backend", self.backend))

    def complete(self, messages, **kwargs):
        started = monotonic()
        result, metrics = self.original_complete(messages, **kwargs)
        self.calls.append({
            "input_tokens": metrics.get("prompt_tokens"),
            "generated_tokens": metrics.get("generated_tokens"),
            "seconds": round(monotonic() - started, 3),
            "prompt": messages,
            "response": result.get("message", {}).get("content", ""),
        })
        return result, metrics

    def backend(self, path, payload):
        if path == "/v1/chat/completions":
            payload = {**payload, "seed": self.seed, "cache_prompt": False}
        return self.original_backend(path, payload)

    def close(self):
        self.stack.close()

    def totals(self):
        return {
            "calls": len(self.calls),
            "input_tokens": sum(row["input_tokens"] or 0 for row in self.calls),
            "generated_tokens": sum(row["generated_tokens"] or 0 for row in self.calls),
            "model_seconds": round(sum(row["seconds"] for row in self.calls), 3),
            "call_details": self.calls,
        }


def make_workspace(path):
    path.mkdir(parents=True)
    for name, content in FILES.items():
        target = path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8", newline="\n")
    subprocess.run(["git", "init", "-q", str(path)], check=True, stdin=subprocess.DEVNULL, timeout=15)
    return agent.Workspace(path)


def run_tests(root):
    return subprocess.run([sys.executable, "-E", "-B", "-m", "unittest", "-v"], cwd=root,
                          stdin=subprocess.DEVNULL, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=30)


def score_answer(task, answer):
    checks = task["checks"]
    present = [bool(re.search(pattern, answer, re.I | re.S)) for pattern in checks]
    return {"passed": bool(present) and all(present), "checks_passed": sum(present),
            "checks_total": len(present), "check_results": dict(zip(checks, present))}


def source_evidence(root):
    return "\n\n".join(
        f"--- {name}\n{(root / name).read_text(encoding='utf-8')}" for name in sorted(FILES)
    )


def raw_answer(workspace, task, seed, meter):
    task_text = task["prompt"]
    prompt = task_text
    if task.get("query"):
        prompt += "\n\nRepository evidence (same files supplied to both arms):\n" + source_evidence(workspace.root)
    messages = [
        {"role": "system", "content": (
            "Answer the user's programming request directly. Use supplied source as evidence, preserve exact "
            "names and behavior, and do not claim to have run code. Be concise."
        )},
        {"role": "user", "content": prompt},
    ]
    choice, _ = agent.chat.complete(messages, thinking=False, limit=256)
    answer = choice.get("message", {}).get("content", "")
    return answer, score_answer(task, answer)


def raw_edit(workspace, task):
    target = "src/pricing.py"
    source = (workspace.root / target).read_text(encoding="utf-8")
    tests = (workspace.root / "tests/test_pricing.py").read_text(encoding="utf-8")
    messages = [
        {"role": "system", "content": (
            "Make the requested Python change. Return the complete updated contents of the target file as JSON. "
            "Preserve all other behavior and the public API. Do not claim tests passed unless you have their output."
        )},
        {"role": "user", "content": (
            f"Task: {task['prompt']}\n\nRepository evidence (same files supplied to both arms):\n"
            f"{source_evidence(workspace.root)}\n\nTarget file: {target}\n{source}\n\nExisting tests:\n{tests}"
        )},
    ]
    choice, _ = agent.chat.complete(messages, thinking=False, limit=512, schema=DIRECT_EDIT_SCHEMA)
    proposal = json.loads(choice.get("message", {}).get("content", "{}"))
    if proposal.get("path") != target or not isinstance(proposal.get("content"), str):
        return {"proposal_valid": False, "test_passed": False, "preservation_passed": False}
    (workspace.root / target).write_text(proposal["content"], encoding="utf-8", newline="\n")
    suite = run_tests(workspace.root)
    repaired = False
    if suite.returncode:
        current = (workspace.root / target).read_text(encoding="utf-8")
        retry_messages = [*messages,
                          {"role": "assistant", "content": json.dumps(proposal)},
                          {"role": "user", "content": (
                              "The tests failed. Correct the complete file using this exact test output:\n"
                              + suite.stderr[-1800:] + "\nCurrent file:\n" + current
                          )}]
        choice, _ = agent.chat.complete(retry_messages, thinking=False, limit=512, schema=DIRECT_EDIT_SCHEMA)
        proposal = json.loads(choice.get("message", {}).get("content", "{}"))
        repaired = True
        if proposal.get("path") == target and isinstance(proposal.get("content"), str):
            (workspace.root / target).write_text(proposal["content"], encoding="utf-8", newline="\n")
            suite = run_tests(workspace.root)
    test_names = agent.language_for_path("tests/test_pricing.py").test_functions(
        ast.parse((workspace.root / "tests/test_pricing.py").read_text(encoding="utf-8"))
    )
    return {"proposal_valid": proposal.get("path") == target and isinstance(proposal.get("content"), str),
            "test_passed": suite.returncode == 0, "preservation_passed": len(test_names) == 3,
            "repair_used": repaired, "test_output": suite.stderr[-1800:]}


def run_case(workspace_path, variant, case_name, seed):
    workspace = make_workspace(workspace_path)
    task = TASKS[case_name]
    meter = Meter(seed)
    started = monotonic()
    result = {"variant": variant, "task": case_name, "passed": False}
    try:
        if variant == "raw_qwen":
            if task["kind"] == "edit":
                outcome = raw_edit(workspace, task)
                result.update(outcome)
                result["passed"] = all(outcome.get(key) for key in
                                       ("proposal_valid", "test_passed", "preservation_passed"))
            else:
                answer, score = raw_answer(workspace, task, seed, meter)
                result.update(score)
                result["answer"] = answer
        else:
            client = agent.Session(
                workspace,
                [sys.executable, "-E", "-B", "-m", "unittest", "-v"],
                agent.ChatMemory(workspace.root / ".quality-history.sqlite3"),
                f"quality-{case_name}-{seed}",
            )
            client.selective_assistance = variant == "selective_agent"
            if variant == "oracle_route":
                client.classify_intent = lambda _prompt, _diagnostic: dict(ORACLE_ROUTES[case_name])
            terminal_prompt = task["prompt"]
            if task.get("query"):
                terminal_prompt += (
                    "\n\nRepository evidence (same files supplied to both arms):\n"
                    + source_evidence(workspace.root)
                )
            output = client.run(terminal_prompt)["output"]
            result["answer"] = output
            if variant == "selective_agent" and client.last_route:
                result["route"] = client.last_route["intent"]
                result["workspace_lookup"] = client.last_route["workspace_lookup"]
                result["workspace_action"] = client.last_route["workspace_action"]
                result["direct_answer_confidence"] = client.last_route["direct_answer_confidence"]
                result["direct_answer_proposed"] = bool(client.last_route["direct_answer"].strip())
                result["direct_answer_used"] = client.last_selective_shortcut
            if task["kind"] == "edit":
                pending = client.pending
                proposal_valid = bool(pending and pending.name == "src/pricing.py")
                result["proposal_valid"] = proposal_valid
                if proposal_valid:
                    client.apply(pending.id)
                    suite = client.run("/test")["output"]
                    repaired = False
                    if not suite.startswith("Test exit code 0\n") and client.last_failure:
                        retry_output = client.run("/retry")["output"]
                        pending = client.pending
                        repaired = True
                        if pending and pending.name == "src/pricing.py":
                            client.apply(pending.id)
                            suite = client.run("/test")["output"]
                    result["test_passed"] = suite.startswith("Test exit code 0\n")
                    result["repair_used"] = repaired
                    test_names = agent.language_for_path("tests/test_pricing.py").test_functions(
                        ast.parse((workspace.root / "tests/test_pricing.py").read_text(encoding="utf-8"))
                    )
                    result["preservation_passed"] = len(test_names) == 3
                    result["passed"] = all(result.get(key) for key in
                                            ("proposal_valid", "test_passed", "preservation_passed"))
                else:
                    result.update({"test_passed": False, "preservation_passed": False})
            else:
                result.update(score_answer(task, output))
        result["calls"] = len(meter.calls)
        result["input_tokens"] = sum(row["input_tokens"] or 0 for row in meter.calls)
        result["generated_tokens"] = sum(row["generated_tokens"] or 0 for row in meter.calls)
        result["model_seconds"] = round(sum(row["seconds"] for row in meter.calls), 3)
        result["elapsed_seconds"] = round(monotonic() - started, 3)
        result["call_details"] = meter.calls
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError, json.JSONDecodeError) as error:
        result["error"] = f"{type(error).__name__}: {error}"
        result["calls"] = len(meter.calls)
        result["input_tokens"] = sum(row["input_tokens"] or 0 for row in meter.calls)
        result["generated_tokens"] = sum(row["generated_tokens"] or 0 for row in meter.calls)
        result["model_seconds"] = round(sum(row["seconds"] for row in meter.calls), 3)
        result["elapsed_seconds"] = round(monotonic() - started, 3)
        result["call_details"] = meter.calls
    finally:
        meter.close()
    return result


def ensure_runner(output, context_size):
    process = None
    log = None
    try:
        with urlopen(agent.chat.BACKEND + "/health", timeout=2):
            existing = True
    except (OSError, URLError):
        existing = False
    if not existing:
        args = agent.runner_arguments(agent.chat.RUNTIME_DIR, alias=agent.chat.MODEL, port=8080,
                                      context=context_size, thinking=agent.limits.THINK,
                                      cache_ram=agent.limits.CACHE_RAM, cache_prompt=False)
        log = (output.parent / "runner.log").open("wb")
        process = subprocess.Popen([*args, "--no-webui"], stdout=log, stderr=subprocess.STDOUT,
                                   **agent.process_options())
        deadline = monotonic() + 90
        while monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f"Runner exited; inspect {output.parent / 'runner.log'}")
            try:
                with urlopen(agent.chat.BACKEND + "/health", timeout=2):
                    break
            except (OSError, URLError):
                sleep(0.5)
        else:
            raise RuntimeError(f"Runner did not start; inspect {output.parent / 'runner.log'}")
    actual = agent.runner_context(process)
    if actual != context_size:
        if process:
            agent.stop_runner(process)
        if log:
            log.close()
        raise RuntimeError(f"Benchmark needs a {context_size}-token runner; found {actual}.")
    agent.chat.CONTEXT_SIZE = agent.limits.CONTEXT = context_size
    return process, log


def summarize(runs, variants=("raw_qwen", "terminal_agent", "oracle_route")):
    summary = {}
    for variant in variants:
        rows = [row for row in runs if row["variant"] == variant]
        summary[variant] = {
            "passed": sum(bool(row.get("passed")) for row in rows),
            "attempts": len(rows),
            "mean_calls": round(sum(row.get("calls", 0) for row in rows) / max(1, len(rows)), 2),
            "mean_input_tokens": round(sum(row.get("input_tokens", 0) for row in rows) / max(1, len(rows)), 1),
            "mean_generated_tokens": round(sum(row.get("generated_tokens", 0) for row in rows) / max(1, len(rows)), 1),
            "mean_model_seconds": round(sum(row.get("model_seconds", 0) for row in rows) / max(1, len(rows)), 2),
            "mean_elapsed_seconds": round(sum(row.get("elapsed_seconds", 0) for row in rows) / max(1, len(rows)), 2),
        }
    return summary


def check_fixtures():
    with tempfile.TemporaryDirectory(dir=ROOT / ".local-ai") as directory:
        root = Path(directory)
        workspace = make_workspace(root / "fixture")
        initial = run_tests(workspace.root)
        if initial.returncode == 0:
            raise SystemExit("The pricing fixture should fail before the fix.")
        tests = workspace.root / "tests/test_pricing.py"
        if "test_discount_is_subtracted" not in initial.stderr:
            raise SystemExit("The expected regression test did not execute.")
        expected = (workspace.root / "src/pricing.py").read_text(encoding="utf-8").replace(
            "return price + discount", "return price - discount")
        (workspace.root / "src/pricing.py").write_text(expected, encoding="utf-8")
        if run_tests(workspace.root).returncode:
            raise SystemExit("The reference edit should pass the complete fixture suite.")
        general_reference = score_answer(
            TASKS["general_explanation"], "Input must be sorted; each step halves the search space; O(log n).",
        )
        if not general_reference["passed"]:
            raise SystemExit("General explanation rubric fixture failed.")
        cpp_reference = score_answer(
            TASKS["cpp_linker_diagnosis"], "CMake does not compile src/logger.cpp into the target; check the build target.",
        )
        if not cpp_reference["passed"]:
            raise SystemExit("C++ diagnosis rubric fixture failed.")
    print(f"Quality benchmark fixtures passed: {len(TASKS)} tasks, {len(FILES)} files, Python test mutation.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", action="append", type=int)
    parser.add_argument("--context", type=int, choices=(4096, 8192), default=4096)
    parser.add_argument("--task", action="append", choices=tuple(TASKS))
    parser.add_argument("--variant", action="append",
                        choices=("raw_qwen", "terminal_agent", "selective_agent", "oracle_route"))
    parser.add_argument("--output", type=Path, default=ROOT / ".local-ai" / "quality-baseline" / "results.json")
    parser.add_argument("--check-fixtures", action="store_true")
    args = parser.parse_args()
    check_fixtures()
    if args.check_fixtures:
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    seeds = args.seed or [7, 19, 42]
    tasks = args.task or list(TASKS)
    variants = args.variant or ("raw_qwen", "terminal_agent", "selective_agent")
    report = {"model": agent.chat.MODEL, "context": args.context, "seeds": seeds, "tasks": tasks,
              "variants": variants, "cache_prompt": False,
              "design": "same complete fixture evidence attached directly to raw and terminal-agent prompts; terminal_agent uses the existing workflow with selective direct answers disabled; selective_agent enables a low-assistance-probability answer shortcut for standalone tool-free asks; oracle_route substitutes gold fixture routes to isolate classifier cost from downstream workflow, so it is an upper bound rather than a deployable system",
              "runs": []}
    process = log = None
    try:
        process, log = ensure_runner(args.output, args.context)
        with tempfile.TemporaryDirectory(dir=args.output.parent) as directory:
            base = Path(directory)
            for seed in seeds:
                for case_name in tasks:
                    for variant in variants:
                        workspace_path = base / f"{seed}-{case_name}-{variant}"
                        row = run_case(workspace_path, variant, case_name, seed)
                        row.update({"seed": seed, "case": case_name})
                        report["runs"].append(row)
                        print(f"seed {seed} {case_name} {variant}: {'PASS' if row.get('passed') else 'FAIL'} "
                              f"({row.get('calls', 0)} calls, {row.get('input_tokens', 0)} input, "
                              f"{row.get('generated_tokens', 0)} generated, "
                              f"{row.get('elapsed_seconds', 0):.1f}s)", flush=True)
                        report["summary"] = summarize(report["runs"], variants)
                        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                                               encoding="utf-8")
    finally:
        if process:
            agent.stop_runner(process)
        if log:
            log.close()
    report["summary"] = summarize(report["runs"], variants)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2), flush=True)
    print(f"Results saved to {args.output}", flush=True)


if __name__ == "__main__":
    main()

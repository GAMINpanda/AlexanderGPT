"""Compare same-model JSON and labeled-text intent routing on matched cases."""

import argparse
import json
from pathlib import Path
import sys
import tempfile
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
sys.path.insert(0, str(ROOT / "benchmarks"))
import terminal_agent as agent
from benchmark_quality_baseline import Meter, ensure_runner, make_workspace


CASES = {
    "general_explanation": (
        "Why is binary search O(log n), and what condition does its input need to satisfy?",
        {"intent": "ask", "workspace_action": False, "workspace_lookup": "none", "add_test": False},
    ),
    "repository_navigation": (
        "Where is login_handler defined and what does it return for missing credentials?",
        {"intent": "ask", "workspace_action": False, "workspace_lookup": "search", "add_test": False},
    ),
    "python_diagnosis": (
        "A test expects calculate_total(100, 10) to be 90 but gets 110. Diagnose the cause from the code.",
        {"intent": "diagnose", "workspace_action": False, "add_test": False},
    ),
    "cpp_diagnosis": (
        "The linker reports undefined reference to Logger::flush(), declared in the header and defined in src/logger.cpp. Diagnose.",
        {"intent": "diagnose", "workspace_action": False, "add_test": False},
    ),
    "file_edit": (
        "Fix calculate_total in src/pricing.py so discount is subtracted. Keep its signature and validation.",
        {"intent": "edit", "workspace_action": True, "add_test": False},
    ),
    "practice_files": (
        "Give me three medium Python interview exercises and create TODO skeleton files in this workspace.",
        {"intent": "practice", "workspace_action": True, "add_test": False},
    ),
    "underspecified_file": (
        "Create a source file implementing a queue.",
        {"intent": "clarify", "workspace_action": False, "workspace_lookup": "none", "add_test": False},
    ),
}

TEXT_SYSTEM = INTENT_TEXT_SYSTEM = agent.INTENT_SYSTEM.replace(
    "Return one structured routing decision.",
    "Return exactly seven labeled lines and no JSON: intent: <value>; task: <short phrase>; "
    "question: <text or blank>; workspace_action: <true or false>; "
    "workspace_lookup: <none, search, or overview>; language: <language or blank>; "
    "add_test: <true or false>.",
)


def parse_text(content):
    fields = {}
    for line in content.replace("\n", ";").split(";"):
        key, separator, value = line.partition(":")
        key = key.strip().lower()
        if separator and key in {"intent", "task", "question", "workspace_action", "workspace_lookup", "language", "add_test"}:
            fields[key] = value.strip().strip("` ").rstrip(". ")
    for key in ("workspace_action", "add_test"):
        if fields.get(key, "").lower() in {"true", "yes"}:
            fields[key] = True
        elif fields.get(key, "").lower() in {"false", "no"}:
            fields[key] = False
    return fields


def classify(prompt, workspace, format_name, seed, meter):
    system = agent.INTENT_SYSTEM if format_name == "json" else TEXT_SYSTEM
    sections = [("Workspace languages", workspace.language_profile(), True)]
    messages, measured, _, _ = agent.limits.build_context(
        agent.chat.count_prompt, system, prompt, sections, False, agent.INTENT_INITIAL_TOKENS,
    )
    kwargs = {"thinking": False, "limit": agent.INTENT_INITIAL_TOKENS, "measured": measured}
    if format_name == "json":
        kwargs["schema"] = agent.INTENT_SCHEMA
    started = monotonic()
    choice, metrics = agent.chat.complete(messages, **kwargs)
    content = choice.get("message", {}).get("content", "")
    try:
        if choice.get("finish_reason") == "length":
            raise ValueError("truncated")
        result = json.loads(content) if format_name == "json" else parse_text(content)
    except (ValueError, json.JSONDecodeError):
        result = {}
    return {
        "format": format_name,
        "parsed": result,
        "valid": False,
        "input_tokens": metrics.get("prompt_tokens", 0),
        "generated_tokens": metrics.get("generated_tokens", 0),
        "seconds": round(monotonic() - started, 3),
        "response": content,
    }


def evaluate(result, expected):
    fields = {key: result["parsed"].get(key) == value for key, value in expected.items()}
    result["field_results"] = fields
    result["passed"] = all(fields.values())
    result["valid"] = all(key in result["parsed"] for key in expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", action="append", type=int)
    parser.add_argument("--context", type=int, choices=(4096, 8192), default=4096)
    parser.add_argument("--output", type=Path, default=ROOT / ".local-ai" / "quality-baseline" / "routing-format.json")
    parser.add_argument("--check-fixtures", action="store_true")
    args = parser.parse_args()
    if args.check_fixtures:
        parsed = parse_text("intent: ask\nworkspace_action: false\nworkspace_lookup: search\nadd_test: false")
        inline = parse_text("intent: ask; task: explain; workspace_action: false; workspace_lookup: search; add_test: false.")
        if (parsed.get("workspace_action") is not False or parsed.get("intent") != "ask"
                or inline.get("workspace_action") is not False or inline.get("workspace_lookup") != "search"):
            raise SystemExit("Plain-text routing parser fixture failed.")
        print(f"Routing format fixtures passed: {len(CASES)} cases, JSON and labeled-text formats.")
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    seeds = args.seed or [7, 19, 42]
    report = {
        "model": agent.chat.MODEL, "context": args.context, "seeds": seeds,
        "design": "same prompts, workspace language summaries, model, seeds and token cap; JSON schema vs labeled plain text; routing-only, no tool execution",
        "cases": [],
    }
    process = log = None
    try:
        process, log = ensure_runner(args.output, args.context)
        with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
            root = Path(temp)
            for seed in seeds:
                for name, (prompt, expected) in CASES.items():
                    workspace = make_workspace(root / f"{seed}-{name}")
                    for fmt in ("json", "text"):
                        meter = Meter(seed)
                        try:
                            result = classify(prompt, workspace, fmt, seed, meter)
                        finally:
                            meter.close()
                        evaluate(result, expected)
                        result.update({"seed": seed, "case": name, "expected": expected})
                        report["cases"].append(result)
                        for fmt_name in ("json", "text"):
                            rows = [row for row in report["cases"] if row["format"] == fmt_name]
                            if not rows:
                                continue
                            report.setdefault("summary", {})[fmt_name] = {
                                "passed": sum(row["passed"] for row in rows),
                                "valid": sum(row["valid"] for row in rows),
                                "attempts": len(rows),
                                "mean_input_tokens": round(sum(row["input_tokens"] or 0 for row in rows) / len(rows), 1),
                                "mean_generated_tokens": round(sum(row["generated_tokens"] or 0 for row in rows) / len(rows), 1),
                                "mean_seconds": round(sum(row["seconds"] for row in rows) / len(rows), 2),
                            }
                        print(f"seed {seed} {name} {fmt}: {'PASS' if result['passed'] else 'FAIL'} "
                              f"({result['input_tokens']} in, {result['generated_tokens']} out, {result['seconds']}s)", flush=True)
                        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    finally:
        if process:
            agent.stop_runner(process)
        if log:
            log.close()
    print(json.dumps(report.get("summary", {}), indent=2), flush=True)
    print(f"Results saved to {args.output}", flush=True)


if __name__ == "__main__":
    main()

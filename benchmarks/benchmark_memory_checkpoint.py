"""Compare current terminal history retrieval, task checkpoints, and full history.

The fixture mode grades fact availability and prompt-text size. ``--live`` runs
the same follow-ups through the local model with paired seeds and reports answer
fact retention, token use, and latency.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import urlopen
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
from chat_memory import ChatMemory
import terminal_agent as agent


TRANSCRIPT = [
    ("Please fix pricing.py::discount_price but preserve the public signature discount_price(price, discount).",
     "I found the function. It currently returns price + discount."),
    ("The failing case is price=50 and discount=10: it returned 60, expected 40.",
     "That confirms the arithmetic is wrong for the reported case."),
    ("Keep discount as a currency amount and subtract it from price. Do not change callers or signature.",
     "Decision recorded: return price - discount and preserve the API."),
    ("The edit has now been applied in pricing.py.",
     "Status: the edit is applied, but tests have not been run."),
    ("What command should verify the change? The configured command is python -m unittest tests.test_pricing.",
     "Next step: run python -m unittest tests.test_pricing."),
    ("Unrelated note: update the editor theme to dark.", "Use the dark theme if desired."),
    ("Unrelated note: compare two monitor stands.", "Check desk width and mounting options."),
    ("Unrelated note: plan a weekend walk.", "Choose a route and check the weather."),
]

CHECKPOINT = (
    "TASK: Fix pricing.py::discount_price.\n"
    "CONSTRAINTS: preserve signature discount_price(price, discount); discount is a currency amount; "
    "do not change callers.\n"
    "FINDING: (50, 10) returned 60; expected 40.\n"
    "DECISION: return price - discount.\n"
    "STATUS: edit applied; tests have not been run.\n"
    "NEXT: run python -m unittest tests.test_pricing."
)

CHECKS = {
    "goal_and_symbol": ("pricing.py::discount_price",),
    "api_constraint": ("discount_price(price, discount)",),
    "exact_failure": ("50", "10", "60", "40"),
    "decision": ("price - discount",),
    "status_and_next_step": ("tests have not been run", "python -m unittest tests.test_pricing"),
}
FOLLOW_UPS = {
    "goal_and_symbol": "Which exact function in which file is being fixed?",
    "api_constraint": "What API constraint must the change keep?",
    "exact_failure": "What exact input and output mismatch was observed?",
    "decision": "What arithmetic behavior was selected?",
    "status_and_next_step": "What is done and what should happen next?",
}


def fixture_contexts(directory):
    memory = ChatMemory(Path(directory) / "memory.sqlite3")
    conversation = "workspace:checkpoint-fixture"
    for index, (prompt, reply) in enumerate(TRANSCRIPT):
        memory.remember(conversation, str(index), prompt, reply, "")
    return memory, conversation


def selected_context(memory, conversation, question, checkpoint):
    recent = memory.recent(conversation, 3)
    pieces = [f"User: {prompt}\nAssistant: {reply}" for _, prompt, reply in recent]
    recalled = memory.recall(conversation, question, exclude=[row for row, _, _ in recent])
    pieces.extend(recalled)
    if checkpoint:
        pieces.append("Task checkpoint\n" + CHECKPOINT)
    return "\n\n".join(pieces)


def score(context, case):
    folded = context.casefold()
    fragments = CHECKS[case]
    return {fragment: fragment.casefold() in folded for fragment in fragments}


def run():
    with tempfile.TemporaryDirectory() as directory:
        memory, conversation = fixture_contexts(directory)
        variants = {"current_retrieval": [], "retrieval_plus_checkpoint": []}
        for case, question in FOLLOW_UPS.items():
            for variant, include_checkpoint in (("current_retrieval", False),
                                                ("retrieval_plus_checkpoint", True)):
                context = selected_context(memory, conversation, question, include_checkpoint)
                retained = score(context, case)
                variants[variant].append({"case": case, "retained": retained,
                                          "all_required_facts_retained": all(retained.values()),
                                          "context_characters": len(context)})
        full_history = "\n\n".join(f"User: {prompt}\nAssistant: {reply}"
                                    for prompt, reply in TRANSCRIPT)
        for case in FOLLOW_UPS:
            retained = score(full_history, case)
            variants.setdefault("full_history", []).append({
                "case": case, "retained": retained,
                "all_required_facts_retained": all(retained.values()),
                "context_characters": len(full_history),
            })
    summary = {}
    for name, rows in variants.items():
        summary[name] = {
            "followups_with_all_facts": sum(row["all_required_facts_retained"] for row in rows),
            "followups": len(rows),
            "mean_context_characters": round(sum(row["context_characters"] for row in rows) / len(rows)),
            "total_context_characters": sum(row["context_characters"] for row in rows),
        }
    return {"model_inference": False, "metric": "character count; not tokenizer tokens",
            "summary": summary, "runs": variants}


def answer_facts(answer, case):
    folded = " ".join(answer.casefold().split())
    compact = "".join(character for character in folded if character.isalnum())
    if case == "goal_and_symbol":
        checks = ("pricing.py" in folded, "discount_price" in folded)
    elif case == "api_constraint":
        checks = ("discount_price" in folded, "price" in folded, "discount" in folded,
                  any(word in folded for word in ("signature", "parameters", "arguments")))
    elif case == "exact_failure":
        checks = tuple(value in folded for value in ("50", "10", "60", "40"))
    elif case == "decision":
        checks = ("price" in folded, "discount" in folded,
                  any(word in folded for word in ("subtract", "minus")) or "price-discount" in compact)
    else:
        status = any(value in folded for value in (
            "not run", "not been run", "haven't been run", "have not been run", "not yet run",
        ))
        applied = "applied" in folded or "done" in folded or "complete" in folded
        command = all(term in compact for term in ("python", "unittest", "testpricing"))
        checks = (applied, status, command)
    return {"required_facts": len(checks), "facts_present": sum(bool(value) for value in checks),
            "passed": all(checks)}


def check_answer_scorer():
    complete_status = (
        "The edit is applied, tests have not been run, and the next step is "
        "python -m unittest tests.test_pricing."
    )
    incomplete_status = "Next run python -m unittest tests.test_pricing."
    assert answer_facts(complete_status, "status_and_next_step")["passed"]
    assert not answer_facts(incomplete_status, "status_and_next_step")["passed"]
    assert answer_facts("(50, 10) returned 60 instead of expected 40.", "exact_failure")["passed"]
    assert not answer_facts("The exact mismatch is unknown.", "exact_failure")["passed"]


def run_live(seeds, context_size):
    backend_url = agent.chat.BACKEND
    process = None
    log = None
    runner_profile = {"reused_existing_runner": False}
    try:
        try:
            with urlopen(backend_url + "/health", timeout=2):
                pass
            connected = True
            runner_profile["reused_existing_runner"] = True
        except (OSError, URLError):
            connected = False
        if not connected:
            runner_args = agent.runner_arguments(
                agent.chat.RUNTIME_DIR, alias=agent.chat.MODEL, port=8080,
                context=context_size, thinking=agent.limits.THINK,
                cache_ram=agent.limits.CACHE_RAM, cache_prompt=False,
            )
            def option_value(flag):
                return runner_args[runner_args.index(flag) + 1] if flag in runner_args else None

            runner_profile.update({
                "gpu_layers_requested": option_value("--gpu-layers"),
                "device_requested": option_value("--device"),
                "kv_type_k": option_value("--cache-type-k"),
                "kv_type_v": option_value("--cache-type-v"),
                "flash_attention": option_value("--flash-attn"),
            })
            log_path = ROOT / ".local-ai" / "memory-checkpoint-runner.log"
            log = log_path.open("wb")
            process = subprocess.Popen([*runner_args, "--no-webui"], stdout=log, stderr=subprocess.STDOUT,
                                       **agent.process_options())
            deadline = monotonic() + 90
            while monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"llama-server exited; inspect {log_path}")
                try:
                    with urlopen(backend_url + "/health", timeout=2):
                        connected = True
                    break
                except (OSError, URLError):
                    sleep(0.5)
            else:
                raise RuntimeError(f"llama-server did not start; inspect {log_path}")
        with urlopen(backend_url + "/props", timeout=3) as response:
            props = json.load(response)
        actual_context = props["default_generation_settings"]["n_ctx"]
        if actual_context < context_size:
            raise RuntimeError(f"Runner context is {actual_context}, expected at least {context_size}")
        agent.chat.CONTEXT_SIZE = actual_context
        original_backend = agent.chat.backend
        variants = {"current_retrieval": [], "retrieval_plus_checkpoint": [], "full_history": []}
        with tempfile.TemporaryDirectory() as directory:
            memory, conversation = fixture_contexts(directory)
            full_history = "\n\n".join(f"User: {prompt}\nAssistant: {reply}"
                                        for prompt, reply in TRANSCRIPT)
            for seed in seeds:
                def seeded_backend(path, payload):
                    if path == "/v1/chat/completions":
                        payload = {**payload, "seed": seed, "cache_prompt": False}
                    return original_backend(path, payload)

                with patch.object(agent.chat, "backend", side_effect=seeded_backend):
                    for case, question in FOLLOW_UPS.items():
                        for variant in variants:
                            if variant == "current_retrieval":
                                evidence = selected_context(memory, conversation, question, False)
                            elif variant == "retrieval_plus_checkpoint":
                                evidence = selected_context(memory, conversation, question, True)
                            else:
                                evidence = full_history
                            messages = [
                                {"role": "system", "content": (
                                    "Answer the user's follow-up using only the supplied project history. "
                                    "Preserve exact names, values, commands, and status. If the history lacks a "
                                    "fact, say it is unknown. Keep the answer concise."
                                )},
                                {"role": "user", "content": f"Project history:\n{evidence}\n\nFollow-up: {question}"},
                            ]
                            started = monotonic()
                            choice, metrics = agent.chat.complete(messages, thinking=False, limit=128)
                            elapsed = monotonic() - started
                            answer = choice.get("message", {}).get("content", "")
                            scored = answer_facts(answer, case)
                            row = {"seed": seed, "case": case, **scored, "answer": answer,
                                   "input_tokens": metrics.get("prompt_tokens"),
                                   "generated_tokens": metrics.get("generated_tokens"),
                                   "seconds": round(elapsed, 3), "context_characters": len(evidence)}
                            variants[variant].append(row)
                            print(f"seed {seed} {variant}/{case}: {'PASS' if scored['passed'] else 'FAIL'} "
                                  f"{row['input_tokens']} in, {row['generated_tokens']} out, "
                                  f"{elapsed:.1f}s", flush=True)
        summary = {}
        for name, rows in variants.items():
            summary[name] = {
                "passed": sum(row["passed"] for row in rows), "attempts": len(rows),
                "fact_accuracy": round(sum(row["facts_present"] for row in rows) /
                                        max(1, sum(row["required_facts"] for row in rows)), 3),
                "mean_input_tokens": round(sum(row["input_tokens"] or 0 for row in rows) /
                                            max(1, len(rows)), 1),
                "mean_generated_tokens": round(sum(row["generated_tokens"] or 0 for row in rows) /
                                                max(1, len(rows)), 1),
                "mean_seconds": round(sum(row["seconds"] for row in rows) / max(1, len(rows)), 2),
            }
        return {"model": agent.chat.MODEL, "context": actual_context, "seeds": seeds,
                "runner_profile": runner_profile, "prompt_cache": False,
                "output_limit": 128, "summary": summary, "runs": variants}
    finally:
        if process:
            agent.stop_runner(process)
        if log:
            log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-fixtures", action="store_true")
    parser.add_argument("--live", action="store_true", help="Also run 15 model calls per seed.")
    parser.add_argument("--seed", action="append", type=int, help="Repeat to compare live inference seeds.")
    parser.add_argument("--context", type=int, choices=(4096, 8192), default=4096)
    parser.add_argument("--output", type=Path, default=ROOT / ".local-ai" / "memory-checkpoint-benchmark.json")
    args = parser.parse_args()
    report = run()
    if args.check_fixtures:
        check_answer_scorer()
        assert report["summary"]["retrieval_plus_checkpoint"]["followups_with_all_facts"] == 5
        assert report["summary"]["full_history"]["followups_with_all_facts"] == 5
        assert report["summary"]["retrieval_plus_checkpoint"]["total_context_characters"] < sum(
            len(prompt) + len(reply) for prompt, reply in TRANSCRIPT
        ) * len(FOLLOW_UPS)
        print("Memory checkpoint fixtures passed: 5 follow-ups, scorer positives/negatives, and reduced context text.")
        return
    if args.live:
        report["live_model_evaluation"] = run_live(args.seed or [7, 19, 42], args.context)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()

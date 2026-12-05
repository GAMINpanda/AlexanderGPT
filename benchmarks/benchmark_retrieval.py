"""Measure repository retrieval in a fixture with language providers on and off.

This is a context-acquisition benchmark: it does not invoke the model. It records
target rank, no-gold false positives, retrieved bytes, and search latency so model
quality can be evaluated separately from retrieval quality.
"""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
CPYTHON = ROOT / ".local-ai" / "agent-tasks" / "python-stdlib"
CPYTHON_PIN = "6fc9bf58a755731706618355a1ec2cbb027ef428"
sys.path.insert(0, str(ROOT / "server"))
import terminal_agent as agent


FILES = {
    "src/pricing.py": (
        "def discount_price(price, discount):\n"
        "    return price + discount\n\n"
        "def apply_coupon(price, code):\n"
        "    return discount_price(price, 0.1)\n"
    ),
    "tests/test_pricing.py": (
        "from src.pricing import discount_price\n\n"
        "def test_discount_price():\n"
        "    assert discount_price(100, 0.1) == 90\n"
    ),
    "include/cart.hpp": (
        "#pragma once\n"
        "int calculate_total(int subtotal, int tax);\n"
    ),
    "src/cart.cpp": (
        '#include "cart.hpp"\n'
        "int calculate_total(int subtotal, int tax) {\n"
        "    return subtotal + tax;\n"
        "}\n"
    ),
    "tests/cart_test.cpp": (
        '#include "cart.hpp"\n'
        "void test_calculate_total() {\n"
        "    calculate_total(10, 2);\n"
        "}\n"
    ),
    "docs/architecture.md": (
        "The cart calculates a total from subtotal and tax. The pricing module "
        "applies a discount before checkout.\n"
    ),
    "src/unrelated.py": "def render_invoice(template):\n    return template\n",
    "src/diagnostic_log.py": (
        "# Historical notes mention calculate_total but do not define or call it.\n"
        "def format_diagnostic(message):\n    return message\n"
    ),
    "docs/release_notes.md": "Previous note: calculate_total was considered for a future release.\n",
}

TASKS = (
    {"id": "code_to_test", "query": "find tests for discount_price", "gold": "tests/test_pricing.py"},
    {"id": "trace_to_code", "query": "TypeError discount_price price discount", "gold": "src/pricing.py"},
    {"id": "edit_ripple", "query": "change calculate_total behavior update tests", "gold": "tests/cart_test.cpp"},
    {"id": "cross_file_symbol", "query": "where is calculate_total declared and defined", "gold": "include/cart.hpp"},
    {"id": "no_gold", "query": "quantum_entanglement_scheduler_violet", "gold": None},
    {"id": "no_gold_plausible", "query": "cart deployment architecture instructions", "gold": None},
)

CPYTHON_TASKS = (
    {"id": "symbol_unquote_plus", "query": "Where is unquote_plus defined in this codebase?",
     "gold": "Lib/urllib/parse.py"},
    {"id": "symbol_with_suffix", "query": "Find the method that returns a new path with a different file extension.",
     "gold": "Lib/pathlib.py"},
    {"id": "base_callback", "query": "Find the base parser callback invoked for an opening HTML tag.",
     "gold": "Lib/html/parser.py"},
)


def create_workspace(path):
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    for name, text in FILES.items():
        target = path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8", newline="\n")
    subprocess.run(["git", "-C", str(path), "add", "."], check=True)
    subprocess.run(["git", "-C", str(path), "-c", "user.name=Benchmark", "-c",
                    "user.email=benchmark@example.invalid", "commit", "-qm", "fixture"], check=True)


def run_variant(workspace, variant):
    if variant == "providers_on":
        return [run_task(workspace, task, variant) for task in TASKS]
    with ExitStack() as stack:
        if variant == "python_only":
            providers = tuple(provider for provider in agent.language_providers() if provider.name == "Python")
            stack.enter_context(patch.object(agent, "language_providers", return_value=providers))
            stack.enter_context(patch.object(
                agent, "language_for_path", side_effect=lambda path: next(
                    (provider for provider in providers
                     if any(path.casefold().endswith(ext) for ext in provider.extensions)), None
                ),
            ))
        elif variant == "generic":
            stack.enter_context(patch.object(agent, "language_providers", return_value=()))
            stack.enter_context(patch.object(agent, "language_for_path", return_value=None))
        else:
            raise ValueError(f"Unknown retrieval variant: {variant}")
        return [run_task(workspace, task, variant) for task in TASKS]


def run_task(workspace, task, variant):
    started = perf_counter()
    matches = workspace.search(task["query"])
    elapsed = (perf_counter() - started) * 1000
    paths = [item[0]["name"] for item in matches]
    rank = paths.index(task["gold"]) + 1 if task["gold"] in paths else None
    return {
        "task": task["id"], "variant": variant, "gold": task["gold"],
        "top_three": paths, "target_rank": rank,
        "hit_at_3": rank is not None,
        "no_gold_false_positive": task["gold"] is None and bool(paths),
        "retrieved_bytes": sum(len(raw) for _, raw in matches),
        "search_ms": round(elapsed, 3),
    }


def run_cpython():
    if not CPYTHON.is_dir():
        raise SystemExit("Install the pinned CPython fixture before using --cp-python.")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=CPYTHON, text=True).strip()
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=CPYTHON, text=True)
    if revision != CPYTHON_PIN or status:
        raise SystemExit(f"Expected clean CPython fixture {CPYTHON_PIN}; found {revision} with status {status!r}.")
    workspace = agent.Workspace(CPYTHON)
    rows = []
    variants = ("providers_on", "python_only", "generic")
    for repeat in range(3):
        for variant in variants[repeat:] + variants[:repeat]:
            for task in CPYTHON_TASKS:
                row = run_task(workspace, task, variant)
                row["repeat"] = repeat + 1
                rows.append(row)
    summary = {}
    for variant in variants:
        selected = [row for row in rows if row["variant"] == variant]
        positive = [row for row in selected if row["gold"]]
        ranks = [row["target_rank"] for row in positive]
        summary[variant] = {
            "hit_at_3": sum(rank is not None for rank in ranks),
            "positive_attempts": len(positive),
            "mean_reciprocal_rank": round(sum(1 / rank for rank in ranks if rank) / len(positive), 3),
            "median_search_ms": round(sorted(row["search_ms"] for row in selected)[len(selected) // 2], 3),
            "mean_retrieved_bytes": round(sum(row["retrieved_bytes"] for row in selected) / len(selected), 1),
        }
    return {"repository": "CPython", "revision": revision, "files": len(workspace.names()),
            "summary": summary, "runs": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / ".local-ai" / "retrieval-benchmark.json")
    parser.add_argument("--check-fixtures", action="store_true")
    parser.add_argument("--cp-python", action="store_true",
                        help="Also compare providers on the pinned 1,730-file CPython fixture.")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=ROOT / ".local-ai") as temporary:
        workspace_path = Path(temporary) / "repo"
        create_workspace(workspace_path)
        workspace = agent.Workspace(workspace_path)
        expected = set(FILES)
        if set(workspace.names()) != expected:
            raise SystemExit("Retrieval fixture file list does not match the benchmark definition.")
        if args.check_fixtures:
            print(f"Retrieval fixture passed: {len(expected)} files, {len(TASKS)} task types.")
            return
        variants = ("providers_on", "python_only", "generic")
        rows = []
        for repeat in range(3):
            order = variants[repeat:] + variants[:repeat]
            for variant in order:
                for row in run_variant(workspace, variant):
                    row["repeat"] = repeat + 1
                    rows.append(row)
        summary = {}
        for variant in ("providers_on", "python_only", "generic"):
            selected = [row for row in rows if row["variant"] == variant]
            positive = [row for row in selected if row["gold"]]
            by_task = {}
            for row in positive:
                by_task.setdefault(row["task"], []).append(row["target_rank"])
            mean_reciprocal_rank = sum(
                sum(1 / rank for rank in ranks if rank) / len(ranks)
                for ranks in by_task.values()
            ) / max(1, len(by_task))
            summary[variant] = {
                "hit_at_3": sum(row["hit_at_3"] for row in positive),
                "positive_attempts": len(positive),
                "mean_reciprocal_rank": round(mean_reciprocal_rank, 3),
                "no_gold_false_positives": sum(row["no_gold_false_positive"] for row in selected),
                "median_search_ms": round(sorted(row["search_ms"] for row in selected)[len(selected) // 2], 3),
                "mean_retrieved_bytes": round(sum(row["retrieved_bytes"] for row in selected) / len(selected), 1),
            }
    report = {"model_inference": False, "files": len(FILES), "tasks": len(TASKS),
              "summary": summary, "runs": rows}
    if args.cp_python:
        report["large_repository"] = run_cpython()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

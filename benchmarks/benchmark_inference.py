"""Compare llama.cpp decoding strategies on fixed single-user coding prompts."""

import argparse
import ast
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

DEFAULT_MODEL = RUNTIME / "Qwen3-4B-Q4_K_M.gguf"
DEFAULT_OUTPUT = RUNTIME / "inference-benchmark.json"
VARIANTS = {"baseline": None, "ngram-mod": "ngram-mod", "ngram-simple": "ngram-simple"}
CASES = [
    {"id": "python_sort", "prompt": "Write a Python function named sort_values that returns a sorted copy of an integer list. Reply with only a fenced Python code block.", "alternate_prompt": "Create sort_values(items) in Python. Return ascending order in a new list without changing the input. Give only a fenced code block.", "function": "sort_values"},
    {"id": "python_word_count", "prompt": "Write a Python function named count_words that counts whitespace-separated words in a string. Empty or whitespace-only input returns zero. Reply with only a fenced Python code block.", "alternate_prompt": "In Python, implement count_words(text): count words separated by whitespace; blank input gives 0. Reply with just the fenced code.", "function": "count_words"},
    {"id": "cpp_linker_diagnosis", "prompt": "In two short paragraphs, explain what an undefined reference to Logger::flush usually means in a C++ build and give one useful next check.", "alternate_prompt": "A C++ linker reports `undefined reference to Logger::flush`. Briefly explain likely cause and one check to try next.", "keywords": ["definition", "implementation", "link"]},
    {"id": "prefix_sum_explanation", "prompt": "In two short paragraphs, explain how prefix sums help count contiguous subarrays with a target sum when values may be negative.", "alternate_prompt": "How can a running-prefix-sum map count target-sum subarrays when array elements can be negative? Give a concise explanation.", "keywords": ["prefix", "sum", "negative"]},
]


def request_stream(url, model, prompt, max_tokens):
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Answer the user's request directly. Follow the requested format and keep the response concise."},
            {"role": "user", "content": prompt},
        ],
        "chat_template_kwargs": {"enable_thinking": False},
        "reasoning_effort": "none",
        "temperature": 0,
        "top_p": 1,
        "seed": 42,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_prompt": True,
    }
    request = Request(url, json.dumps(payload).encode("utf-8"), {"Content-Type": "application/json"})
    started = time.perf_counter()
    first_token = None
    output = []
    usage = {}
    timings = {}
    with urlopen(request, timeout=120) as response:
        for raw in response:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            try:
                event = json.loads(data)
            except ValueError:
                continue
            usage = event.get("usage") or usage
            timings = event.get("timings") or timings
            choices = event.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                content = delta.get("content")
                if isinstance(content, str) and content:
                    if first_token is None:
                        first_token = time.perf_counter()
                    output.append(content)
    finished = time.perf_counter()
    text = "".join(output)
    tokens = (usage.get("completion_tokens") if usage else None)
    return {
        "text": text,
        "input_tokens": usage.get("prompt_tokens") if usage else None,
        "output_tokens": tokens,
        "output_characters": len(text),
        "time_to_first_text_seconds": first_token - started if first_token else None,
        "total_seconds": finished - started,
        "decode_tokens_per_second": tokens / (finished - first_token) if tokens and first_token and finished > first_token else None,
        "prompt_eval_tokens": timings.get("prompt_n"),
        "prompt_eval_ms": timings.get("prompt_ms"),
        "prompt_eval_tokens_per_second": timings.get("prompt_per_second"),
        "cached_input_tokens": timings.get("cache_n"),
        "generation_eval_ms": timings.get("predicted_ms"),
        "generation_tokens_per_second": timings.get("predicted_per_second"),
    }


def code_body(text):
    if "```" not in text:
        return text.strip()
    parts = text.split("```", 2)
    body = parts[1]
    if "\n" in body:
        body = body.split("\n", 1)[1]
    return body.strip()


def quality_check(case, text):
    if "function" in case:
        try:
            tree = ast.parse(code_body(text))
        except SyntaxError:
            return False
        function = next((item for item in tree.body
                         if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                         and item.name == case["function"]), None)
        if function is None or not function.args.args:
            return False
        parameter = function.args.args[0].arg
        calls = [node for node in ast.walk(function) if isinstance(node, ast.Call)]
        if case["id"] == "python_sort":
            return any(isinstance(call.func, ast.Name) and call.func.id == "sorted"
                       and any(isinstance(arg, ast.Name) and arg.id == parameter for arg in call.args)
                       for call in calls)
        split_call = next((call for call in calls if isinstance(call.func, ast.Attribute)
                           and call.func.attr == "split"
                           and isinstance(call.func.value, ast.Name) and call.func.value.id == parameter), None)
        return bool(split_call and any(isinstance(call.func, ast.Name) and call.func.id == "len"
                                       and any(child is split_call for arg in call.args for child in ast.walk(arg))
                                       for call in calls))
    folded = text.casefold()
    if case["id"] == "cpp_linker_diagnosis":
        return ("logger::flush" in folded
                and any(word in folded for word in ("declared", "definition", "implementation", "defined"))
                and any(word in folded for word in ("compiled", "compile", "link", "source file")))
    return ("prefix" in folded and "sum" in folded
            and any(word in folded for word in ("negative", "previous"))
            and any(word in folded for word in ("map", "count", "target")))


def wait_ready(url, process, timeout=90):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("llama-server exited during startup; inspect the local inference benchmark log")
        try:
            with urlopen(url + "/health", timeout=1):
                return
        except OSError:
            time.sleep(0.25)
    raise TimeoutError("Timed out waiting for llama-server")


def run_variant(name, spec_type, model_path, port, context_size, gpu_layers, kv_type, flash,
                repeats, repeat_style):
    alias = "inference-profile"
    url = f"http://127.0.0.1:{port}"
    args = runtime.runner_arguments(
        RUNTIME, alias=alias, port=port, context=context_size, thinking=0,
        cache_ram=256, cache_prompt=True, model=model_path,
    )
    args[args.index("--gpu-layers") + 1] = str(gpu_layers)
    args[args.index("--cache-type-k") + 1] = kv_type
    args[args.index("--cache-type-v") + 1] = kv_type
    args[args.index("--flash-attn") + 1] = flash
    if spec_type:
        args.extend(["--spec-type", spec_type])
    args.extend(["--threads", "4", "--threads-batch", "4", "--no-webui"])
    log = RUNTIME / f"inference-{name}.log"
    process = None
    results = []
    try:
        with log.open("wb") as handle:
            process = subprocess.Popen(args, stdout=handle, stderr=subprocess.STDOUT,
                                       **runtime.process_options())
        wait_ready(url, process)
        for case in CASES:
            for repeat in range(repeats):
                try:
                    prompt = (case["alternate_prompt"] if repeat_style == "paraphrase" and repeat % 2
                              else case["prompt"])
                    result = request_stream(url + "/v1/chat/completions", alias, prompt, 128)
                    result["quality_pass"] = quality_check(case, result["text"])
                    result["case"] = case["id"]
                    result["repeat"] = repeat + 1
                except (OSError, ValueError, KeyError, TimeoutError) as error:
                    result = {"case": case["id"], "repeat": repeat + 1, "error": str(error),
                              "quality_pass": False}
                results.append(result)
                print(f"{name}/{case['id']}/{repeat + 1}: quality={result['quality_pass']} "
                      f"ttft={result.get('time_to_first_text_seconds')} "
                      f"total={result.get('total_seconds')}", flush=True)
    finally:
        if process:
            runtime.stop_runner(process)
    completed = [item for item in results if "error" not in item]
    log_text = log.read_text(encoding="utf-8", errors="replace")
    acceptance = []
    for line in log_text.splitlines():
        match = re.search(r"draft acceptance =\s*([0-9.]+).*?\(\s*(\d+) accepted /\s*(\d+) generated", line)
        if match:
            acceptance.append({"rate": float(match.group(1)), "accepted": int(match.group(2)),
                               "generated": int(match.group(3))})
    return {
        "spec_type": spec_type or "none",
        "model": str(Path(model_path).resolve()),
        "device_profile": {"gpu_layers": gpu_layers, "kv_type_k": kv_type,
                           "kv_type_v": kv_type, "flash_attention": flash,
                           "threads": 4, "context": context_size},
        "log_file": log.name,
        "speculative_acceptance": acceptance,
        "memory_log_lines": [line for line in log.read_text(encoding="utf-8", errors="replace").splitlines()
                              if "buffer size =" in line or "KV buffer" in line],
        "cases": len(CASES), "repeats": repeats,
        "quality_passes": sum(item["quality_pass"] for item in completed),
        "quality_checks": len(completed),
        "mean_ttft_seconds": statistics.mean([x["time_to_first_text_seconds"] for x in completed
                                               if x.get("time_to_first_text_seconds") is not None]) if completed else None,
        "mean_total_seconds": statistics.mean([x["total_seconds"] for x in completed]) if completed else None,
        "mean_decode_tokens_per_second": statistics.mean([x["decode_tokens_per_second"] for x in completed
                                                           if x.get("decode_tokens_per_second") is not None]) if completed else None,
        "mean_prompt_eval_tokens_per_second": statistics.mean([
            x["prompt_eval_tokens_per_second"] for x in completed
            if x.get("prompt_eval_tokens_per_second") is not None]) if any(
                x.get("prompt_eval_tokens_per_second") is not None for x in completed) else None,
        "total_cached_input_tokens": sum(x.get("cached_input_tokens") or 0 for x in completed),
        "mean_cache_reuse_percent": statistics.mean([
            100 * x["cached_input_tokens"] / x["input_tokens"] for x in completed
            if x.get("cached_input_tokens") is not None and x.get("input_tokens")]) if any(
                x.get("cached_input_tokens") is not None and x.get("input_tokens") for x in completed) else None,
        "mean_output_tokens": statistics.mean([x["output_tokens"] for x in completed
                                                if x.get("output_tokens") is not None]) if any(
                                                    x.get("output_tokens") is not None for x in completed) else None,
        "output_by_case": {case["id"]: [item.get("text", "") for item in completed
                                         if item["case"] == case["id"]] for case in CASES},
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--port", type=int, default=18082)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--gpu-layers", type=int, default=28)
    parser.add_argument("--kv-type", choices=("f16", "q8_0", "q4_0"), default="q8_0")
    parser.add_argument("--flash-attention", choices=("on", "auto"), default="on")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--repeat-style", choices=("same", "paraphrase"), default="same",
                        help="repeat exact requests (best-case n-gram reuse) or use a paraphrase on repeat two")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--check-fixtures", action="store_true")
    args = parser.parse_args()
    if args.check_fixtures:
        assert set(VARIANTS) == {"baseline", "ngram-mod", "ngram-simple"}
        assert len(CASES) >= 4
        assert len({case["id"] for case in CASES}) == len(CASES)
        assert all(case.get("alternate_prompt") for case in CASES)
        assert all(("function" in case) ^ ("keywords" in case) for case in CASES)
        print(f"Inference fixtures passed: {len(CASES)} coding/general cases and {len(VARIANTS)} decode variants.")
        return
    if args.repeats < 1 or args.context < 512 or args.gpu_layers < 0:
        parser.error("repeats must be positive, context at least 512, and GPU layers non-negative")
    model_path = args.model.resolve()
    if not model_path.is_file():
        parser.error(f"Model not found: {model_path}")
    runner = runtime.runner_location(RUNTIME)
    version = subprocess.run([runner, "--version"], check=True, capture_output=True, text=True, timeout=10)
    report = {
        "benchmark": "greedy decode strategy comparison",
        "runner": "bundled llama.cpp",
        "runner_version": version.stdout.strip(),
        "model": model_path.name,
        "conditions": {"temperature": 0, "seed": 42, "max_tokens": 128,
                       "case_order": [case["id"] for case in CASES],
                       "repeat_style": args.repeat_style},
        "variants": {},
    }
    for name, spec_type in VARIANTS.items():
        report["variants"][name] = run_variant(
            name, spec_type, model_path, args.port, args.context, args.gpu_layers,
            args.kv_type, args.flash_attention, args.repeats,
            args.repeat_style,
        )
    baseline = report["variants"]["baseline"]["output_by_case"]
    for name, variant in report["variants"].items():
        if name == "baseline":
            continue
        variant["exact_output_match_vs_baseline"] = {
            case: variant["output_by_case"][case] == baseline[case] for case in baseline
        }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, variant in report["variants"].items():
        print(f"{name}: quality={variant['quality_passes']}/{variant['quality_checks']} "
              f"ttft={variant['mean_ttft_seconds']:.3f}s total={variant['mean_total_seconds']:.3f}s "
              f"decode={variant['mean_decode_tokens_per_second']} tok/s")
    print(f"Results: {output}")


if __name__ == "__main__":
    main()

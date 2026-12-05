"""Compare Aider with direct Qwen on the shared local quality fixture."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from threading import Thread
from time import monotonic
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import benchmark_quality_baseline as quality


class Proxy:
    """Forward Aider's OpenAI-compatible calls while recording usage and fixing seeds."""

    def __init__(self, upstream, seed):
        self.upstream = upstream.rstrip("/")
        self.seed = seed
        self.calls = []
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.forward()

            def do_POST(self):
                self.forward()

            def log_message(self, _format, *_args):
                pass

            def forward(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                if self.command == "POST" and self.path.endswith("/chat/completions"):
                    payload = json.loads(body.decode("utf-8"))
                    payload["seed"] = owner.seed
                    payload["cache_prompt"] = False
                    payload["stream"] = False
                    body = json.dumps(payload).encode("utf-8")
                headers = {key: value for key, value in self.headers.items()
                           if key.casefold() not in {"host", "content-length", "connection"}}
                started = monotonic()
                try:
                    response = urlopen(Request(owner.upstream + self.path, data=body or None,
                                               headers=headers, method=self.command), timeout=300)
                    status, response_body = response.status, response.read()
                    response_headers = response.headers
                except HTTPError as error:
                    status, response_body, response_headers = error.code, error.read(), error.headers
                except (OSError, URLError) as error:
                    status, response_body, response_headers = 502, str(error).encode(), {}
                record = {"path": self.path, "status": status, "seconds": round(monotonic() - started, 3)}
                if self.path.endswith("/chat/completions"):
                    try:
                        data = json.loads(response_body.decode("utf-8"))
                        usage = data.get("usage", {})
                        record.update({"input_tokens": usage.get("prompt_tokens"),
                                       "generated_tokens": usage.get("completion_tokens"),
                                       "response": data.get("choices", [{}])[0].get("message", {}).get("content", "")})
                    except (ValueError, IndexError, AttributeError):
                        record["response"] = response_body.decode("utf-8", errors="replace")[:1000]
                owner.calls.append(record)
                self.send_response(status)
                content_type = response_headers.get("Content-Type", "application/json")
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(response_body)))
                self.end_headers()
                self.wfile.write(response_body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


def answer_text(stdout):
    parts = re.split(r"►\s*\*\*ANSWER\*\*", stdout, flags=re.I)
    return parts[-1] if len(parts) > 1 else stdout


def run_aider(workspace_path, task_name, seed, executable):
    workspace = quality.make_workspace(workspace_path)
    task = quality.TASKS[task_name]
    proxy = Proxy(quality.agent.chat.BACKEND, seed)
    try:
        prompt = task["prompt"]
        if task.get("query") or task["kind"] == "edit":
            prompt += "\n\nRepository evidence (same fixture files supplied to other arms):\n"
            prompt += quality.source_evidence(workspace.root)
        files = ["src/pricing.py"] if task["kind"] == "edit" else []
        env = dict(os.environ)
        env["PYTHONPATH"] = ""
        env["LITELLM_LOCAL_MODEL_COST_MAP"] = "False"
        command = [str(executable), "-E", "-X", "utf8", "-m", "aider",
                   "--openai-api-base", proxy.url, "--openai-api-key", "local",
                   "--model", "openai/qwen-coder", "--weak-model", "openai/qwen-coder",
                   "--edit-format", "whole", "--map-tokens", "0", "--no-auto-commits",
                   "--no-auto-test", "--no-gitignore", "--no-add-gitignore-files",
                   "--no-analytics", "--analytics-disable", "--no-check-update",
                   "--no-show-release-notes", "--no-stream", "--no-show-model-warnings",
                   "--no-pretty", "--message", prompt, *files]
        started = monotonic()
        completed = subprocess.run(command, cwd=workspace.root, env=env, stdin=subprocess.DEVNULL,
                                   capture_output=True, text=True, encoding="utf-8", errors="replace",
                                   timeout=300)
        stdout = completed.stdout
        result = {"variant": "aider", "task": task_name, "seed": seed,
                  "return_code": completed.returncode, "stdout": stdout,
                  "stderr": completed.stderr[-4000:], "call_details": proxy.calls,
                  "calls": len([row for row in proxy.calls if row.get("path", "").endswith("/chat/completions")]),
                  "input_tokens": sum(row.get("input_tokens") or 0 for row in proxy.calls),
                  "generated_tokens": sum(row.get("generated_tokens") or 0 for row in proxy.calls),
                  "model_seconds": round(sum(row.get("seconds", 0) for row in proxy.calls), 3),
                  "elapsed_seconds": round(monotonic() - started, 3)}
        if completed.returncode:
            result.update({"passed": False, "error": "Aider returned a non-zero exit code"})
        elif task["kind"] == "edit":
            target = workspace.root / "src/pricing.py"
            changed = target.read_text(encoding="utf-8")
            suite = quality.run_tests(workspace.root)
            result.update({"proposal_valid": "return price - discount" in changed,
                           "test_passed": suite.returncode == 0,
                           "preservation_passed": all(token in changed for token in
                                                       ("price < 0", "discount < 0", "def calculate_total")),
                           "test_output": suite.stderr[-1800:]})
            result["passed"] = all(result[key] for key in
                                   ("proposal_valid", "test_passed", "preservation_passed"))
        else:
            answer = answer_text(stdout)
            score = quality.score_answer(task, answer)
            result.update(score)
            result["passed"] = score["passed"]
        return result
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        return {"variant": "aider", "task": task_name, "seed": seed, "passed": False,
                "error": f"{type(error).__name__}: {error}", "call_details": proxy.calls,
                "calls": len(proxy.calls), "input_tokens": sum(row.get("input_tokens") or 0 for row in proxy.calls),
                "generated_tokens": sum(row.get("generated_tokens") or 0 for row in proxy.calls),
                "elapsed_seconds": 0}
    finally:
        proxy.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", action="append", type=int)
    parser.add_argument("--context", type=int, choices=(4096, 8192), default=4096)
    parser.add_argument("--task", action="append", choices=tuple(quality.TASKS))
    parser.add_argument("--output", type=Path,
                        default=ROOT / ".local-ai" / "quality-baseline" / "results-aider.json")
    parser.add_argument("--check-fixtures", action="store_true")
    parser.add_argument("--aider-python", type=Path,
                        default=ROOT / ".local-ai" / "aider-env" / "Scripts" / "python.exe")
    args = parser.parse_args()
    quality.check_fixtures()
    if args.check_fixtures:
        return
    if not args.aider_python.is_file():
        raise SystemExit(f"Aider Python executable not found: {args.aider_python}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    seeds, tasks = args.seed or [7, 19, 42], args.task or list(quality.TASKS)
    report = {"variant": "aider", "aider_version": "0.86.2 (from local aider-env)",
              "model": quality.agent.chat.MODEL, "context": args.context, "seeds": seeds,
              "tasks": tasks, "cache_prompt": False,
              "design": "Aider receives the same full source fixture in the user prompt as the direct and terminal arms; a local proxy inserts each requested seed, disables prompt caching, and records llama.cpp token usage. Aider's own prompts and edit workflow remain part of this harness comparison.",
              "runs": []}
    process = log = None
    try:
        process, log = quality.ensure_runner(args.output, args.context)
        with tempfile.TemporaryDirectory(dir=args.output.parent) as directory:
            base = Path(directory)
            for seed in seeds:
                for task_name in tasks:
                    row = run_aider(base / f"{seed}-{task_name}", task_name, seed, args.aider_python)
                    report["runs"].append(row)
                    print(f"seed {seed} {task_name} Aider: {'PASS' if row.get('passed') else 'FAIL'} "
                          f"({row.get('calls', 0)} calls, {row.get('input_tokens', 0)} input, "
                          f"{row.get('generated_tokens', 0)} generated, "
                          f"{row.get('elapsed_seconds', 0):.1f}s)", flush=True)
                    report["summary"] = summarize(report["runs"])
                    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    finally:
        if process:
            quality.agent.stop_runner(process)
        if log:
            log.close()
    report["summary"] = summarize(report["runs"])
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2), flush=True)
    print(f"Results saved to {args.output}", flush=True)


def summarize(runs):
    rows = runs
    return {"passed": sum(bool(row.get("passed")) for row in rows), "attempts": len(rows),
            "mean_calls": round(sum(row.get("calls", 0) for row in rows) / max(1, len(rows)), 2),
            "mean_input_tokens": round(sum(row.get("input_tokens", 0) for row in rows) / max(1, len(rows)), 1),
            "mean_generated_tokens": round(sum(row.get("generated_tokens", 0) for row in rows) / max(1, len(rows)), 1),
            "mean_model_seconds": round(sum(row.get("model_seconds", 0) for row in rows) / max(1, len(rows)), 2),
            "mean_elapsed_seconds": round(sum(row.get("elapsed_seconds", 0) for row in rows) / max(1, len(rows)), 2)}


if __name__ == "__main__":
    main()

"""Evaluate mini-SWE-agent's default shell loop on the shared edit fixture."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import benchmark_quality_baseline as quality
import benchmark_edits as edit_benchmark
from benchmark_aider_baseline import Proxy


def run_case(workspace_path, case, seed, max_steps=8):
    fixture = edit_benchmark.make_workspace(workspace_path, case)
    source = "\n\n".join(f"--- {name}\n{(workspace_path / name).read_text(encoding='utf-8')}"
                           for name in sorted(fixture))
    request = case.prompt + "\n\nRepository evidence (same fixture files supplied to other arms):\n" + source
    proxy = Proxy(quality.agent.chat.BACKEND, seed)
    env = dict(os.environ)
    env["MSWEA_GLOBAL_CONFIG_DIR"] = str(ROOT / ".local-ai" / "mini-swe-config")
    env["MSWEA_SILENT_STARTUP"] = "1"
    env["MSWEA_COST_TRACKING"] = "ignore_errors"
    started = monotonic()
    agent = None
    try:
        # Imports happen after redirecting mini-SWE's machine-global config into .local-ai.
        from minisweagent.agents.default import DefaultAgent
        from minisweagent.environments.local import LocalEnvironment
        from minisweagent.models.litellm_model import LitellmModel
        import yaml

        import minisweagent
        package_config = minisweagent.package_dir / "config" / "mini.yaml"
        config = yaml.safe_load(package_config.read_text(encoding="utf-8"))
        model = LitellmModel(
            model_name="openai/qwen-coder",
            model_kwargs={"api_base": proxy.url, "api_key": "local", "custom_llm_provider": "openai",
                          "drop_params": True},
            cost_tracking="ignore_errors",
            format_error_template=config["model"]["format_error_template"],
            observation_template=config["model"]["observation_template"],
        )
        environment = LocalEnvironment(cwd=str(workspace_path), timeout=60)
        bash = Path("C:/Program Files/Git/bin/bash.exe")
        if not bash.is_file():
            raise FileNotFoundError(f"Git Bash not found at {bash}")
        bash_env = ROOT / ".local-ai" / "mini-swe-bash-env.sh"
        bash_env.write_text('python3() { python "$@"; }\n', encoding="utf-8", newline="\n")
        environment.config.env["BASH_ENV"] = "/" + bash_env.drive[0].lower() + bash_env.as_posix()[2:]
        environment.config.env["PATH"] = f"C:\\Python310;{os.environ.get('PATH', '')}"

        def execute(action, cwd="", timeout=None):
            command = [str(bash), "-lc", action.get("command", "")]
            result = subprocess.run(command, cwd=cwd or environment.config.cwd,
                                    env=os.environ | environment.config.env, capture_output=True, text=True,
                                    encoding="utf-8", errors="replace", timeout=timeout or environment.config.timeout)
            observation = {"output": result.stdout + result.stderr, "returncode": result.returncode,
                           "exception_info": ""}
            environment._check_finished(observation)
            return observation

        environment.execute = execute
        agent_config = config["agent"]
        agent = DefaultAgent(
            model, environment,
            system_template=agent_config["system_template"],
            instance_template=agent_config["instance_template"],
            step_limit=max_steps,
            cost_limit=0,
            max_consecutive_format_errors=3,
        )
        result = agent.run(request)
        verified = edit_benchmark.verify(workspace_path, case, fixture)
        metrics = [row for row in proxy.calls if row.get("path", "").endswith("/chat/completions")]
        changed = [name for name, original in fixture.items()
                   if (workspace_path / name).read_bytes() != original.encode("utf-8")]
        report = {"variant": "mini_swe_agent", "task": case.name, "seed": seed,
                  "passed": verified.get("passed", False), "exit_status": result.get("exit_status"),
                  "submission": result.get("submission"), "target_changed": case.target in changed,
                  "changed_files": changed,
                  "verification": verified,
                  "calls": len(metrics), "input_tokens": sum(row.get("input_tokens") or 0 for row in metrics),
                  "generated_tokens": sum(row.get("generated_tokens") or 0 for row in metrics),
                  "model_seconds": round(sum(row.get("seconds", 0) for row in metrics), 3),
                  "elapsed_seconds": round(monotonic() - started, 3), "call_details": metrics,
                  "trajectory": agent.serialize()}
        return report
    except Exception as error:
        metrics = [row for row in proxy.calls if row.get("path", "").endswith("/chat/completions")]
        changed = [name for name, original in fixture.items()
                   if (workspace_path / name).read_bytes() != original.encode("utf-8")]
        verification = edit_benchmark.verify(workspace_path, case, fixture)
        return {"variant": "mini_swe_agent", "task": case.name, "seed": seed,
                "passed": verification.get("passed", False), "exit_status": type(error).__name__,
                "error": f"{type(error).__name__}: {error}", "target_changed": case.target in changed,
                "changed_files": changed, "verification": verification,
                "calls": len(metrics), "input_tokens": sum(row.get("input_tokens") or 0 for row in metrics),
                "generated_tokens": sum(row.get("generated_tokens") or 0 for row in metrics),
                "model_seconds": round(sum(row.get("seconds", 0) for row in metrics), 3),
                "elapsed_seconds": round(monotonic() - started, 3), "call_details": metrics,
                "trajectory": agent.serialize() if agent is not None else None}
    finally:
        proxy.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", action="append", type=int)
    parser.add_argument("--case", action="append", choices=[case.name for case in edit_benchmark.CASES])
    parser.add_argument("--context", type=int, choices=(4096, 8192), default=4096)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--resume", action="store_true", help="Resume completed seed/task pairs from the output JSON.")
    parser.add_argument("--output", type=Path,
                        default=ROOT / ".local-ai" / "quality-baseline" / "results-miniswe.json")
    parser.add_argument("--mini-python", type=Path,
                        default=ROOT / ".local-ai" / "mini-swe-env" / "Scripts" / "python.exe")
    args = parser.parse_args()
    if not args.mini_python.is_file():
        raise SystemExit(f"mini-SWE Python executable not found: {args.mini_python}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    seeds = args.seed or [7, 19, 42]
    selected_names = args.case or ["billing", "regional-discount", "last-stock"]
    selected_cases = [case for case in edit_benchmark.CASES if case.name in selected_names]
    report = {"variant": "mini_swe_agent", "version": "2.4.6", "model": quality.agent.chat.MODEL,
              "context": args.context, "seeds": seeds, "tasks": [case.name for case in selected_cases], "max_steps": args.max_steps,
              "design": "mini-SWE-agent's default v2 prompt and tool-call model are used with the same Qwen3-4B llama.cpp endpoint and complete fixture evidence. A local proxy injects seeds and disables prompt caching. Git Bash provides the shell interface on Windows, with python3 mapped to installed Python 3.10. No per-response token limit is set; the run uses the shared 4K context and an 8-step experimental ceiling. The benchmark reports verified file state and the existing unit suite; this is an edit-only comparison, not general-assistant quality.",
              "runs": []}
    if args.resume and args.output.is_file():
        previous = json.loads(args.output.read_text(encoding="utf-8"))
        if previous.get("variant") != "mini_swe_agent" or previous.get("version") != report["version"]:
            raise SystemExit("Cannot resume: output belongs to a different benchmark or mini-SWE version.")
        report["runs"] = previous.get("runs", [])
    process = log = None
    site = args.mini_python.parent.parent / "Lib" / "site-packages"
    try:
        with tempfile.TemporaryDirectory(dir=args.output.parent) as fixture_dir:
            edit_benchmark.check_fixtures(Path(fixture_dir), selected_cases)
        process, log = quality.ensure_runner(args.output, args.context)
        sys.path.insert(0, str(site))
        os.environ["MSWEA_GLOBAL_CONFIG_DIR"] = str(ROOT / ".local-ai" / "mini-swe-config")
        os.environ["MSWEA_SILENT_STARTUP"] = "1"
        os.environ["MSWEA_COST_TRACKING"] = "ignore_errors"
        with tempfile.TemporaryDirectory(dir=args.output.parent) as directory:
            base = Path(directory)
            completed = {(row["seed"], row["task"]) for row in report["runs"]}
            for seed in seeds:
                for case in selected_cases:
                    if (seed, case.name) in completed:
                        print(f"seed {seed} {case.name} mini-SWE: already recorded; skipping", flush=True)
                        continue
                    row = run_case(base / f"{seed}-{case.name}", case, seed, args.max_steps)
                    report["runs"].append(row)
                    print(f"seed {seed} {case.name} mini-SWE: {'PASS' if row['passed'] else 'FAIL'} "
                          f"({row['calls']} calls, {row['input_tokens']} input, {row['generated_tokens']} generated, "
                          f"{row['elapsed_seconds']:.1f}s; {row['exit_status']})", flush=True)
                    report["summary"] = summarize(report["runs"])
                    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    finally:
        if str(site) in sys.path:
            sys.path.remove(str(site))
        if process:
            quality.agent.stop_runner(process)
        if log:
            log.close()
    report["summary"] = summarize(report["runs"])
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2), flush=True)
    print(f"Results saved to {args.output}", flush=True)


def summarize(runs):
    count = max(1, len(runs))
    summary = {"passed": sum(bool(row.get("passed")) for row in runs), "attempts": len(runs),
            "mean_calls": round(sum(row.get("calls", 0) for row in runs) / count, 2),
            "mean_input_tokens": round(sum(row.get("input_tokens", 0) for row in runs) / count, 1),
            "mean_generated_tokens": round(sum(row.get("generated_tokens", 0) for row in runs) / count, 1),
            "mean_model_seconds": round(sum(row.get("model_seconds", 0) for row in runs) / count, 2),
            "mean_elapsed_seconds": round(sum(row.get("elapsed_seconds", 0) for row in runs) / count, 2)}
    summary["by_task"] = {}
    for task in sorted({row["task"] for row in runs}):
        rows = [row for row in runs if row["task"] == task]
        n = len(rows)
        summary["by_task"][task] = {
            "passed": sum(bool(row.get("passed")) for row in rows), "attempts": n,
            "mean_calls": round(sum(row.get("calls", 0) for row in rows) / n, 2),
            "mean_input_tokens": round(sum(row.get("input_tokens", 0) for row in rows) / n, 1),
            "mean_generated_tokens": round(sum(row.get("generated_tokens", 0) for row in rows) / n, 1),
            "mean_elapsed_seconds": round(sum(row.get("elapsed_seconds", 0) for row in rows) / n, 2),
        }
    return summary


if __name__ == "__main__":
    main()

# AlexanderGPT

[![CI](https://github.com/GAMINpanda/AlexanderGPT/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/GAMINpanda/AlexanderGPT/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![llama.cpp b12734](https://img.shields.io/badge/llama.cpp-b12734-222222?logo=github&logoColor=white)](https://github.com/ggml-org/llama.cpp/releases/tag/b12734)
[![MIT License](https://img.shields.io/github/license/GAMINpanda/AlexanderGPT)](LICENSE)

AlexanderGPT is a local chat and coding assistant built around [llama.cpp](https://github.com/ggml-org/llama.cpp). It can answer general questions, search a selected codebase, propose and verify edits, remember conversation details, and optionally research the web.

> **Project status:** development version; no stable release has been tagged. The main model is Qwen3-4B Q4_K_M. Runtime binaries and model weights are downloaded separately and are not included in this repository.

## What it does

- Terminal agent with workspace search, diagnosis, practice exercises, edit previews, tests, and task history.
- Optional loopback browser controls for the terminal session.
- Local chat UI with SQLite-backed conversation recall, optional review, and optional SearXNG web research.
- Python and C/C++ search and validation providers, with generic support for other file types.
- Approval checks for existing-file changes and path/collision checks for file creation.

The harness is still experimental. Its benchmark results and known limitations are in [EXPERIMENTS.md](docs/EXPERIMENTS.md); the broader design and research notes are in [RESEARCH.md](RESEARCH.md).

## Versions and support

| Component | Version or status |
| --- | --- |
| Python | 3.10 or later; standard library only for the core harness |
| llama.cpp | b12734 is the currently documented and locally tested build |
| Default model | Qwen3-4B, Q4_K_M quantization; download separately |
| Optional coding model | Qwen2.5-Coder-3B Q4_K_M; not yet shown to outperform the default in paired agent tests |
| License | MIT |
| Runtime verification | Windows is tested locally. macOS and Linux launch profiles are provided, but native inference still needs hardware verification. |

The Windows profile was verified with Vulkan on an RX 570 4 GB: 28 of 37 model layers offloaded to the GPU, an 8K runner context, and a 4K-first agent budget. Full GPU offload can exceed available VRAM.

## Quick start: terminal agent

From the repository root, run:

```powershell
python -X utf8 -E -B server/terminal_agent.py --browser --test python -E -B tests/test_harness.py
```

The agent starts a local llama.cpp server when one is not already running, prints a session name, and serves browser controls on a loopback address. Omit `--browser` for a terminal-only session. The `--test` option is optional; when provided, put it last.

Useful commands:

| Command | Purpose |
| --- | --- |
| `/search QUERY` | Find relevant workspace source without an answer-generation call |
| `/ask QUESTION` | Ask about workspace contents |
| `/diagnose ERROR` | Connect an error or failing test to workspace evidence |
| `/edit REQUEST` | Propose a change; existing-file edits require `/apply ID` |
| `/test` | Run the configured test command |
| `/practice TOPIC` | Generate exercises without solutions |
| `/submit CODE` | Review an exercise attempt without running it |
| `/web` | Toggle optional web research for the terminal session |
| `/history` | Inspect recent saved turns |

Start in another repository with `--workspace PATH`. Use `--context 8192` for an 8K agent budget. `--session NAME` resumes a named history in the same workspace. `--connect` reuses the model server already listening on port 8080; `--model PATH` only selects a model when the agent starts its own server.

To try the optional coding model, first download its GGUF and pass its path:

```powershell
python -X utf8 -E -B server/terminal_agent.py --model .local-ai/qwen2.5-coder-3b-instruct-q4_k_m.gguf
```

`--selective-assistance` enables an experimental fast-answer route. It remains off by default because current tests have not shown a latency or token reduction.

## Fresh checkout setup

1. Install Python 3.10+ with SQLite FTS5 and a compatible `llama-server` build. The Windows GPU profile uses the [b12734 Vulkan release](https://github.com/ggml-org/llama.cpp/releases/download/b12734/llama-b12734-bin-win-vulkan-x64.zip); extract `llama-server.exe` and its companion DLLs into `.local-ai/runner/`.
2. Download [Qwen3-4B Q4_K_M](https://huggingface.co/Qwen/Qwen3-4B-GGUF/blob/main/Qwen3-4B-Q4_K_M.gguf) into `.local-ai/Qwen3-4B-Q4_K_M.gguf`.
3. Start the agent command above.

On macOS and Linux, choose a llama.cpp build for the machine and put it in `.local-ai/runner/`, add `llama-server` to `PATH`, or set `LOCAL_AI_LLAMA_SERVER`. Start the standalone browser chat with `sh ./.local-ai/start-chat.sh`; on Windows use `.\.local-ai\start-chat.cmd`. The standalone chat and terminal agent keep separate histories.

See [HARNESS.md](docs/HARNESS.md) for runner settings, Aider, SearXNG, model configuration, and detailed workflows. Keep model files, runner binaries, chat databases, virtual environments, credentials, and personal workspaces local.

## Test and benchmark

Run the regression suite locally:

```powershell
python -X utf8 -E -B tests/test_harness.py
```

The GitHub Actions workflow runs the tests on Python 3.10 and 3.12 across Windows, macOS, and Linux. A separate job checks benchmark fixtures without downloading a model. Live inference benchmarks require the local model and runner and are not run in CI.

## Branch and release workflow

Work on `feature/...`, `fix/...`, or `docs/...` branches and open a pull request to `main`. CI must pass before merging. See [CONTRIBUTING.md](CONTRIBUTING.md) and the pull request template. Public regression tests and model-free benchmark fixtures ship with the source so results remain reproducible; generated reports, private workspaces, model weights, and live-run traces stay local.

GitHub branch protection is configured in repository settings rather than in this source tree. Before relying on the policy, create a ruleset for `main` that requires a pull request and the `CI / required` status check, and blocks force pushes and branch deletion. Current development files are not yet a versioned release. Tag a release candidate such as `v0.1.0-rc.1` for a prerelease, or a stable version such as `v0.1.0` for production; CI validates either and publishes a source archive, marking release candidates as prereleases.

## Repository layout

| Path | Contents |
| --- | --- |
| [`server/`](server/) | Chat server, terminal agent, context and memory, workspace tools, language providers |
| [`web/`](web/) | Browser UI, rendering, and file-selection assets |
| [`tests/`](tests/) | Regression tests |
| [`benchmarks/`](benchmarks/) | Synthetic, model-backed, and external-harness benchmarks |
| [`docs/`](docs/) | Setup, evaluation, experiments, and research sources |
| [`.local-ai/`](.local-ai/) | Launch scripts and optional local runtime configuration |

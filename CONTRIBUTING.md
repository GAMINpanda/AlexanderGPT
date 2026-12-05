# Contributing

## Branches and pull requests

- Keep `main` as the reviewed, releasable branch. Do not commit or push work directly to it.
- Start short-lived branches from the latest `main`: `feature/<topic>`, `fix/<topic>`, or `docs/<topic>`.
- Open a pull request to `main`. Describe user-visible changes, tests run, benchmark evidence, and known limitations.
- Wait for the `CI / required` status check to pass before merging. Squash-merge focused pull requests and delete the branch afterwards.
- Do not rewrite shared `main` history. Rebase a feature branch onto current `main` before merging when it has fallen behind.

These are the repository's intended rules. GitHub branch protection is an account-level setting and must also be enabled in repository settings; see the branch ruleset note in [README.md](README.md#branch-and-release-workflow).

## Changes and evaluation

- Read [CODEX.md](CODEX.md) for the current runtime and repository handoff.
- Run `python -X utf8 -E -B tests/test_harness.py` for code changes.
- Run the relevant benchmark fixture checks for benchmark, routing, retrieval, prompt, or context changes. Live model runs are not required in CI.
- Record model, prompt, evidence supplied, context, seeds, pass criteria, calls, tokens, and elapsed time for live comparisons. Keep raw local traces and model files out of commits.
- Keep new published files within the reviewed allowlist in [.gitignore](.gitignore).

## Releases

Releases use semantic-version tags. Use a prerelease such as `v0.1.0-rc.1` to share a test build; GitHub marks it as a prerelease. Use `v0.1.0` for a stable production release. Both run source tests and fixture checks, then publish a GitHub Release with a source archive. The model weights and llama.cpp binaries are distributed separately. Regression tests and model-free benchmark fixtures remain public in Git; generated reports, model-backed traces, and local data stay ignored.

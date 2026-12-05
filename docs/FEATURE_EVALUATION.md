# Feature evaluation contract

Every new capability and behavior change must have a regression test before it is treated as ready. Changes that affect retrieval, prompts, routing, model context, or answer decisions also need a task-level comparison against the prior behavior, with the model, task inputs, evidence, budget, and seeds held constant. A passing unit suite alone does not demonstrate answer-quality improvement.

## Required evidence by change type

| Change | Required check |
| --- | --- |
| Deterministic logic or safety rule | Unit test for the expected path and a nearby failure/negative case. |
| Retrieval, ranking, or context selection | Fixed relevant and no-gold tasks; report target rank/recall, false positives, bytes or tokens admitted, and latency. Compare the new path with the previous path. |
| Prompt, diagnosis, practice, or answer routing | Same-model paired tasks and seeds, with behavior scored against a small explicit rubric; report correctness, unsupported claims, calls, tokens, and latency. |
| Model choice or intent classifier | Compare models on identical task mix, model files/quantizations, seeds and runtime settings; report verified quality, latency, RAM/VRAM, false action routes, and clarification quality. Measure classifier warm latency and cold load separately. |
| GPU/runtime profile | Change one of model, offloaded layer count, context, KV type, or slot count at a time; record actual startup offload, peak VRAM, prompt and generation speed, and OOMs. |
| Edit or repair workflow | Existing tests preserved, requested behavior verified by the configured command, and baseline comparison where a workflow or prompt changes. |
| New-file or multi-file creation | Confirm every file stays within the workspace, existing paths are preserved, invalid syntax is rejected, and write failures do not leave partial batches; run a model task for realistic natural-language requests. |
| Context compaction | Retention checks for exact identifiers, decisions, constraints, and outstanding work; compare compacted-token count and follow-up answer success against current compaction. |

Record failed and mixed results. Do not call a change an improvement from a single seed or from tests that only confirm its code path executes. Keep small deterministic checks in `tests/`; keep model inference evaluations in `benchmarks/` and outputs under ignored `.local-ai/` paths.

## Current feature coverage

| Capability | Deterministic coverage | Task-level quality comparison |
| --- | --- | --- |
| Python retrieval and edits | Unit tests; edit and large-repository benchmark fixtures | Existing navigation/edit comparisons; retrieval ranking needs broader workflow cases. |
| C/C++ provider | Header/source search and language-dispatch unit tests; retrieval benchmark compares generic, Python-only, and all-provider modes | No model answer-quality comparison yet. The synthetic fixture showed 12/12 Hit@3 in all variants; C++ support moved the header from rank 2 to 1 on one cross-file task. On the 1,730-file CPython fixture all variants retrieved 9/9 targets at rank 1. |
| Diagnosis | Workspace evidence and web-routing unit test | Not measured yet. |
| Practice and submission review | Exercise and submission flow unit tests | One live LeetCode-style generation smoke after prompt revision produced three recognizable algorithm exercises; an earlier draft mismatched sliding-window guidance with negative inputs. No paired/repeated generation evaluation yet, and submission review has no live-model result. |
| Practice-to-workspace file creation | Multi-turn history, batch collision, and rollback tests; live Qwen3-4B smoke generated three Python skeletons in one turn | End-to-end smoke passed in 2 calls (93.61 s). Python syntax validation ran; problem contract quality has not been independently scored or compared with a baseline. |
| Request-intent classifier and source-answer validation | Structured-output/history-routing tests; 31-case model benchmark; current 7-case JSON/text ablation; 5-task equal-evidence terminal benchmark | JSON and labeled text both matched 9/21 route/action cases, with different task strengths. The equal-evidence terminal agent passed 14/15 after fixing a citation-format validator and truncated classifier output. One C++ diagnosis still failed. The agent averaged 34.45 s vs 8.41 s for the direct model. Small synthetic evidence; no route-format switch is justified. See `docs/EXPERIMENTS.md`. |
| External harness comparison | Matched Qwen3-4B/llama.cpp endpoint; Aider 0.86.2 across five tasks/three seeds; mini-SWE-agent 2.4.6 across two edit tasks/three seeds | Aider scored 12/15 by the strict rubric (the three diagnosis answers omitted the required filename despite identifying the bug), averaged 1 call and 68.14 s; terminal agent scored 14/15 at 2 calls and 34.45 s; direct Qwen scored 15/15 at 1 call and 8.41 s. mini-SWE passed 5/6 edits, versus AlexanderGPT 6/6 on the same task/seed pairs; mini-SWE averaged 5.83 calls and 319.42 s versus AlexanderGPT 1 call and 12.55 s. mini-SWE received all fixture files up front while AlexanderGPT retrieved relevant snippets, so token and latency ratios are directional. The repeated mini-SWE run had three format-error exits and one context overflow. See `docs/EXPERIMENTS.md`. |
| Model selection | `--model` runtime override is unit tested | Qwen3-4B and Qwen2.5-Coder-3B have not been compared on the same agent task set. |
| Research-source ranking | Source labeling and URL edge-case tests | Ranking behavior has not been evaluated against relevance or claim support. |
| Conversation compaction | Context budget and history tests | Concision versus retained-fact/follow-up quality not measured yet. |

This table is an outstanding-work list, not a claim that unmeasured features improve model output.

## Retrieval ablation: 2026-11-27

`benchmark_retrieval.py` ran three interleaved repeats of six tasks on the nine-file polyglot fixture. Generic, Python-only, and all-provider search each found all 12/12 relevant targets in the top three. Mean reciprocal rank was 0.875, 0.750, and 0.875 respectively. C++ support raised the declaration target from rank 2 to 1; generic search ranked the test file first for the code-to-test task, while provider-backed search ranked the implementation first. The plausible no-gold query returned irrelevant files in all three repeats for every variant; the exact-identifier no-gold query correctly returned none.

Median search times were 70 ms generic, 110 ms Python-only, and 144 ms with both providers on this tiny Windows fixture. On the pinned 1,730-file CPython fixture, all variants ranked all nine targets first; medians were 588 ms generic, 582 ms Python-only, and 579 ms with both providers. The tiny fixture timings include Git process overhead and are not stable performance estimates. This experiment demonstrates a task-specific ranking tradeoff and a no-gold weakness, not a general quality win. No model inference was used. Results are ignored under `.local-ai/retrieval-benchmark.json`.

# Research and technical source guide

Use this guide when answering programming, debugging, and theory questions. It is a ranking aid, not a guarantee that a source is correct or relevant. Prefer the source closest to the claim and describe what it actually establishes.

## Preferred source types

| Priority | Source type | Good for | Limits |
| --- | --- | --- | --- |
| 1 | Primary specifications, standards papers, official compiler/tool documentation, release notes, and source code | Exact language, compiler, API, version, and diagnostic behavior | Can be dense; check that the document matches the user's compiler and version. A proposal is not automatically part of an adopted standard. |
| 2 | Peer-reviewed conference or journal papers and proceedings | Algorithms, empirical results, methods, and theory | Report the evaluated setup and limitations. A result on one model, dataset, or machine may not generalize. |
| 3 | Preprints and technical reports | Recent work not yet represented in proceedings | Mark publication status explicitly; preprints may change and may not be peer reviewed. |
| 4 | Maintainer-authored explanations, books, and established community references | Accessible explanations and practical examples | Cross-check normative or version-sensitive claims against primary material. |
| 5 | Forums, Q&A, blogs, and search snippets | Finding terminology, reproductions, or leads | Treat as clues. Do not use a snippet alone to support an important claim. |

## Useful C and C++ references

- [WG21 papers](https://www.open-std.org/jtc1/sc22/wg21/docs/papers/) are primary proposals and committee material for C++. Distinguish papers proposing a change from adopted standard wording.
- [cppreference](https://en.cppreference.com/w/) is a detailed community-maintained language/library reference, not the ISO standard. Check version labels and feature-test information.
- [Clang documentation](https://clang.llvm.org/docs/) and [GCC documentation](https://gcc.gnu.org/onlinedocs/) are primary references for their respective compiler behavior, options, diagnostics, sanitizers, and extensions.
- [LLVM documentation](https://llvm.org/docs/) and [CMake documentation](https://cmake.org/cmake/help/latest/) are primary sources for those tools. Check the installed project version.
- [Tree-sitter's parser guide](https://tree-sitter.github.io/tree-sitter/using-parsers/index.html) documents incremental syntax parsing and grammar use. A Tree-sitter parse tree is useful for source structure but is not proof that a C/C++ project builds.
- [Clang's compilation database format](https://clang.llvm.org/docs/JSONCompilationDatabase.html) and [clangd's compile-command design](https://clangd.llvm.org/design/compile-commands) explain why real C/C++ analysis depends on per-file compiler arguments. Missing `compile_commands.json`, macros, target, or include flags can produce misleading diagnostics.
- [SEI CERT C and C++ coding standards](https://wiki.sei.cmu.edu/confluence/) provide security and reliability guidance; treat each recommendation in its stated language/version context.

## Research venues and repositories

- Prefer the publisher or proceedings page when available: [ACM Digital Library](https://dl.acm.org/), [USENIX proceedings](https://www.usenix.org/publications/proceedings), [IEEE Xplore](https://ieeexplore.ieee.org/), [ACL Anthology](https://aclanthology.org/), and [Proceedings of Machine Learning Research](https://proceedings.mlr.press/).
- [OpenReview](https://openreview.net/) hosts both reviews/submissions and published proceedings; verify the venue and decision rather than inferring acceptance from a page existing.
- [arXiv](https://arxiv.org/) is a preprint repository. Identify a later peer-reviewed version when one exists; otherwise say that the cited version is a preprint.
- For agent and harness work, relevant venues include ICSE, FSE, ASE, ISSTA, PLDI, POPL, OSDI, SOSP, and peer-reviewed ML/NLP conferences. The venue is evidence of review, not proof that a paper's claims apply to this project.

## Evidence and citation rules

1. Search primary documentation for compiler errors, APIs, flags, and version-specific behavior. Search papers for empirical research questions and theoretical results.
2. Open the source page and inspect the relevant section. A search result title or snippet is not adequate evidence for a material claim.
3. Cite claims near the sentence they support. Distinguish a paper's result from our inference about AlexanderGPT.
4. Give version, compiler, platform, and benchmark details when they affect the answer. For diagnosis, separate observed error text from candidate causes and explain what check would distinguish them.
5. If credible sources disagree or evidence is missing, say so and ask for the missing version, build command, code, or expected behavior when needed.

The web search provider can return low-quality or stale results. Domain preference is only a retrieval hint; it cannot replace reading and validating the source.

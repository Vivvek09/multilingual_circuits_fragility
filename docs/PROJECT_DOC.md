# Project doc

The living project doc (codebase map, implementation details, how to run, results so far, open issues, changelog) is kept as a Claude Doc:
https://claude.ai/artifact/WgB7xf3Q1dLPKvgGPv3XG2

The same material, in repository form:
- `README.md`: research question, pre-registered hypotheses, design, run commands, compute, plan.
- `paper/draft.md`: write-up skeleton.

Status (2026-12-02):
- 18/18 unit tests pass.
- The CPU smoke run passes all stages.
- Qwen2.5-0.5B pilot (partial): reference 0.588 and INT8 0.584 top-1 accuracy.
- No Gemma-2-2B results yet.

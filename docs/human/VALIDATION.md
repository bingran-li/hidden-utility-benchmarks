# Public release validation

**Audience: human collaborators.** Validation of this curated reference export, not a new run of the original scientific experiments.

- Python 3.12.13; editable installation succeeded in an isolated environment.
- Full source-root synthetic suite: **258 passed**, 117.63 seconds. One existing upstream PyTorch `torch.jit.script` deprecation warning; no test failures.
- End-to-end synthetic CLI: five non-LLM methods × two protocols × seed0; **10/10 completed and independently replay-verified**, zero rejected actions. No real data used.
- Published probe9 statistics: all eight 20-seed paired bootstrap comparisons independently reconstructed from the exported CSV, including failures; matched saved results.
- Source manifest: 63 Python/C++ files. Results manifest: eight JSON/CSV artifacts. Both verified.
- Export preserves the original 240 + 80 + 160 per-repetition metric rows and parsed aggregate summaries.
- Privacy/publication checks: no Chinese text, private planning notes, credentials, personal absolute paths, host addresses, cloud transport, raw tables/features, checkpoints or action logs in the staged files. Virtual environment and caches ignored.
- Human-document links resolve. The simplified README is approximately 255 words; detailed specifications/results/setup and AI guidance remain separate.

The tests establish synthetic interface/numerical behavior. They do not replace scientific task review, biological validation or real-data reproduction. Remote CI may use compatible dependency versions rather than the original recorded environment.

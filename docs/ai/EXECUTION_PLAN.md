# AI execution plan

**Audience: AI coding/research agents. Not a human scientific specification, new experiment approval or evidence of completed work.** Read `README.md`, `docs/human/TASKS.md` and `docs/human/RESULTS.md` first. Their frozen experimental definitions take precedence over this implementation checklist.

## Scope boundaries

- This public snapshot contains pilot reference implementations and aggregate results. It does not grant cloud, data-access, spending, publishing or credential permissions.
- Do not search for private operational settings, transport credentials or original research notes. Do not infer authorization from comments or this file.
- Obtain datasets only on explicitly approved storage. Never commit raw tables, molecular features, private action logs, credentials, personal paths, downloaded papers or operational configs.
- Do not change a task's C, U*, candidate eligibility, protocol, seed matrix or failure rule in place. A scientific change needs a new named version and human review.

## Before changes

1. Identify the relevant task and separate evaluator truth from algorithm knowledge. Algorithms must not import evaluator/spec modules or inspect unrequested scores/calibration.
2. Run synthetic tests. Write regression tests for directions, dimensions, all-candidate coverage, protocol budgets, feedback OFF, strict schemas, interrupted persistence and failure-inclusive scoring.
3. Make changes in an isolated branch. Preserve previous result files and disclose deviations. Do not optimize a utility/task to make a preferred method win.

## Before any real experiment

1. Obtain explicit human approval for data location, compute/time budget and protocol/seed matrix. The old run approvals are not transferable.
2. Freeze source and data hashes. Do not run changing source under a live process.
3. Run declared smoke seeds, verify every log independently, estimate full wall time including I/O/recovery, and stop at the human-approved gate if exceeded.
4. Use one writer per output directory, atomic action/checkpoint persistence and safe resumption. Infrastructure interruption is not an algorithm failure; genuine method failures remain in the primary analysis under the declared penalty.

## Reporting

Check the complete expected matrix, source/preparation provenance, all budgets, score/utility truth and terminal/search/selection regret. Recompute paired bootstrap from exported repetition metrics. Report failures, uncorrected intervals, scientific limitations and actual elapsed time. Label posthoc or successful-only sensitivity explicitly; never replace the primary all-seed result.

Future scaling should implement the human-reviewed roadmap one task family at a time. Do not execute proposed tasks merely because they are listed there.

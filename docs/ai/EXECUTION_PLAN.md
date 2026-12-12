# AI execution plan

**For AI coding agents—not a scientific specification or experiment authorization.** Read the [task contract](../human/TASKS.md) and [completed results](../human/RESULTS.md) first. Human specifications take precedence.

## Change

1. Work on a separate branch; preserve historical results.
2. Keep algorithms separate from evaluator truth. Never use unrequested scores or hidden utility/calibration.
3. Add synthetic regression tests, then run the full suite.
4. Changes to utility, eligibility, protocol, seeds or failure rules require a new version and human review. Do not select tasks to make a preferred method win.

## Experiment

1. Obtain approval for data location, compute budget and experiment matrix; previous approvals do not transfer.
2. Freeze source/data hashes. Use a new output directory, one writer and atomic checkpoints.
3. Run smoke tests, independently verify logs and estimate full wall time before scaling.
4. Distinguish infrastructure interruptions from method failures. Retain genuine failures under the declared scoring rule.

## Report

Verify the complete matrix, provenance, budgets and scores. Recompute paired statistics; report all repetitions, failures, limitations and actual time. Keep posthoc sensitivity separate from primary results.

Never publish raw data, features, private logs, credentials or operational settings. This plan grants no resource or publishing permissions. The [scaling roadmap](../human/ROADMAP.md) is a proposal, not work to launch automatically.

# Experiments and conclusions

**Audience: human collaborators.** Completed exploratory pilots; no LLM or context-ON comparison is included. Negative paired differences favor the first method. All intervals are uncorrected percentile 95% paired bootstrap intervals with 10,000 resamples. Bootstrap seeds: Redoxmers 20261207; probe9 20261209.

## Redoxmers: 240 main episodes, 20 seeds

All 240 main episodes independently verified, with no algorithm failures. Mean M3 terminal regret:

| Method | Alternating | Multi-stage |
|---|---:|---:|
| Random | 0.431479 | 0.430935 |
| EHVI + HV | 0.003835 | 0.003835 |
| ParEGO + HV | 0.005092 | 0.005092 |
| EI-UU ON | 0.016016 | 0.002892 |
| EI-UU OFF | 0.002496 | 0.002496 |
| Oracle (privileged diagnostic) | 0.000000 | 0.000000 |

Feedback ON minus OFF:

| Protocol | Mean difference | 95% CI |
|---|---:|---|
| Alternating | +0.013520 | [+0.002389, +0.025537] |
| Multi-stage | +0.000396 | [−0.005574, +0.007341] |

ON is worse than OFF, EHVI and ParEGO in Alternating; Multi-stage differences against those methods are not detected. EI-UU beats Random under both protocols. Full comparisons are in [summary.json](../../results/redoxmers/summary.json). Low regret for no-feedback baselines makes this a weak case for demonstrating useful utility feedback at M3.

### Separate 80-episode, 2×2 diagnostic

Factors: posterior used in search (S0/1) and final recommendation (R0/1). Query times are fixed to the original ON schedule; common random numbers are indexed by property evaluation. R0/R1 share each search pool. This is not a rerun of the original KG policy ranking.

| Arm | Mean regret |
|---|---:|
| S0R0 | 0.002496 |
| S0R1 | 0.019451 |
| S1R0 | 0.010104 |
| S1R1 | 0.021133 |

Posterior-based recommendation increases regret with either fixed search arm: +0.016955, CI [+0.007296, +0.027499] for S0; +0.011029, CI [+0.002402, +0.020719] for S1. Search-factor intervals cross zero. S also changes future query objects and posteriors, so it is not a pure direct search effect. The diagnostic supports a misspecification/recommendation mechanism without proving that it explains the entire original gap.

## DOCKSTRING probe9: 160 episodes, 20 seeds

All 160 terminal logs independently verified twice. **157 successful episodes** completed 60 property evaluations. Three seed-8 GP-fitting failures occurred after 18 evaluations: OFF under both protocols, and ON under Multi-stage. They are included, not replaced, at worst-finite-utility regret **0.8160290191**. The initial 24 smoke episodes exactly reproduce full-run scientific metrics, counters and status.

| Method | Alternating mean regret | Multi-stage mean regret |
|---|---:|---:|
| EI-UU ON | 0.218899 | 0.230279 |
| EI-UU OFF | 0.410550 | 0.410550 |
| ParEGO + HV | 0.672504 | 0.672504 |
| Random | 0.341763 | 0.314225 |

| Protocol | Paired contrast | Mean difference | 95% CI |
|---|---|---:|---|
| Alternating | ON − OFF | −0.191651 | [−0.303041, −0.089212] |
| Alternating | ON − ParEGO | −0.453606 | [−0.503760, −0.397557] |
| Alternating | ON − Random | −0.122864 | [−0.179295, −0.059045] |
| Alternating | OFF − ParEGO | −0.261955 | [−0.359277, −0.157405] |
| Multi-stage | ON − OFF | −0.180270 | [−0.268351, −0.097499] |
| Multi-stage | ON − ParEGO | −0.442225 | [−0.504915, −0.359991] |
| Multi-stage | ON − Random | −0.083946 | [−0.156734, +0.001441] |
| Multi-stage | OFF − ParEGO | −0.261955 | [−0.359277, −0.157405] |

- Feedback ON improves on OFF and the actual finite-budget ParEGO + HV policy under both protocols.
- Against Random, Alternating shows an improvement. The Multi-stage interval crosses zero: no difference is detected in the primary failure-inclusive analysis.
- ParEGO mean search loss is about 0.211 and selection loss 0.462; EI-UU ON selection loss is about 0.030/0.047. The observed shortlist deficit is larger than its search deficit, but this is accounting—not a controlled causal ablation.
- Random search loss (about 0.185) is comparable to EI-UU ON (0.189/0.183); a strong property-search advantage over Random is not established.

## Known-attribute landscape diagnostic—not ParEGO

The exact nine-dimensional probe9 Pareto front has 3,195 points; maximum utility is 0.84155, with 14 front points within 0.05 of that maximum. Full-library standardized greedy HV selects three points whose best utility is 0.51039, giving regret 0.33115. The equivalent Redoxmers known-f greedy-HV regret is 0.0008899.

These use different candidate pools and scaling from finite-budget optimization. Greedy HV is not a globally optimal three-point HV set. Complete fronts still contain a monotone-utility optimum.

## Verification, timing and limits

Independent replay checks legal actions, exact responses/states, orientation, budgets, stages, utility truth, source/preparation provenance, initial-seed pairing and score decomposition. probe9 full-table utility was independently recomputed; the 35-file scientific source manifest and input hashes matched. Before the original run, 83 synthetic regression tests passed locally and on the execution CPU. This sanitized public package has a separate release test record and is not byte-identical to private operational snapshots.

probe9 summed logged episode wall time was about 5.775 hours; end-to-end time exceeded 21 hours because of interruptions and recovery overhead, missing the initial approximately seven-hour estimate. Failures and timing limitations are part of the record.

The cases differ in environment, utility, inputs and GP behavior—not just output count. They do not establish that dimension causes feedback benefit, that all HV policies fail, or that docking desirability predicts biology. Cross-task absolute-regret comparisons depend on utility scaling. These are development pilots, not held-out benchmark generalization.

## Evidence files

- [Redoxmers aggregate](../../results/redoxmers/summary.json), [all 240 repetitions](../../results/redoxmers/replicates.csv).
- [Diagnostic ablation](../../results/redoxmers-ablation/summary.json), [all 80 repetitions](../../results/redoxmers-ablation/replicates.csv).
- [probe9 aggregate](../../results/dockstring-probe9/summary.json), [all 160 repetitions](../../results/dockstring-probe9/replicates.csv), [landscape](../../results/dockstring-probe9/landscape.json).

Only derived aggregate and per-repetition metrics are published. Raw tables, feature matrices and full action logs are absent; re-verifying original real-data logs requires separately authorized upstream data and logs.

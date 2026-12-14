# Redoxmers utility landscapes

**Version 1 · Development benchmark · 12 scenarios on one response table**

The original Redoxmers utility puts all 15 of its highest-ranked designs in the first three Pareto layers. With the new `deep` utility, the top 15 fall in layers 19–23. The designs, tabulated properties, reference directions and evaluation budgets stay fixed. Only the mapping from properties to utility changes.

![Distribution of high-utility designs over the 27 Pareto layers. The aligned scenario peaks on layer 1, deep peaks on layer 21, and bimodal splits into two groups.](redoxmers-depth.png)

## What changed

The [evaluator](../../bench/scenarios.py) adds 11 synthetic preferences under `redoxmers-landscapes/1`. Both Redoxmers runners accept `--scenario`. Omitting it selects `original` and preserves the pilot utility. The [independent verifier](../../verifier/verify.py) reconstructs each scenario and checks the observations, recommendations and scores. The [analysis command](../../bench/landscapes.py) computes the [aggregate results](../../results/redoxmers/landscapes-v1.json) without running an optimizer.

These scenarios are controlled stress tests. Their targets and scales were chosen with the response geometry in view, without selecting for any algorithm's performance. They do not represent validated battery requirements or 12 independent datasets. The original [task specification](TASKS.md) and [pilot results](RESULTS.md) remain in place.

## Where the best designs are

The [Olympus table at revision 440b6b58](https://github.com/the-matter-lab/olympus/tree/440b6b58/src/olympus/datasets/dataset_redoxmers) has 1,408 designs. Its SHA-256 matches the original pilot. Minimizing all three responses gives **22 front designs and 27 layers**. Layer 1 contains the nondominated designs. Remove that layer and repeat to get layer 2, then layer 3, and so on. Equal response vectors share a layer.

The high-utility set includes the top 1% by score, rounded up to 15 designs, plus every design tied at the cutoff. For example, `diffuse` has 541 equally good maxima. Breaking that tie by row order would hide the size of the plateau.

| Scenario | On front / high set | Enrichment | Median layer | Median distance | Radius | Front gap |
|---|---:|---:|---:|---:|---:|---:|
| `original` | 6 / 15 | 25.6× | 2 | 0.058 | 0.165 | 0 |
| `aligned` | 22 / 22 | 64.0× | 1 | 0.000 | 0.257 | 0 |
| `localized-e` | 5 / 15 | 21.3× | 2 | 0.058 | 0.088 | 0 |
| `localized-g` | 6 / 15 | 25.6× | 2 | 0.122 | 0.124 | 0 |
| `near` | 2 / 15 | 8.5× | 3 | 0.087 | 0.074 | 0.348 |
| `shallow` | 0 / 15 | 0× | 4 | 0.100 | 0.075 | 0.518 |
| `transition` | 0 / 16 | 0× | 6.5 | 0.155 | 0.049 | 0.771 |
| `central` | 0 / 15 | 0× | 14 | 0.343 | 0.050 | 0.994 |
| `deep` | 0 / 15 | 0× | 21 | 0.599 | 0.059 | 0.933 |
| `bimodal` | 2 / 15 | 8.5× | 19 | 0.532 | 0.350 | 0.043 |
| `diffuse` | 0 / 541 | 0× | 13 | 0.355 | 0.184 | 0.319 |
| `interaction` | 0 / 15 | 0× | 12 | 0.386 | 0.167 | 0.946 |

- **Enrichment** divides the front fraction in the high set by the library fraction, 22/1,408. A value of 1× means equal representation.
- **Distance** measures the Euclidean distance to the closest actual front design in all three min–max scaled coordinates. **Radius** is the root mean squared distance of the high set to its own centroid in those coordinates. A large radius can reflect a broad region or separate clusters.
- **Front gap** subtracts the best utility on the entire front from the best utility in the library. It is the minimum regret achievable if recommendations must come from the true front. The JSON also includes the full layer histogram and count within 0.05 of maximum utility. Absolute gaps depend on the utility scale.

### What the comparisons show

The five scenarios from `near` through `deep` move one target while keeping its width constant. The median layer moves from 3 to 21. The gap peaks at `central` because the best available design there matches the target more closely than the best design in `deep`. Distance alone cannot predict regret.

The pattern persists at **5%**. The five median layers are 4, 5, 6, 14 and 20. None of the top 71 designs in `transition`, `central` or `deep` lie on the front. In `shallow`, four front designs enter the larger set.

The `bimodal` scenario illustrates why we track the distribution. Six high-utility designs lie in layers 1–3 and nine in layers 18–20. The median of 19 hides the shallow group. A front-only shortlist can still get within 0.043 of the global optimum.

**These measurements do not rank algorithms.** A finite-budget EHVI run builds a front from evaluated designs. A point dominated in the full library can still appear on that observed front. EI-UU also faces a challenge because its linear preference model assumes lower values always help. Compare search loss and selection loss separately when running these tasks.

## Utility definitions

The original utility still uses the physical units in [TASKS.md](TASKS.md). For the new scenarios, let `z = (d, e, g)` denote absorption deviation, reduction potential and solvation energy, each scaled to [0, 1] using its full-library minimum and maximum. The evaluator clips extrapolated Oracle draws to this box. Write `B(t, w) = exp(−‖z − t‖² / (2w²))`.

| Scenario | Utility rule |
|---|---|
| `aligned` | Let m be the largest simultaneous improvement available over z, computed as max over front points p of min over coordinates j of (zⱼ − pⱼ). Score exp(−max(0, m) / 0.08). All front designs score 1. A dominated design can tie if no other design improves every coordinate strictly. |
| `localized-e`, `localized-g` | Score exp(−0.5 × maxⱼ(zⱼ / sⱼ)²). The scales s are (0.08, 0.11, 0.38) and (0.17, 0.20, 0.12), respectively. The largest scaled cost limits utility. |
| `near`, `shallow`, `transition`, `central`, `deep` | B(t, 0.085) with respective targets (0.07, 0.18, 0.35), (0.10, 0.20, 0.34), (0.16, 0.25, 0.45), (0.32, 0.42, 0.60), (0.50, 0.60, 0.72). |
| `bimodal` | Take the larger of B((0.05, 0.09, 0.34), 0.085) and B((0.48, 0.55, 0.70), 0.06). |
| `diffuse` | Score 1 inside the box extending 0.20 in each direction from the central target. Outside, apply B with width 0.12 centered on the nearest point in the box. |
| `interaction` | Score exp(−0.5 × [((g − 0.25 − 0.90d² − 0.40e) / 0.03)² + ((d + e − 0.75) / 0.12)²]). The preferred g changes with d and e. |

The public directions define the reference Pareto problem. Only the original, aligned and localized scenarios guarantee monotone preferences. The evaluator keeps the scenario ID, parameters and global statistics out of the method's input. The privileged Oracle alone receives the utility callable. Keep context off for matched comparisons so a description of the original preferences cannot bias the new tasks.

## Reproduce or run

Follow [setup](USAGE.md) and place the upstream `data.csv` and `config.json` in a local directory outside Git. Substitute that directory for `DATA` below. Use a fresh output path for each run. The report uses the canonical table. Other tables are marked in the output and can produce different landscapes.

```bash
python -m bench.landscapes --data-dir DATA --top-percent 1 --out comparison.json
python -m pilot.run_methods --data-dir DATA --scenario central --no-context --methods ehvi,eiuu --protocols alternating,multistage --seeds 0 --out central-smoke
python -m verifier.verify --data-dir DATA --scenario central --require-standard --log central-smoke/eiuu-alternating-s0.jsonl
```

To compare all 12 scenarios, the pilot runner reuses one table and repeats the same seeds for every scenario. The following example runs 24 episodes. Each scenario gets its own log directory. The combined `summary.json` records the scenario, feedback setting, seed, method, protocol, status, regret, search loss and selection loss for each episode.

```bash
python -m pilot.run_methods --data-dir DATA --scenario all --no-context --methods random --protocols alternating,multistage --seeds 0 --out suite-smoke
```

Use `--top-percent 5` to check sensitivity. Use the same seeds across scenarios and a fresh output directory with `--no-utility-feedback` for a paired comparison. The standard protocols still allow 60 property evaluations, up to six utility observations and a final shortlist of three. The low-level `bench.runner` also accepts `--scenario`. Python callers can use `load_instance(data_dir, scenario="deep")`.

## Validation and provenance

The independent scorer reproduced all 16,896 utility values within 10⁻¹² and the complete maximizing sets for all 12 scenarios on the canonical library. [Synthetic tests](../../tests/test_landscapes.py) cover both feedback protocols, hidden information, tied cutoffs, layer calculations and altered calibration. The new aggregate file contains no raw rows. All eight historical result hashes remain unchanged. Source manifests now use forward slashes across platforms and Git keeps the C++ source in LF format to preserve its recorded hash on Windows.

Six synthetic `central` episodes with EHVI, EI-UU and Oracle across both protocols completed and passed independent replay. The Windows suite passed 266 tests and encountered eight platform issues involving path semantics, symlink privileges, directory sync and unavailable g++. All eight passed under Ubuntu. A subsequent focused run also passed the new paired-run test for `--scenario all`. These checks cover 275 distinct tests across environments.

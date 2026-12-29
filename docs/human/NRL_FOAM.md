# NRL firefighting foams v1

The [implementation guide](../../bench/README.md) includes the workbook mapping, file schemas, worked utility example and executable checks for the evaluator.

This finite-library benchmark asks which formulation a buyer would prefer given measured fire performance and, for some formulations, estimated ingredient cost. Each design has a deterministic lookup response. The evaluator maps that response to a hidden utility. The release contains data preparation, a query interface and descriptive statistics only.

## What the workbook supports

The source is the [Hinnant et al. (2025) ACS Omega study](https://pmc.ncbi.nlm.nih.gov/articles/PMC12461422/) and its [second supporting file](https://doi.org/10.1021/acsomega.5c01726.s002), ACS Figshare version 1, file 57807692. The [source record](https://api.figshare.com/v2/articles/30087254) lists [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Respect those terms for the workbook and derived data. The repository includes code and an [aggregate audit](../../results/nrl-foam/geometry.json). Row-level files stay local under ignored directories.

| Pool | Designs | Observed non-extinction | Meet both screening targets | Use |
|---|---:|---:|---:|---|
| Formulation catalog | 195 | — | — | All entries in the formulation key |
| Gasoline | 56 | 5 | 35 | Performance utility |
| Recipes | 22 | 4 | 12 | Matched control and all cost preferences |

The 195 names cover different experiments. Only 75 gasoline profile columns are present, representing 67 distinct formulation and aging combinations. A profile can contain multiple flow rates. One formulation may have repeated profiles. Counting all profiles as independent candidates would duplicate designs.

### Selection and missingness

1. The catalog ID is the row in *Formulation Name Data* minus four. Trim whitespace, remove trial suffixes for matching and retain aging as a separate flag. Pair flow, expansion, spread and extinction using fuel, worksheet column and row. Even trial labels can repeat.
2. For the primary screen, exclude Cap and Buckeye references (14 catalog entries), explicit saltwater variants (2), entries without unaged gasoline measurements (118 more) and those without an eligible pair (5 more). These are disjoint counts in selection order. The reference filter does not establish the fluorine content of the remaining candidates.
3. Use the **19 cm gasoline pan** at a nominal foam flow of **1,500 mL/min ±10%**. This gave the highest coverage on the declared candidate grid below. Require an expansion measurement and either a numeric extinction time or a recorded failure. Spread is optional.
4. Select the single closest eligible flow. Break ties by column then row, irrespective of performance. Fourteen designs have multiple eligible rows. This keeps each observation paired and avoids selecting the fastest result. Actual selected flows range from about 1,358 to 1,635 mL/min.

| Target flow (mL/min) | 500 | 600 | 900 | 1,000 | 1,200 | 1,500 | 1,800 | 2,000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eligible designs at ±10% | 29 | 34 | 39 | 25 | 49 | 56 | 43 | 50 |

An observed failure has a null extinction time and zero speed. A missing time remains missing and cannot enter the score. The same distinction holds for coverage. An invalid flow cell retains an error flag. The archive keeps incomplete rows with any reported field, including 917 heptane rows and 595 gasoline rows. No interpolation, predicted measurements or substitution of heptane for Jet A is used.

Flow influences performance. Unequal trial counts and which formulations advanced to testing can bias this pool. Treat scores as conditional on a selected observation. Other rates or repeats could change the rankings.

## Design, response and preference

**Design x.** Parse nominal weight percentages in solution from the formulation names. Encode material presence, dose and unknown-dose indicators in separate blocks. Unknown product formulations retain an identity code. Zero in the dose block requires the matching indicators for interpretation. Proprietary product codes often provide little information about chemical similarity. The feature matrix uses the vocabulary of the active pool and excludes experimental outcomes.

**Response y.** In the gasoline screen, maximize expansion ratio E and extinction speed S in reciprocal minutes. For successful extinction in t seconds, S = 60/t. Failure gives S = 0. The recipe pool adds a third response, ingredient cost C to minimize. The cost rule is deterministic from the recipe and is revealed with the other properties. All nine recipe scenarios share identical IDs, features and responses. Only utility changes.

**Screening targets.** [MIL-PRF-32725 Amendment 2](https://quicksearch.dla.mil/qsDocDetails.aspx?ident_number=285047), Tables I and II, gives a minimum expansion of 7 and a maximum of 60 seconds for the 28 ft² full-strength unaged gasoline test. We borrow these as numerical anchors. The NRL pan size, delivery and expansion measurements differ from the specification. Burnback, 25% drainage and other qualification requirements are outside the score. **No score establishes MIL compliance, safety or suitability for deployment.**

### Performance first

The two desirabilities are 0.5 at their respective anchors, saturate above them and combine geometrically. This keeps the score informative on both sides of the targets. The curves and all buyer preferences are benchmark assumptions.

~~~text
P = sqrt( E² / (E² + 7²) × S² / (S² + 1) )
H = 1 if E ≥ 7 and S ≥ 1, otherwise 0
~~~

### Add ingredient cost

Prices are synthetic relative units per kilogram of material. Assign 1 to DGBE, 2 to commercial ingredients and 8 to laboratory-synthesized materials using the source key. Omit water, processing, packaging, scale effects and procurement overhead. The 0.02 scale corresponds to 1 wt% of a material priced at 2. It puts affordability A at 0.5 there. Product concentrates, unresolved commercial codes and unknown doses receive no cost. These assumptions provide a sensitivity study without implying actual supplier economics.

~~~text
C = sum_i (wt_pct_i / 100) × price_i
A = 1 / (1 + C / 0.02)
~~~

| Scenario | Pool | Utility | Buyer interpretation |
|---|---|---|---|
| `screen` | Gasoline | P | Smooth preference for fire performance |
| `recipe_control` | Recipes | P | Same preference on the costable subset |
| `discount_{25,50,75,100}` | Recipes | (1 − w)P + wPA | High ingredient cost discounts performance |
| `procurement_{25,50,75,100}` | Recipes | (1 − w)P + wHA | Savings count only if both targets are reached |

The suffix gives w in percent. Every non-extinction scores zero. At 100% procurement weight, the cheapest recipe meeting both targets wins and all misses tie at zero. The procurement family was added after inspecting the smooth discount results. Treat it as exploratory. Compare cost scenarios with `recipe_control` to hold the candidate pool fixed.

## Where high utility lies

The [audit](../../results/nrl-foam/geometry.json) computes exact nondominated layers over the complete pools. Layer 1 is the Pareto front. The gap is the global maximum utility minus the maximum among front designs. The top decile rounds up and includes all ties at the cutoff.

| Scenario | Winner layer on performance alone | Performance front gap | Top decile on performance front |
|---|---:|---:|---:|
| Screen | 1 | 0 | 5/6 |
| Recipe control | 1 | 0 | 3/3 |
| Discount 100% | 1 | 0 | 2/3 |
| Procurement 50% | 1 | 0 | 2/3 |
| Procurement 75% | 3 | 0.0153 | 1/3 |
| Procurement 100% | 4 | 0.0737 | 2/6 |

The smooth discounts reorder recipes but retain the control winner at every tested weight. The procurement rule can favor a recipe dominated in fire performance. Its 100% winner clears the expansion target by only about 0.033, making that ranking sensitive to measurement variation.

**The front depends on the response definition.** Five of the 22 recipes are nondominated in expansion and speed. Adding cost expands that front to 12. All recipe scenarios have zero gap on the three-response front. The utilities are weakly monotone in their favorable directions, so a dominating recipe cannot score worse. These scenarios test the effect of including cost and changing buyer preferences. They provide no evidence of a method's performance or of a strictly interior optimum in the complete response space.

## Reproduce locally

Run from the repository root in a Python 3.12+ environment. The preparation step verifies the workbook SHA-256 and requires a new output directory. The audit prints to stdout by default. Use `--out` with a fresh filename to save a comparison.

~~~powershell
python -m pip install -e ".[foam,test]"
New-Item -ItemType Directory -Force -Path data/nrl
Invoke-WebRequest -Uri https://ndownloader.figshare.com/files/57807692 -OutFile data/nrl/ao5c01726_si_002.xlsx
python -m bench.foam.prepare --out prepared/nrl-v1
python -m bench.foam.audit --data-dir prepared/nrl-v1
python -m pytest -q tests/test_foam.py tests/test_protocols.py tests/test_instance_scoring.py
~~~

The local directory contains the following files.

| File | Contents |
|---|---|
| `catalog.json` | All formulation names, ingredient codes, nominal percentages and price tiers |
| `manifest.json` | Input identity, output hashes, scenario definitions and coverage counts |
| `private/fire.json` | Paired observations with source coordinates, aging and status fields |
| `private/auxiliary.json` | Surface and interfacial tensions in mN/m and foam height histories in cm versus minutes over heptane at 60 °C and gasoline at 35 °C |
| `private/exclusions.json` | One reason for every catalog entry outside the gasoline screen |
| `private/responses.json` | Selected observations, speed, cost and trial counts |
| `private/targets.csv` | Dense pool IDs, catalog ID, responses and all ten utilities. Empty recipe fields indicate ineligibility |

The following example opens an evaluator without running an optimizer.

~~~python
from bench.foam import load_task
from bench.protocol import MultiStageConfig

task = load_task("prepared/nrl-v1", scenario="procurement_75")
public, session = task.start()
staged_public, staged_session = task.start(MultiStageConfig(evals_per_stage=4))
~~~

Use `task.start()` for the foam-specific public schema. Only pass the public message and replies from `session.step(action)` to an external method. Keep the instance, files, session object and scoring logic private. Use `bench.instance.score_episode` for evaluator-side scoring. Pool IDs are zero-based and local to each pool. Join by catalog ID across pools. The example uses provisional budgets of 12 evaluations, three alternating utility queries and a shortlist of three. The staged example has three rounds of four evaluations. These choices illustrate the interface. No method comparison or experiment budget has been fixed.

# NRL firefighting foam benchmark

**Version `nrl-foam-v1`** turns the NRL workbook into a finite hidden-utility task. Given a formulation **x**, the evaluator looks up its response **y = f(x)**. A separate buyer preference **U(y)** determines the value of that response. The data and ten utility scenarios are ready for inspection. No optimization methods have been run on this task.

| Start here | Designs | Public feature columns | Response returned by an evaluation | Question |
|---|---:|---:|---|---|
| `screen` | 56 | 165 | Expansion, extinction speed | Which formulations perform well on the gasoline screen? |
| `recipe_control` | 22 | 63 | Expansion, extinction speed, cost | What happens when the buyer ignores cost on the smaller pool? |
| `discount_*` and `procurement_*` | Same 22 | Same 63 | Same three responses | How do rankings change when the buyer values affordability? |

**Use `recipe_control` as the baseline for the eight cost scenarios.** Comparing directly with `screen` also changes the candidates, feature vocabulary and response dimension. The complete catalog has 195 formulations, including entries without comparable gasoline measurements.

[Study report](../docs/human/NRL_FOAM.md) · [Aggregate audit](../results/nrl-foam/geometry.json) · [Preparation](foam/prepare.py) · [Evaluator](foam/task.py) · [Tests](../tests/test_foam.py)

## Build or inspect a local copy

Run commands from the repository root with Python 3.12 or newer. If `prepared/nrl-v1/manifest.json` already exists, skip to the audit command. For a fresh build, install the optional dependencies and download the original workbook once.

```powershell
python -m pip install -e ".[foam,test]"
New-Item -ItemType Directory -Force -Path data/nrl
if (!(Test-Path -LiteralPath data/nrl/ao5c01726_si_002.xlsx)) {
    Invoke-WebRequest -Uri https://ndownloader.figshare.com/files/57807692 -OutFile data/nrl/ao5c01726_si_002.xlsx
}
python -m bench.foam.prepare --source data/nrl/ao5c01726_si_002.xlsx --out prepared/nrl-v1
```

Preparation requires a new output directory. To compare a rebuild, choose a fresh path such as `prepared/nrl-v1-check` and use that path for the audit and loader.

```powershell
python -m bench.foam.audit --data-dir prepared/nrl-v1
```

The audit prints JSON. Add `--out prepared/nrl-v1/audit.json` to save it once. The audit refuses to overwrite an existing output file.

### Source and provenance

The source is [Hinnant et al. (2025), ACS Omega](https://pmc.ncbi.nlm.nih.gov/articles/PMC12461422/), [supporting workbook 2](https://doi.org/10.1021/acsomega.5c01726.s002). The [ACS Figshare record](https://api.figshare.com/v2/articles/30087254) identifies file 57807692 in version 1 and lists [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Keep the workbook and row-level derivatives in the ignored `data/` and `prepared/` directories. The project publishes code, documentation and aggregate diagnostics.

The expected workbook SHA-256 is `eba4968d97e54032fb0fd4ecf3348b6275b68db0802fd301c93959b2b0256a54`. Preparation checks the bytes before opening the workbook with cached cell values. Saving it again in Excel can change the digest. On a mismatch, check the original download and file version.

## From the workbook to one observation per design

[Preparation](foam/prepare.py) uses the worksheet positions in the pinned workbook. The indices below are zero-based Python indices. Source row and column coordinates in the output are one-based Excel coordinates.

| Worksheets | What is read | How it is used |
|---|---|---|
| 1 and 4 | Ingredient source key and formulation names | Establish material categories and all 195 stable catalog IDs |
| 9 and 10 | 161 surface tension and 89 interfacial tension profiles | Archive values in mN/m by medium |
| 18–21 | 332 heptane profiles at 60 °C and 108 gasoline profiles at 35 °C | Archive paired time in minutes and height in cm |
| 22–25 | Heptane flow, expansion, spread and extinction | Archive 917 rows, including partial observations |
| 26–29 | Gasoline flow, expansion, spread and extinction | Archive 595 rows and select the screening observations |

The other workbook sheets are outside v1. Auxiliary properties, heptane tests and spread times are available for analysis but do not enter the utility.

### Matching and missing values

1. Read the trimmed formulation names from row 4 onward. The catalog ID is the source row minus four. Preparation requires exactly 195 unique names.
2. Remove a trailing `_T<number>` for matching. Preserve the original profile label and mark `_AgedConc` separately before joining to the catalog. The 75 gasoline columns represent 67 distinct formulation and aging combinations.
3. Check that the four fire sheets for each fuel have matching headers in each column. Pair cells by **fuel, column and row**. A profile label alone can repeat. Skip a row only when all four source cells are empty.
4. Keep the distinction between a timed observation, a failed test and an unavailable measurement.

| Source value | Stored status and time | Effect on screening |
|---|---|---|
| Numeric extinction time | `observed`, seconds | Convert to speed in reciprocal minutes |
| `No Ext` or `no extinct at 4 min.` | `failed`, null seconds | Keep the test with speed and utility zero |
| Empty or `NaN` extinction time | `missing`, null seconds | Ineligible for scoring |
| `No Cov` | Coverage `failed`, null spread time | Coverage is optional |
| `#DIV/0!` in flow | Null flow and `invalid_flow=true` | Ineligible for flow matching |

The gasoline archive contains 554 observed extinction times and 41 failures. The heptane archive contains 733 observed times, 180 failures and four missing times. These counts refer to rows across flow rates and repeats.

### Eligibility and flow selection

The exclusion rules run in order. Each excluded formulation receives exactly one reason.

| Filter | Removed | Remaining |
|---|---:|---:|
| Start with the formulation key | — | 195 |
| Names starting with `Cap_` or `Buckeye ` treated as references | 14 | 181 |
| Explicit `-Saltwater` suffix | 2 | 179 |
| No unaged gasoline test | 118 | 61 |
| No eligible expansion and extinction pair within the flow window | 5 | 56 |
| Unknown dose for at least one material | 29 | 27 |
| Complete doses but an unresolved price tier | 5 | 22 |

The first four exclusions define the gasoline screen. The last two apply only to the recipe pool. Reference filtering does not verify the chemical composition of remaining products.

The selected test is on a 19 cm gasoline pan at **1,500 mL/min ±10%**, inclusive. This target maximized coverage among the eight rates checked.

| Nominal flow in mL/min | 500 | 600 | 900 | 1,000 | 1,200 | 1,500 | 1,800 | 2,000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eligible formulations | 29 | 34 | 39 | 25 | 49 | 56 | 43 | 50 |

For each eligible formulation, minimize the tuple `(abs(flow - 1500), column, row)`. This preserves the measured pair and gives the same selection regardless of input ordering. Fourteen screen formulations have multiple eligible trials, including six in the recipe pool. No interpolation or averaging across trials occurs. The selected flow still varies across designs, and the deterministic lookup omits repeat-to-repeat uncertainty.

## File and ID reference

All paths below are relative to `prepared/nrl-v1/`. JSON files use UTF-8. The CSV uses empty fields for unavailable values. A numeric zero is a valid score.

| File | Contents and join keys |
|---|---|
| `manifest.json` | Version, source identity, output hashes, coverage, exclusion counts, price tiers and scenario tuples `[pool, weight, gated]` |
| `catalog.json` | 195 objects in `catalog_id` order with `name` and `components`. Each component has `name`, `wt_pct` and `tier` |
| `private/fire.json` | 1,512 fire records with `catalog_id`, `profile`, `aged`, source coordinates, fuel, flow, expansion, coverage and extinction data |
| `private/auxiliary.json` | Profiles keyed by `catalog_id`, `sheet` and `column`, with `tension_mN_m` by medium or `time_min_height_cm` pairs |
| `private/exclusions.json` | 139 objects with `catalog_id` and the first applicable screen exclusion reason |
| `private/responses.json` | 56 selected fire records with `eligible_trials`, `speed` and nullable `cost` |
| `private/targets.csv` | One row per screen design, IDs, measurements, derived responses and ten precomputed utility columns |

**Join across pools by `catalog_id`.** The zero-based `screen_id` runs from 0 to 55. The zero-based `recipe_id` runs from 0 to 21 and is blank for 34 screen-only designs. The session uses the active pool's ID as `design`. Equal integers in different pools can identify different formulations.

The following check traces one recipe back to the source coordinates without revealing the record to a method.

```python
import csv
import json
from pathlib import Path

root = Path("prepared/nrl-v1")
with (root / "private/targets.csv").open(encoding="utf-8", newline="") as f:
    row = next(r for r in csv.DictReader(f) if r["recipe_id"] == "0")
responses = json.loads((root / "private/responses.json").read_text(encoding="utf-8"))
trial = responses[int(row["screen_id"])]
assert trial["catalog_id"] == int(row["catalog_id"])
print(trial["fuel"], trial["column"], trial["row"], trial["eligible_trials"])
```

## What the evaluator computes

### Design features

Trailing numeric tokens in a formulation name give nominal wt% in solution. The parser handles underscores inside the first material code and the embedded code `CL_C8G3`. A `#` dose stays unknown. Names without dose tokens remain whole product identifiers. This parsing convention is specific to this workbook.

For a sorted vocabulary of M materials or products in the active pool, `x` contains three consecutive blocks of M entries each.

| Block | Material absent | Known dose of 0.3 wt% | Present with unknown dose |
|---|---:|---:|---:|
| `present` | 0 | 1 | 1 |
| `wt_pct` | 0 | 0.3 | 0 |
| `unknown_dose` | 0 | 0 | 1 |

The screen has 55 vocabulary entries and the recipe pool has 21. Read column names from `public["representations"]["features"]`. A proprietary product identifier conveys little chemical similarity. The matrix contains no fire measurements or utility values.

### Responses and screening anchors

| Key | Definition | Preferred direction |
|---|---|---|
| `expansion` (E) | Reported mean expansion ratio before and after the test | Higher |
| `speed` (S) | 60 divided by extinction time in seconds, or 0 for a recorded failure | Higher |
| `cost` (C) | Synthetic ingredient cost per kg of solution, recipe pool only | Lower |

[MIL-PRF-32725 Amendment 2](https://quicksearch.dla.mil/qsDocDetails.aspx?ident_number=285047), Tables I and II, supplies the numerical anchors of 7 for expansion and 60 seconds for the full-strength, unaged 28 ft² gasoline test. The NRL test uses a different scale and procedure. Burnback, drainage and other requirements are outside the score. **These scores cannot establish qualification or suitability for firefighting.**

### Utility formulas

The performance score P is the geometric mean of two smooth factors. Each factor equals 0.5 at its anchor. H is a separate indicator that both targets were reached. Affordability A decreases with cost.

```text
P = sqrt((E² / (E² + 49)) × (S² / (S² + 1)))
H = 1 if E ≥ 7 and S ≥ 1, otherwise 0
C = sum over ingredients of (wt_pct / 100) × price
A = 1 / (1 + C / 0.02)
```

Prices are assumed relative units per kilogram of material. DGBE costs 1, commercial ingredients cost 2 and synthesized ingredients cost 8. A loading of 1 wt% at price 2 gives C = 0.02 and A = 0.5. Product concentrates, `ComSor` and `Collab_` codes and unresolved doses receive no estimated cost. The model omits water, manufacturing, packaging and procurement overhead. The workbook contains no buyer preferences or market prices.

| Scenario | Utility | Interpretation |
|---|---|---|
| `screen`, `recipe_control` | P | Only fire performance changes utility |
| `discount_*` | (1 − w)P + wPA | Cost discounts the value of performance |
| `procurement_*` | (1 − w)P + wHA | The buyer values savings only after both targets are met |

The suffix is the cost weight in percent. At `discount_100`, performance still multiplies affordability. At `procurement_100`, the cheapest recipe meeting both targets wins and all misses tie at zero. At lower procurement weights, misses retain the performance term. All recorded non-extinctions score zero.

**Worked example.** Consider a hypothetical recipe with E = 7, extinction in 60 seconds and C = 0.02. Then S = 1, P = 0.5, H = 1 and A = 0.5. At 50% cost weight the discount score is 0.375 and the procurement score is 0.5. Changing only expansion to 6.99 removes the procurement savings term while the discount score changes smoothly.

## Reading the Pareto audit

[The audit](foam/audit.py) enumerates the complete pools and uses [the shared geometry functions](landscapes.py). It converts expansion and speed to minimization coordinates by negating them. Cost already has the desired direction. The two performance coordinates define one front. Adding cost defines a second front for the recipe pool.

Layer 1 contains all nondominated designs. Remove that layer and repeat to obtain layer 2, then continue. The gap is the best utility anywhere in the pool minus the best utility on the indicated front. The top decile includes the highest `ceil(0.1 × N)` utilities and every tie at the cutoff. For example, six recipes enter the top group under `procurement_100` because of tied prices.

| Scenario | Maximum U | Winner layer on performance | Performance front gap | Top group on performance front | Top group on performance + cost front |
|---|---:|---:|---:|---:|---:|
| `screen` | 0.7265 | 1 | 0 | 5/6 | — |
| `recipe_control` | 0.7265 | 1 | 0 | 3/3 | 3/3 |
| `discount_25` | 0.6487 | 1 | 0 | 3/3 | 3/3 |
| `discount_50` | 0.5708 | 1 | 0 | 3/3 | 3/3 |
| `discount_75` | 0.4930 | 1 | 0 | 2/3 | 3/3 |
| `discount_100` | 0.4151 | 1 | 0 | 2/3 | 3/3 |
| `procurement_25` | 0.6877 | 1 | 0 | 3/3 | 3/3 |
| `procurement_50` | 0.6490 | 1 | 0 | 2/3 | 3/3 |
| `procurement_75` | 0.6255 | 3 | 0.0153 | 1/3 | 3/3 |
| `procurement_100` | 0.6452 | 4 | 0.0737 | 2/6 | 5/6 |

The performance front contains six of 56 screen designs and five of 22 recipes. Including cost expands the recipe front to 12. The discount family kept the control winner at every weight. The procurement family was added after observing that result, so treat this comparison as exploratory. The 100% procurement winner exceeds the expansion threshold by only about 0.033. A small measurement change could reverse that decision.

**Implication for a future EHVI study.** A search restricted to the two-dimensional performance front would miss the best recipe at 75% and 100% procurement weight. The actual recipe evaluator returns three responses. Every utility here is weakly monotone in those three favorable directions, so some full-front design must attain the maximum. All nine recipe scenarios have a unique winner and zero three-dimensional front gap. Moving the optimum off the performance front therefore demonstrates the effect of omitting cost. These diagnostics alone say nothing about how a finite-budget search will perform.

## Using the evaluator

The foam entry point is `bench.foam.load_task`. Its `start()` method creates a foam-specific public message and a fresh [protocol session](protocol.py). The shared property reply uses each task's property names, falling back to the original Redoxmers names. The existing Redoxmers runner and its public representation are separate from this interface.

The following fixed actions check the interface without running a search method.

```python
from bench.foam import load_task
from bench.instance import score_episode

task = load_task("prepared/nrl-v1", scenario="procurement_75")
public, session = task.start()
assert public["schema"] == "nrl-foam-v1-public/1"
assert public == load_task(scenario="recipe_control").start()[0]
assert len(public["representations"]["features"]) == 63

for i in (0, 1, 2):
    reply = session.step({"type": "evaluate", "design": i})
    assert reply["accepted"]
    assert set(reply["result"]["y"]) == {"expansion", "speed", "cost"}

feedback = session.step({"type": "utility", "design": 0})
assert feedback["accepted"]
terminal = session.step({"type": "recommend", "designs": [0, 1, 2]})
assert terminal["state"]["done"]
score = score_episode(task, session.evaluated, session.final_recommendation)
assert score["regret"] >= 0
```

### Information and budgets

- **Public** data include local design IDs, names, feature vectors, property definitions, optional context and rules. A method receives this message and replies to its actions. The scenario name and weight are absent from the message.
- **Evaluator-only** data include the task and session objects, raw files, catalog and manifest, unrequested responses, utility table, audit and final score. The session exposes its task to Python callers. Keep the object behind the evaluator boundary. Product names and published sources also make external lookup possible, so the interface alone cannot enforce isolation.
- **Alternating** defaults to at most 12 distinct evaluations, three utility queries on previously evaluated designs and a recommendation of three distinct evaluated IDs. Each utility can be requested once. Rejected actions return an error without consuming budget. A recommendation can finish early.
- **Multi-stage** requires an exact evaluation quota before each recommendation. The example below uses three stages of four evaluations each. With feedback enabled, each of the first two shortlists returns three utilities. Earlier designs can reappear. There is no separate utility action. The generic 60-evaluation staged configuration exceeds both foam pools.

```python
from bench.foam import load_task
from bench.protocol import MultiStageConfig, Switches

task = load_task(scenario="screen")
cfg = MultiStageConfig(evals_per_stage=4)
public, session = task.start(cfg, Switches(context=True, utility_feedback=False))
assert public["n_designs"] == 56
assert public["rules"]["feedback_stages"] == []
assert session.state()["stage_evaluations_remaining"] == 4
```

These budgets illustrate the API. They have different feedback allowances. No experimental budget or comparison between methods has been fixed.

### Scoring

[The shared scorer](instance.py) measures terminal simple regret using the highest utility in the final shortlist. For a completed episode, let U* be the pool maximum, B the highest utility among all evaluated designs and R the highest utility among recommended designs.

~~~text
regret      = U* − R
search_loss = U* − B
select_loss = B − R
~~~

An absent final recommendation receives the pool minimum. With no evaluations the entire regret is assigned to search. The evaluator can compute these scores even when utility feedback is disabled.

## Validation and maintenance

Run the focused checks from the repository root. The real-workbook test skips when the source file is absent.

```powershell
python -m pytest -q tests/test_foam.py tests/test_protocols.py tests/test_instance_scoring.py
python scripts/release_manifest.py --check
```

The foam tests cover recipe parsing, unknown prices, flow boundaries and tie-breaking, the utility formulas, public messages, scoring, input pinning and file tampering. The real-data test rebuilds in a temporary directory, checks the CSV against every scenario and compares the full audit to [the recorded JSON](../results/nrl-foam/geometry.json).

There are three different integrity checks.

1. `load_task()` checks the dataset version, source digest in the manifest and hashes of the catalog and selected responses. **It recomputes utility from [task.py](foam/task.py)**. Editing the exported CSV does not change the live evaluator.
2. `python -m bench.foam.audit` checks all listed output hashes and recomputes the aggregate diagnostics. The following snippet compares them with the recorded release.
3. [The release manifest script](../scripts/release_manifest.py) checks repository source and result files separately. It does not cover the ignored local dataset.

```python
import json
from pathlib import Path
from bench.foam.audit import audit

expected = json.loads(Path("results/nrl-foam/geometry.json").read_text(encoding="utf-8"))
assert audit(Path("prepared/nrl-v1")) == expected
```

For a new benchmark version, document changes to the source, eligibility, response definitions or preference assumptions. Update `VERSION`, rebuild into a fresh directory and regenerate the CSV and audit together. Keep the earlier audit available so a change in candidate coverage can be distinguished from a change in utility.

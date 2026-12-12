# Hidden-Utility Benchmarks

Research snapshot for collaborators: **optimize measurable attributes, learn decision preferences from limited feedback, and recommend a short list**. Two exploratory pilots are complete; this is not yet a general-purpose benchmark suite or a biological validation study.

## Problem, separated

- **Environment:** a finite design library exposes attributes only when evaluated.
- **Preference:** an evaluator-owned utility scores designs; algorithms receive only permitted feedback, not its formula or calibration.
- **Policy:** choose attribute evaluations, optional utility queries, and a final shortlist.
- **Evaluation:** terminal simple regret; search and shortlist-selection losses reported separately. A complete, correctly oriented Pareto front contains a monotone-utility optimum—finite search and shortlist compression can still miss it.

## Current progress

Both pilots use 20 paired seeds, 60 attribute evaluations and shortlist size 3. Alternating allows up to 6 utility queries; Multi-stage returns utility after the first two 20-evaluation stages. Intervals are exploratory, uncorrected 95% paired bootstrap intervals (10,000 resamples).

| Pilot | Completed experiments | Main finding |
|---|---|---|
| **Redoxmers**: 1,408 designs, 3 attributes; constructed battery-screening preference | 240 main episodes; 80 separate diagnostic-ablation episodes | Utility feedback worsens Alternating EI-UU: ON−OFF regret **+0.01352**, CI **[+0.00239, +0.02554]**. No detected Multi-stage difference. The ablation implicates misspecified posterior-based recommendation, not a proven direct search effect. |
| **DOCKSTRING probe9**: 260,146 eligible molecules, JAK2 plus 8 counter-screens | 160 episodes: 157 successful, 3 GP-fitting failures retained with the declared penalty | ON−OFF regret **−0.19165 / −0.18027** (Alternating / Multi-stage), both intervals below zero. EI-UU ON improves on ParEGO+HV in both protocols; versus Random, only Alternating has an interval wholly below zero. |

These contrasting results motivate a suite of independently justified tasks, **not selection of cases where one method wins**. Docking utility is a disclosed relative screening preference, not measured affinity, selectivity or clinical benefit. No LLM comparison is claimed here.

## Reading index

**For people:** [task definitions and protocols](docs/human/TASKS.md) · [experiments and conclusions](docs/human/RESULTS.md) · [code/data/setup](docs/human/USAGE.md) · [scaling proposal](docs/human/ROADMAP.md) · [release scope](docs/human/RELEASE.md).

**For AI coding agents:** [execution plan](docs/ai/EXECUTION_PLAN.md). This is implementation guidance, **not a scientific result or approved new experiment**. Human specifications take precedence.

**Code:** `bench/`, `verifier/` (Redoxmers evaluator); `methods/` (non-LLM references); `dockstring_pilot/` (nine-output extension); `landscape/` (known-attribute Pareto/HV diagnostics). **Evidence:** `results/` contains aggregate metrics and every reported repetition, including failures.

## Minimal use

Python 3.12; NumPy, SciPy, PyTorch, BoTorch, GPyTorch and pytest. RDKit is needed only for DOCKSTRING feature preparation; the exact-front diagnostic also needs a C++17 compiler.

```bash
python -m pip install -e '.[test]'
```

```bash
python -m pytest -q
```

Tests use synthetic data. Real-data reproduction requires separately obtained upstream datasets on approved storage; raw tables, molecular features, cloud transport and private operational files are intentionally absent. See [usage](docs/human/USAGE.md) for commands and limitations.

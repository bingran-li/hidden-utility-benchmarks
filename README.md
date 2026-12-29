# Hidden-Utility Benchmarks

**When does preference feedback help optimization?** Two completed research pilots for collaborators to inspect—not yet a general benchmark suite.

## Problem

Separate three parts: **measure attributes → learn preferences → recommend designs**. Algorithms see only requested observations; the evaluator keeps the true utility. We report terminal regret, split into search loss and shortlist-selection loss.

## Progress and findings

Both pilots use 20 paired seeds, 60 attribute evaluations and a final shortlist of 3. Utility feedback is limited to 6 observations, either interleaved (**Alternating**) or returned between stages (**Multi-stage**).

| Case | Experiments | Finding |
|---|---|---|
| **Redoxmers** — 1,408 designs, 3 attributes | 240 main + 80 diagnostic episodes | Feedback **hurts Alternating EI-UU**; no detected Multi-stage difference. Diagnostics point to misspecified preference-based recommendation. |
| **DOCKSTRING probe9** — 260,146 molecules, 9 attributes | 160 episodes; 3 fitting failures retained | Feedback **helps EI-UU in both protocols**, outperforming ParEGO+HV. Against Random, only Alternating shows a detected improvement. |

[Results and confidence intervals](docs/human/RESULTS.md) · [All repetitions](results/)

These are exploratory results under constructed screening utilities—not biological validation or a claim that one method always wins. No LLM experiment is included.

## NRL firefighting foams

The [NRL foam study report](docs/human/NRL_FOAM.md) covers 195 catalog entries, a 56-design gasoline screen and a matched 22-recipe cost study. See the [implementation guide](bench/README.md) for setup, data fields, utility formulas and evaluator examples. The [aggregate audit](results/nrl-foam/geometry.json) describes the utility landscapes. No optimization methods have been run on this benchmark.

## Redoxmers utility landscapes

The [landscape report and run instructions](docs/human/REDOXMERS_LANDSCAPES.md) compare the original utility with 11 synthetic scenarios on the same 1,408 designs. The top designs range from the Pareto front to layers 19–23. The pilot results above use the original utility.

## Read or run

- **For people:** [Tasks](docs/human/TASKS.md) · [Setup and code map](docs/human/USAGE.md) · [Scaling proposal](docs/human/ROADMAP.md)
- **For AI agents:** [Execution plan](docs/ai/EXECUTION_PLAN.md), separate from scientific specifications.

Python 3.12; NumPy/SciPy, PyTorch, BoTorch and GPyTorch. Synthetic tests:

```bash
python -m pip install -e '.[test]'
```

```bash
python -m pytest -q
```

Raw data and private infrastructure are excluded. See [release scope](docs/human/RELEASE.md), [validation](docs/human/VALIDATION.md) and [licensing notes](NOTICE.md).

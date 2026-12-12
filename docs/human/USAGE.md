# Setup and limited usage

**Audience: human collaborators.** The main use today is to inspect task definitions, code and completed pilot evidence. This is a research reference snapshot, not a hosted leaderboard, turnkey data distribution or production optimization service. See [release scope](RELEASE.md) and [public validation](VALIDATION.md).

## Dependencies and tests

Use **Python 3.12** for the tested environment. `pyproject.toml` lists compatible ranges; `requirements-reproduction.txt` records the original CPU package versions. The exact versions may not have wheels for every platform. BoTorch's private log-EI helper makes version compatibility particularly important.

```bash
python -m pip install -e '.[test]'
```

```bash
python -m pytest -q
```

Tests use synthetic inputs only. A C++17 compiler (`g++`) is required by the exact-skyline tests. RDKit is optional unless preparing real molecular fingerprints:

```bash
python -m pip install -e '.[chem]'
```

Check published probe9 statistics without raw data:

```bash
python scripts/check_published_results.py
```

Check the public release's source and result hashes:

```bash
python scripts/release_manifest.py --check
```

This is separate from the original private-run hashes preserved in result JSON. After intentional source changes, generate a new manifest with `python scripts/release_manifest.py` and use a new experiment output directory. Never update a manifest merely to bypass a provenance mismatch in an old run.

## Code index

For method actions, feedback and information boundaries, read the [interface overview](INTERFACE.md).

| Area | Role |
|---|---|
| `bench/` | Redoxmers data validation, utility, protocol sessions and episode driver |
| `verifier/` | Independent Redoxmers log replay and score verification |
| `methods/` | Random, EHVI, ParEGO, EI-UU and privileged Oracle; no LLM deployment |
| `pilot/` | Synthetic task generation and evaluator-side method driver |
| `dockstring_pilot/` | Nine-output methods, private/public data separation, preparation, atomic checkpoints, strict replay and summary |
| `d_cpu/` | Separate Redoxmers diagnostic-ablation helpers, where provided; not original policy ranking |
| `landscape/` | Known-f Pareto/HV diagnostic, not an optimizer benchmark |
| `results/` | Derived aggregate and per-repetition metrics, including failures |

## Synthetic smoke and real-data command examples

Generate a synthetic Redoxmers-shaped table outside the repository:

```bash
python -m pilot.synth_task --out /tmp/hidden-utility-synthetic --seed 0
```

```bash
python -m pilot.run_methods --data-dir /tmp/hidden-utility-synthetic --methods random,ehvi,parego,eiuu,oracle --protocols alternating,multistage --seeds 0 --out /tmp/hidden-utility-smoke
```

```bash
python -m verifier.verify --data-dir /tmp/hidden-utility-synthetic --log /tmp/hidden-utility-smoke/*.jsonl --require-standard
```

This checks interfaces on synthetic data, not the scientific Redoxmers claim. Use a fresh output folder if rerunning. Oracle is a privileged diagnostic, not an ordinary ranked method.

Prepare separately obtained DOCKSTRING data **on approved storage**:

```bash
python -m dockstring_pilot.prepare --data /approved-storage/dockstring-dataset.tsv --out /approved-storage/prepared/probe9
```

```bash
python -m dockstring_pilot.run --prepared /approved-storage/prepared/probe9 --out /approved-storage/runs/probe9-new --method eiuu-on --protocol alternating --seed 0
```

The runner validates the public source manifest and input provenance; changed source requires a new output folder. To summarize a completed full matrix (all four methods, both protocols, seeds 0–19):

```bash
python -m dockstring_pilot.summarize --prepared /approved-storage/prepared/probe9 --out /approved-storage/runs/probe9-new --seeds 0-19
```

Do not run that summary on one smoke episode and interpret missing combinations as completed. No original cloud orchestration or automatic resource creation is shipped. The optional `d_cpu.run_ablation` is a diagnostic reference, not turnkey reproduction: it requires externally supplied original ON action logs for query schedules, and its CLI retains required `--context` and `--original-root` arguments even in synthetic/summary modes. The published 80-row diagnostic table can be inspected without those private logs. For known-f plots, see [landscape instructions](../../landscape/README.md).

## Data access and privacy

No raw table, molecular feature matrix or original full episode log is included. Obtain upstream data separately under its terms and use only explicitly approved storage. Do not download data to a personal machine if its access rules forbid that. Put data, generated representations and run logs outside this checkout; neither tests nor a collaborator code review needs them.

- **Redoxmers:** obtain Olympus revision `440b6b58` and the corresponding dataset metadata/data files. Canonical data.csv SHA256 is in [TASKS.md](TASKS.md). Real runs also require a human-reviewed context supplied explicitly; synthetic fixtures are deliberately not accepted as canonical context.
- **DOCKSTRING:** obtain the official Figshare TSV (file `35948138`) on approved storage. Preparation validates the expected raw hash, selects finite rows for the declared panel, writes structural `features.npy` separately from evaluator-only `private.npz`, and records hashes. Neither file belongs in Git. Algorithms receive structural features and requested observations only, not utility calibration.
- Never import an evaluator/utility module from an algorithm to improve results. Public formulas support audit, not permission to use privileged information during evaluation.

Real-data commands are examples, not authorization to run paid infrastructure. Use fresh output directories and start with smoke seeds. The published 20-seed experiments were executed separately; running tests does not reproduce those real-data trajectories. Original action logs are private, so public readers can audit the metrics/statistics but cannot independently replay the original logs without additional authorized inputs.

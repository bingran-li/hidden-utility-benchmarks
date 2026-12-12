# Setup and code map

**For human collaborators.** Start by reading [tasks](TASKS.md) and [results](RESULTS.md). This is a reference snapshot, not a hosted service. Real data and original action logs are not included.

## Install and check

Use Python 3.12 and a C++17 compiler (`g++`) for skyline tests. Dependencies are in `pyproject.toml`; original versions are in `requirements-reproduction.txt`.

```bash
python -m pip install -e '.[test]'
```

```bash
python -m pytest -q
```

Recompute published probe9 comparisons without raw data:

```bash
python scripts/check_published_results.py
```

Check source and result hashes:

```bash
python scripts/release_manifest.py --check
```

## Code map

| Directory | Purpose |
|---|---|
| `bench/`, `verifier/` | Redoxmers evaluator, protocols and independent log replay |
| `methods/`, `pilot/` | Non-LLM reference policies and synthetic runner |
| `dockstring_pilot/` | Nine-output extension, preparation, checkpoints and verification |
| `d_cpu/` | Separate Redoxmers diagnostic ablation |
| `landscape/` | Known-attribute Pareto/HV analysis—not finite-budget optimization |
| `results/` | Aggregate results and all reported repetitions, including failures |

[Method interface](INTERFACE.md) · [Release validation](VALIDATION.md)

## Synthetic example

Use fresh output directories outside the checkout:

```bash
python -m pilot.synth_task --out /tmp/hidden-utility-synthetic --seed 0
```

```bash
python -m pilot.run_methods --data-dir /tmp/hidden-utility-synthetic --methods random,ehvi,parego,eiuu,oracle --protocols alternating,multistage --seeds 0 --out /tmp/hidden-utility-smoke
```

```bash
python -m verifier.verify --data-dir /tmp/hidden-utility-synthetic --log /tmp/hidden-utility-smoke/*.jsonl --require-standard
```

This tests the interface, not the scientific results. Oracle is a privileged diagnostic.

## Real-data reproduction

Obtain upstream data under its terms and keep it on approved storage outside Git. Dataset sources, hashes and utility assumptions are in [TASKS.md](TASKS.md).

- **Redoxmers:** supply Olympus revision `440b6b58` data/metadata and an explicitly reviewed context. Synthetic context is not canonical.
- **DOCKSTRING:** supply official Figshare TSV file `35948138`; install RDKit:

```bash
python -m pip install -e '.[chem]'
```

```bash
python -m dockstring_pilot.prepare --data /approved-storage/dockstring-dataset.tsv --out /approved-storage/prepared/probe9
```

```bash
python -m dockstring_pilot.run --prepared /approved-storage/prepared/probe9 --out /approved-storage/runs/probe9-new --method eiuu-on --protocol alternating --seed 0
```

Only after all four methods, both protocols and seeds 0–19 finish:

```bash
python -m dockstring_pilot.summarize --prepared /approved-storage/prepared/probe9 --out /approved-storage/runs/probe9-new --seeds 0-19
```

**Constraints:** algorithms must not access evaluator utility/calibration or unrequested scores. Keep tables, features, logs and checkpoints out of Git. Source changes require a new manifest and new output directory; never update a manifest to bypass an old run's provenance check.

The optional ablation needs original ON logs to reconstruct query schedules; it is not turnkey reproduction. Original real-data logs and cloud orchestration are private. For known-f plots, see [landscape instructions](../../landscape/README.md).

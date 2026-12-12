# Landscape diagnostics

**Audience: human collaborators inspecting known-attribute selection.** This is separate from a finite-budget optimizer. A complete table is evaluator-side diagnostic input, never an algorithm feature matrix.

- `u_landscape.py`: small-table exact Pareto mask and two-panel SVG/JSON renderer (quadratic mask; use only small libraries).
- `specs/redoxmers.py`: evaluated three-output utility.
- `specs/dockstring_probe9.py`: nine-output eligibility, relative calibration and utility family.
- `pareto_exact.cpp`: exact large-table skyline with dominance witnesses.
- `analyze_large.py`: independent witness/front audits, full-known-f greedy HV subset of size1..3 by exact box inclusion–exclusion, utility-family summaries, and figure with HV1–HV3 markers.

Run where the approved raw data lives. Use a fresh output directory; generated oriented arrays/witnesses are private raw-data derivatives and must not be committed. Cache input is hash-bound in this public version. Only rendered figures and aggregate metrics are intended for sharing.

```bash
g++ -O3 -std=c++17 landscape/pareto_exact.cpp -o /tmp/pareto-exact
```

```bash
python landscape/analyze_large.py --spec landscape/specs/dockstring_probe9.py --data /approved-storage/dockstring-dataset.tsv --out /approved-storage/runs/landscape-new --exe /tmp/pareto-exact
```

A full-known-f greedy HV triple is **not** actual ParEGO, a globally optimal HV triple, or a bound on limited-budget performance. All nine directions are used to compute membership; the JAK2/LCK panel is only a projection. Its contours hold seven other scores at medians and are not actual projected-point utility levels.

# Task definitions and experimental contract

**Audience: human collaborators.** These are the evaluated pilot specifications, not an AI execution plan. Utility functions are simulated evaluator-owned preferences, not experimentally measured downstream performance.

## 1. Common decision problem

A finite library has an attribute vector f(x). An algorithm sees public structural/design representations, property definitions and directions, budgets and its observation history. It can evaluate an unseen design, request permitted utility feedback, and recommend a set S of three evaluated designs. The evaluator computes u(S)=max(x in S) U*(x) and terminal simple regret max(x in library) U*(x)−u(S).

Report search loss (global optimum minus best evaluated utility) and selection loss (best evaluated minus best recommended utility). This decomposition is descriptive, not a causal ablation. A complete Pareto front contains a monotone-utility optimum; a projection or finite HV shortlist need not.

- **Alternating:** 60 attribute evaluations; up to 6 noiseless scalar-utility queries on evaluated, not previously queried designs; final recommendation of 3.
- **Multi-stage:** 3 stages of exactly 20 new evaluations; recommend 3 at each stage; return utility for stage 1 and stage 2 recommendations only. Repeated stage recommendations still consume returned observation slots. Final recommendation may reuse earlier designs.
- **Feedback OFF:** no scalar utilities returned; no transfer of utility budget to extra property evaluations.
- Initial 8 evaluations are seeded uniform without replacement, common across methods. Seeds 0–19 paired; seeds 0–2 first checked as smoke.
- Main metric: M3 terminal regret, not first-ranked recommendation. M1 is secondary. Failed episodes stay in the primary analysis at the declared worst-utility penalty. No seed replacement.
- Algorithms do not import the evaluator/utility implementation. Publication of U* enables audit; experiments must still enforce the method's runtime information boundary. This public snapshot is not a secret held-out leaderboard.

## 2. Redoxmers

**Environment:** Olympus Redoxmers finite library, 1,408 designs. Attributes are absorption-peak deviation d from 375 nm, reduction potential E, and solvation free-energy proxy G; all minimized. The reference methods use categorical one-hot inputs.

**Context:** prioritize candidate organic negative-electrode molecules while considering an optical screening/monitoring preference and solvation proxy. These quantities do not establish battery lifetime, fluorescence detectability, solubility or practical viability. The optical 350–400 nm window and application directions have literature motivation; numeric utility calibration and aggregation remain modeling assumptions.

```
D_d = exp(-0.5 * (max(d - 25, 0) / 25)**2)
D_E = 1 / (1 + exp((E - 2.04) / 0.10))
D_G = (G_max - G) / (G_max - G_min)
U*  = (D_d * D_E * D_G)**(1/3)
G_min = -1.18847838; G_max = -0.29354148
```

The 2.04 V midpoint is not an experimentally validated acceptance threshold. G is a proxy, not calibrated aqueous solubility. Specification lineage: Olympus [paper](https://doi.org/10.1039/D3DD00188G) and [repository](https://github.com/the-matter-lab/olympus), dataset revision `440b6b58`; canonical data.csv SHA256 `89465c7710966da17296026575fd907b98cf93cfb81d3351efbf642b811abbb5`.

**Compared:** Random, EHVI+greedy-HV shortlist, ParEGO+greedy-HV shortlist, EI-UU ON/OFF, and a privileged Oracle diagnostic (not a performance bound). Both protocols; 240 main episodes. Separate 2×2 Alternating diagnostic: posterior in search yes/no × posterior in recommendation yes/no; 80 verified episodes with query times fixed to the original ON schedule. Query objects remain adaptive, so the search factor includes effects on subsequent preference data. Not part of the original policy ranking.

## 3. DOCKSTRING probe9

**Environment:** official DOCKSTRING table, 260,155 molecules; 260,146 have finite values in all nine required columns. No utility-dependent eligibility filtering. JAK2 minimized; IGF1R, KIT, LCK, MAPK14, MAPKAPK2, MET, PTK2 and SRC maximized.

**Context:** computational prescreen for putative selective JAK2 research ligands. Panel rule: all protein kinases in DOCKSTRING's highest enrichment-quality tier, JAK2 as target and the others as counter-screens. PTPN1 is excluded because it is a phosphatase. This is not a complete kinome/JAK-family panel: JAK1, JAK3 and TYK2 are absent. Chemical-probe selectivity motivation: [Arrowsmith et al.](https://doi.org/10.1038/nchembio.1867). Dataset: [DOCKSTRING paper](https://doi.org/10.1021/acs.jcim.1c01334), [official Figshare](https://doi.org/10.6084/m9.figshare.16511577.v1).

For each attribute j, set a_j to its eligible-library median and b_j=IQR_j/2. Define D_target=sigmoid((a_target−score)/b_target) and D_counter=sigmoid((score−a_counter)/b_counter). Then:

```
U_alpha = D_target**alpha * product(D_counter**((1-alpha)/8))
```

Primary alpha=0.5; landscape-only predeclared sensitivities 1/3 and 2/3. Median/IQR scaling, sigmoid shape, weights and geometric aggregation are explicit modeling assumptions; weak docking is not demonstrated inactivity and the score is not a probability. Calibration and U* stay evaluator-only during method execution.

Input: public RDKit Morgan radius 2/256-bit fingerprints, L2 normalized. Algorithms receive JAK2 raw cost and negated counter-screen costs, consistently all-minimize internally. The nine-dimensional linear utility prior is not the true nonlinear U*.

**Compared:** EI-UU ON/OFF, ParEGO + observed-HV shortlist, Random + random shortlist, both protocols: 160 episodes. No nine-dimensional EHVI or LLM experiment. Raw TSV SHA256 `470da2f341a8be3ef384612a3aa8f993447a8b39d75918fb09d2189e46fa6843`.

## 4. Reference policies

Independent Matérn 5/2 GPs, isotropic lengthscale[0.1,10], fixed standardized noise 1e-6, observed-output standardization at each fit. EI-UU uses a negative weighted linear sum of oriented properties standardized by the initial 8 sample mean/SD, held fixed. Uniform Dirichlet prior in the task's output dimension; pairwise probit preferences inferred from observed scalar utility order; lambda grid 0.01,0.03,0.1,0.3,1. Importance pool 4096, enlarged to 65536 if ESS<100; acquisition 8 weight draws ×32 Sobol property draws. Recommendation greedily maximizes posterior expected maximum proxy utility. Alternating compares property EI with utility KG; first preference query is an atomic pair, with budget-exhaustion safeguards. Multi-stage EI-UU avoids previously utility-observed designs at intermediate recommendations.

ParEGO uses random Dirichlet augmented Chebyshev scalarization (rho 0.05), observed-range normalization and scalar GP EI. Its recommendation is greedy HV over observed Pareto layers, after observed sample-SD standardization, reference=coordinatewise worst+0.1. The known-f landscape uses full-library scaling and a different candidate pool: do not conflate the two experiments.

DOCKSTRING evaluates acquisition over all remaining 260 k candidates in chunks. Exact diagonal GP predictions share structural distances and reproduce reference posterior moments/acquisition to 1e-7 on synthetic tests; initial 8 real-data checks agreed to near machine precision. No candidate subsampling or score-based feature construction.

"""Layer 1: benchmark instance (design set, f, C, U*, scoring).

Pure standard library; deterministic; no randomness anywhere.
Task specification: docs/human/TASKS.md.

Input table format:
  config.json : {"parameters": [ {name, type: categorical, options: [...]}, ... ]}
                (a name -> spec mapping is also accepted, in file order)
  data.csv    : one row per design, the categorical columns in config order,
                followed by d, E, G (in that order); optional header row.
Design id = zero-based data-row index of data.csv (never sorted by outcome).
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Sequence

from .scenarios import ORIGINAL, ScenarioUtility

# ---- frozen constants (§7.3, docs/human/TASKS.md §1.1) -------------------------------
CANONICAL_DATA_SHA256 = "89465c7710966da17296026575fd907b98cf93cfb81d3351efbf642b811abbb5"
CANONICAL_CONTEXT_SHA256 = "e81060e131ff0d3c253720d9af841197dde6a0d02e309425501696ce038ea904"
CANONICAL_CARDINALITIES = (2, 8, 8, 11)
CANONICAL_G_MIN = -1.18847838
CANONICAL_G_MAX = -0.29354148

D_WINDOW = 25.0      # nm; D_lambda = 1 for d <= 25
D_SIGMA = 25.0       # nm; half-Gaussian scale outside the window
E_MID = 2.04         # V; D_E = 0.5
E_SLOPE = 0.10       # V

# docs/human/TASKS.md §1.2(3) names, units, directions + one neutral definition each
# (decision 2026-12-06, item 4; provided with C on and C off).
PROPERTIES = (
    {"name": "d", "definition": "Absolute deviation of the absorption peak wavelength from 375 nm", "unit": "nm", "direction": "minimize"},
    {"name": "E", "definition": "Reduction potential relative to Li/Li+", "unit": "V", "direction": "minimize"},
    {"name": "G", "definition": "Solvation free energy of the neutral molecule in acetonitrile", "unit": "eV", "direction": "minimize"},
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path) -> str:
    return sha256_bytes(Path(path).read_bytes())


# ---- U* (§7.3) ------------------------------------------------------------------
def _logistic_decreasing(z: float) -> float:
    """1/(1+exp(z)) without overflow."""
    if z >= 0:
        ez = math.exp(-z)
        return ez / (1.0 + ez)
    return 1.0 / (1.0 + math.exp(z))


@dataclass(frozen=True)
class HiddenUtility:
    """U*(d,E,G) = [D_lambda(d) D_E(E) D_G(G)]^(1/3) in [0,1].  Evaluator-side only."""
    g_min: float
    g_max: float

    def __post_init__(self):
        if not (math.isfinite(self.g_min) and math.isfinite(self.g_max) and self.g_max > self.g_min):
            raise ValueError("G range must be finite with g_max > g_min")

    def components(self, d: float, e: float, g: float):
        excess = max(d - D_WINDOW, 0.0)
        d_lambda = math.exp(-0.5 * (excess / D_SIGMA) ** 2)
        d_e = _logistic_decreasing((e - E_MID) / E_SLOPE)
        d_g = (self.g_max - g) / (self.g_max - self.g_min)
        return d_lambda, d_e, d_g

    def __call__(self, y: Sequence[float]) -> float:
        d, e, g = y
        if not (self.g_min <= g <= self.g_max):
            raise ValueError(f"G={g} outside the library range used by U*")
        a, b, c = self.components(d, e, g)
        product = a * b * c
        return product ** (1.0 / 3.0) if product > 0.0 else 0.0

    def spec(self) -> dict:
        return {"section": "docs/human/TASKS.md: Redoxmers hidden utility", "form": "geometric mean of D_lambda, D_E, D_G",
                "d_window": D_WINDOW, "d_sigma": D_SIGMA, "e_mid": E_MID, "e_slope": E_SLOPE,
                "g_min": self.g_min, "g_max": self.g_max}


# ---- instance -------------------------------------------------------------------
@dataclass
class Instance:
    parameter_names: list
    options: list                    # options[j] = list of option labels at position j
    categories: list                 # categories[i] = tuple of option indices of design i
    outcomes: list                   # outcomes[i] = (d, E, G)   -- hidden
    context: str | None
    utility: HiddenUtility | ScenarioUtility
    manifest: dict
    descriptors: dict | None = None  # raw, from optional file
    smiles: dict | None = None       # raw, from optional file
    _utilities: list = field(default_factory=list, repr=False)

    def __post_init__(self):
        self._utilities = [self.utility(y) for y in self.outcomes]

    def with_scenario(self, name: str) -> Instance:
        """Reuse the exact same table and public inputs, recomputing only U*."""
        if name == ORIGINAL:
            if isinstance(self.utility, HiddenUtility):
                return self
            gs = [row[2] for row in self.outcomes]
            utility = HiddenUtility(min(gs), max(gs))
        else:
            utility = ScenarioUtility.calibrate(name, self.outcomes)
        return replace(self, utility=utility, manifest={**self.manifest, "utility": utility.spec()})

    @property
    def n_designs(self) -> int:
        return len(self.categories)

    # evaluator-side accessors -------------------------------------------------
    def f(self, i: int) -> tuple:
        return self.outcomes[i]

    def u(self, i: int) -> float:
        return self._utilities[i]

    def u_star(self) -> float:
        return max(self._utilities)

    def u_min(self) -> float:
        return min(self._utilities)

    def argmax_ids(self) -> list:
        best = self.u_star()
        return [i for i, v in enumerate(self._utilities) if v == best]

    # public representations ---------------------------------------------------
    def labels(self, i: int) -> list:
        return [self.options[j][k] for j, k in enumerate(self.categories[i])]

    def onehot(self, i: int) -> list:
        vec = []
        for j, k in enumerate(self.categories[i]):
            block = [0] * len(self.options[j])
            block[k] = 1
            vec.extend(block)
        return vec


def _read_parameters(config: dict):
    params = config.get("parameters")
    if isinstance(params, dict):
        params = [dict(spec, name=name) for name, spec in params.items()]
    if not isinstance(params, list) or not params:
        raise ValueError("config.parameters must be a non-empty list or mapping")
    names, options = [], []
    for j, spec in enumerate(params):
        if spec.get("type", "categorical") != "categorical":
            raise ValueError("all parameters must be categorical")
        opts = [str(v) for v in spec.get("options", [])]
        if not opts or len(set(opts)) != len(opts):
            raise ValueError(f"parameter {j}: options must be non-empty and distinct")
        names.append(str(spec.get("name", f"x{j}")))
        options.append(opts)
    declared = [spec.get("descriptors") for spec in params]
    return names, options, (declared if all(isinstance(d, list) for d in declared) else None)


def _read_table(data_path: Path, options):
    k = len(options)
    with data_path.open(newline="", encoding="utf-8-sig") as handle:
        rows = [r for r in csv.reader(handle)]
    if not rows or any(len(r) != k + 3 for r in rows):
        raise ValueError(f"every CSV row must have {k} categorical + 3 outcome columns")
    header = None
    try:
        [float(v) for v in rows[0][-3:]]
    except ValueError:
        header, rows = rows[0], rows[1:]
    expected = math.prod(len(o) for o in options)
    if len(rows) != expected:
        raise ValueError(f"expected a complete factorial table of {expected} rows, got {len(rows)}")
    categories, outcomes = [], []
    for n, row in enumerate(rows):
        try:
            cat = tuple(options[j].index(row[j].strip()) for j in range(k))
        except ValueError as exc:
            raise ValueError(f"row {n}: category not in config") from exc
        try:
            y = tuple(float(v) for v in row[k:])
        except ValueError as exc:
            raise ValueError(f"row {n}: non-numeric outcome") from exc
        if not all(math.isfinite(v) for v in y):
            raise ValueError(f"row {n}: non-finite outcome")
        if y[0] < 0:
            raise ValueError(f"row {n}: d is an absolute deviation and must be >= 0")
        categories.append(cat)
        outcomes.append(y)
    if len(set(categories)) != len(categories):
        raise ValueError("duplicate design; complete factorial required")
    return header, categories, outcomes


def _read_descriptors(path: Path, names, options, declared=None):
    """Olympus native format (fixed commit): headerless CSV, one row per value,
    `parameter,option,descriptor_name,value`.  Values are passed through raw.
    If config.json declares a descriptor list per parameter, every option must have exactly it."""
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = [r for r in csv.reader(handle) if r]
    table = {n: {o: {} for o in opts} for n, opts in zip(names, options)}
    for k, row in enumerate(rows):
        if len(row) != 4:
            raise ValueError(f"descriptor row {k}: expected parameter,option,name,value")
        p, o, name, v = (c.strip() for c in row)
        if p not in table or o not in table[p]:
            raise ValueError(f"descriptor row {k}: unknown parameter/option {p}/{o}")
        if name in table[p][o]:
            raise ValueError(f"descriptor row {k}: duplicate {p}/{o}/{name}")
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"descriptor row {k}: non-finite value")
        table[p][o][name] = fv
    for j, (n, opts) in enumerate(zip(names, options)):
        want = declared[j] if declared else list(table[n][opts[0]])
        for o in opts:
            got = list(table[n][o])
            if not got:
                raise ValueError(f"descriptors missing for {n}/{o}")
            if sorted(got) != sorted(want):
                src = "config" if declared else f"option {opts[0]}"
                raise ValueError(f"descriptors for {n}/{o} {got} != {src} {want}")
    return table


_BRACKET = re.compile(r"\[[^\]]*\]")


def _fragment_ok(frag: str) -> bool:
    """Acyclic fragment written from its attachment atom: '[*]' prefix, no other '*',
    no ring-closure digits/'%' outside bracket atoms (so plain substitution is safe)."""
    if not frag.startswith("[*]") or len(frag) <= 3 or "*" in frag[3:]:
        return False
    bare = _BRACKET.sub("", frag[3:])
    return not any(c.isdigit() or c == "%" for c in bare)


def _read_smiles(path: Path, names, options, categories):
    """Read the B-smiles window's substituents.json as is (schema: scaffold.core_smiles_with_attachment_maps,
    positions.<Rk>.{olympus_param, options[{label, fragment_smiles}]}).  Whole molecules are assembled
    here by replacing each [*:k] of the core with the fragment minus its '[*]' (no file is written).
    Only SMILES strings become public; provenance, caveats and checks stay evaluator-side."""
    data = json.loads(path.read_text(encoding="utf-8"))
    try:
        core = data["scaffold"]["core_smiles_with_attachment_maps"]
        positions = data["positions"]
    except (KeyError, TypeError) as exc:
        raise ValueError("SMILES file lacks scaffold/positions") from exc
    by_param, maps = {}, {}
    for pos, spec in positions.items():
        param = spec.get("olympus_param")
        if param not in names or param in by_param:
            raise ValueError(f"SMILES position {pos}: unknown or repeated parameter {param}")
        k = int(pos.lstrip("Rr"))
        if core.count(f"[*:{k}]") != 1:
            raise ValueError(f"SMILES core must contain [*:{k}] exactly once")
        frags = {o.get("label"): o.get("fragment_smiles") for o in spec.get("options", [])}
        if set(frags) != set(options[names.index(param)]) or len(frags) != len(spec.get("options", [])):
            raise ValueError(f"SMILES for {param} must cover exactly its options")
        bad = [lab for lab, f in frags.items() if not isinstance(f, str) or not _fragment_ok(f)]
        if bad:
            raise ValueError(f"SMILES fragments not safely assemblable for {param}: {bad}")
        by_param[param], maps[param] = frags, k
    if set(by_param) != set(names):
        raise ValueError("SMILES file must cover every parameter")
    if _BRACKET.sub("", core).count("*") or core.count("*") != len(names):
        raise ValueError("SMILES core has attachment points other than the design positions")
    molecules = []
    for cat in categories:
        mol = core
        for j, k in enumerate(cat):
            frag = by_param[names[j]][options[j][k]]
            mol = mol.replace(f"[*:{maps[names[j]]}]", frag[3:])
        molecules.append(mol)
    public = {
        "scaffold": core,
        "attachment_maps": {n: maps[n] for n in names},
        "substituents": {n: {o: by_param[n][o] for o in opts} for n, opts in zip(names, options)},
        "assembly": "each [*:k] in the scaffold replaced by the substituent written from its attachment atom",
        "molecules": molecules,
    }
    private = {"source_status": data.get("status"), "source_window": data.get("window"),
               "source_unresolved": [u.get("id") for u in data.get("unresolved", []) if isinstance(u, dict)]}
    return public, private


def load_instance(data_dir, context_path=None, descriptors_path=None, smiles_path=None,
                  require_canonical: bool = False, *, scenario: str = ORIGINAL) -> Instance:
    """Validate the full table. Original U* uses its G range (frozen for Olympus).
    Opt-in synthetic preferences use the ranges of all three properties."""
    data_dir = Path(data_dir)
    config_path, data_path = data_dir / "config.json", data_dir / "data.csv"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    names, options, declared = _read_parameters(config)
    header, categories, outcomes = _read_table(data_path, options)
    data_sha = sha256_file(data_path)
    canonical = data_sha == CANONICAL_DATA_SHA256
    g_values = [y[2] for y in outcomes]
    table_range = (min(g_values), max(g_values))
    if canonical:
        if tuple(len(o) for o in options) != CANONICAL_CARDINALITIES:
            raise ValueError("canonical table must have cardinalities 2x8x8x11")
        if table_range != (CANONICAL_G_MIN, CANONICAL_G_MAX):
            raise ValueError(f"canonical G range {table_range} != §7.3 constants")
        utility = HiddenUtility(CANONICAL_G_MIN, CANONICAL_G_MAX)
    else:
        if require_canonical:
            raise ValueError("data.csv SHA256 does not match the canonical Olympus table")
        utility = HiddenUtility(*table_range)

    context, context_sha = None, None
    if context_path is not None:
        raw = Path(context_path).read_bytes()
        context_sha = sha256_bytes(raw)
        if require_canonical and context_sha != CANONICAL_CONTEXT_SHA256:
            raise ValueError("context file SHA256 does not match context-v3.txt")
        context = raw.decode("utf-8")
    elif require_canonical:
        raise ValueError("canonical instance requires the context file")

    descriptors = (_read_descriptors(Path(descriptors_path), names, options, declared)
                   if descriptors_path else None)
    smiles, smiles_meta = (_read_smiles(Path(smiles_path), names, options, categories)
                           if smiles_path else (None, None))

    manifest = {
        "canonical": canonical,
        "data_sha256": data_sha,
        "config_sha256": sha256_file(config_path),
        "context_sha256": context_sha,
        "context_canonical": context_sha == CANONICAL_CONTEXT_SHA256 if context_sha else False,
        "descriptors_sha256": sha256_file(descriptors_path) if descriptors_path else None,
        "smiles_sha256": sha256_file(smiles_path) if smiles_path else None,
        "smiles_source": smiles_meta,
        "n_designs": len(categories),
        "cardinalities": [len(o) for o in options],
        "csv_header": header,
        "id_rule": "zero-based data.csv data-row index",
        "utility": utility.spec(),
    }
    inst = Instance(names, options, categories, outcomes, context, utility, manifest, descriptors, smiles)
    return inst.with_scenario(scenario)


# ---- scoring (§6, §7.4) ---------------------------------------------------------
def set_utility(inst: Instance, designs) -> float:
    return max(inst.u(i) for i in designs)


def score_episode(inst: Instance, evaluated, final_recommendation, stage_recommendations=(),
                  n_intermediate: int = 0) -> dict:
    """Evaluator-only.  I = all evaluated designs (every one is a legal recommendation).
    final_recommendation=None (aborted / algorithm_error) counts as no recommendation:
    u(S) := min_x U*(f(x)), regret = u* - min_x U*(f(x)) (decision 2026-12-06, item 2).
    With nothing evaluated, best_evaluated_utility is None and the whole regret is search loss.
    Intermediate list has n_intermediate entries; stages never reached are None."""
    u_star, u_min = inst.u_star(), inst.u_min()
    failed = final_recommendation is None
    u_final = u_min if failed else set_utility(inst, final_recommendation)
    best = set_utility(inst, evaluated) if evaluated else None
    inter = [set_utility(inst, s) for s in stage_recommendations][:n_intermediate]
    inter += [None] * (n_intermediate - len(inter))
    return {
        "failed": failed,
        "u_star": u_star,
        "u_min": u_min,
        "u_final": u_final,
        "regret": u_star - u_final,
        "search_loss": u_star - (u_min if best is None else best),
        "select_loss": 0.0 if best is None else best - u_final,
        "best_evaluated_utility": best,
        "intermediate_set_utilities": inter,
    }

"""Finite, noiseless lookup task for the NRL foam data."""
import hashlib
import json
import math
from pathlib import Path

from ..protocol import AlternatingConfig, Switches, make_session, rules_text

VERSION = "nrl-foam-v1"
SOURCE_SHA256 = "eba4968d97e54032fb0fd4ecf3348b6275b68db0802fd301c93959b2b0256a54"
SCENARIOS = {
    "screen": ("gasoline", 0.0, False),
    "recipe_control": ("recipes", 0.0, False),
    **{f"{family}_{percent}": ("recipes", percent / 100, gated)
       for family, gated in [("discount", False), ("procurement", True)]
       for percent in (25, 50, 75, 100)},
}
PRICES = {"solvent": 1, "commercial": 2, "synthesized": 8}
PROPERTIES = (
    {"name": "expansion", "unit": "ratio", "direction": "maximize",
     "definition": "Mean foam expansion ratio before and after the test"},
    {"name": "speed", "unit": "1/min", "direction": "maximize",
     "definition": "Reciprocal time to extinction, zero for observed non-extinction"},
    {"name": "cost", "unit": "relative units/kg solution", "direction": "minimize",
     "definition": "Synthetic ingredient cost index"},
)


def cost_index(components):
    """Exclude products and unresolved recipes instead of assigning free material."""
    if not components or any(c["tier"] is None or c["wt_pct"] is None for c in components):
        return None
    return sum(c["wt_pct"] * PRICES[c["tier"]] for c in components) / 100


def utility(expansion, speed, cost=None, weight=0.0, gated=False):
    """Smooth performance with a discount or a target-dependent price benefit."""
    if not (0 <= weight <= 1 and math.isfinite(expansion) and expansion > 0
            and math.isfinite(speed) and speed >= 0):
        raise ValueError("invalid screening inputs")
    if cost is None and weight:
        raise ValueError("missing cost")
    if cost is not None and (not math.isfinite(cost) or cost < 0):
        raise ValueError("invalid cost")
    expansion_score = expansion**2 / (expansion**2 + 7**2)
    # 1/min corresponds to the 60 second anchor.
    speed_score = speed**2 / (speed**2 + 1)
    performance = math.sqrt(expansion_score * speed_score)
    affordability = 1 / (1 + (cost or 0) / 0.02)
    factor = float(expansion >= 7 and speed >= 1) if gated else performance
    return (1 - weight) * performance + weight * factor * affordability


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class FoamTask:
    def __init__(self, catalog, responses, scenario):
        pool, self.weight, gated = SCENARIOS[scenario]
        self.properties = PROPERTIES[:2] if pool == "gasoline" else PROPERTIES
        self.rows = [r for r in responses if pool == "gasoline" or r["cost"] is not None]
        self.designs = [catalog[r["catalog_id"]] for r in self.rows]
        self.n_designs = len(self.rows)
        self.values = tuple(utility(*self.f(i), weight=self.weight, gated=gated)
                            for i in range(self.n_designs))

    def u_star(self):
        return max(self.values)

    def u_min(self):
        return min(self.values)

    def f(self, i):
        if not 0 <= i < self.n_designs:
            raise IndexError(i)
        return tuple(self.rows[i][p["name"]] for p in self.properties)

    def u(self, i):
        if not 0 <= i < self.n_designs:
            raise IndexError(i)
        return self.values[i]

    def start(self, cfg=AlternatingConfig(property_budget=12, utility_budget=3),
              switches=Switches()):
        """Return public JSON and an evaluator-side session for explicit actions."""
        names = sorted({c["name"] for d in self.designs for c in d["components"]})
        features = [f"{label}:{n}" for label in ("present", "wt_pct", "unknown_dose")
                    for n in names]
        designs = []
        for i, d in enumerate(self.designs):
            doses = {c["name"]: c["wt_pct"] for c in d["components"]}
            x = ([int(n in doses) for n in names] + [doses.get(n) or 0 for n in names]
                 + [int(n in doses and doses[n] is None) for n in names])
            designs.append({"id": i, "name": d["name"], "x": x})
        info = {
            "schema": VERSION + "-public/1", "n_designs": self.n_designs,
            "properties": [dict(p) for p in self.properties],
            "representations": {"features": features, "designs": designs},
            "context": ("Screen formulations on a 19 cm gasoline fire near 1500 mL/min. "
                        "Faster extinction and more expansion are desirable."
                        + (" Ingredient cost may matter." if len(self.properties) == 3 else "")
                        if switches.context else None),
            "rules": rules_text(cfg, switches),
        }
        return info, make_session(self, cfg, switches)


def load_task(directory="prepared/nrl-v1", scenario="screen"):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest["version"] != VERSION or manifest["source_sha256"] != SOURCE_SHA256:
        raise ValueError("incompatible NRL dataset")

    def read(name):
        path = directory / name
        if digest(path) != manifest["sha256"][name]:
            raise ValueError(f"checksum mismatch for {name}")
        return json.loads(path.read_text(encoding="utf-8"))

    return FoamTask(read("catalog.json"), read("private/responses.json"), scenario)

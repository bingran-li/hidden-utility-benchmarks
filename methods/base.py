"""Shared scaffolding for the v2 reference methods (docs/human/TASKS.md §3). PILOT.

Imports nothing from the benchmark: everything an algorithm knows arrives through
`start(public)` / `act(feedback)` (docs/human/USAGE.md).  Each method declares items (a)-(f) of
docs/human/TASKS.md §3 in its class attribute SPEC.

Conventions shared by all methods (docs/human/TASKS.md §3.1):
  * random streams are derived from (seed, tag, index) with numpy SeedSequence, so a run is a
    pure function of the seed;
  * the first N_INIT=8 property evaluations are the first 8 entries of one seeded permutation of
    all designs, hence identical across methods for the same seed (paired comparison);
  * ties among maximisers of an acquisition value are broken uniformly at random (seeded);
    ties in recommendation rules are broken by the smallest design id;
  * an unexpected rejection by the benchmark is a bug of the method, not something to retry:
    the method raises (status `algorithm_error`) and the failure is counted by the harness.
"""
from __future__ import annotations

import numpy as np
from scipy import special
from scipy.stats import qmc

N_INIT = 8      # docs/human/TASKS.md §3.1: initial design size
N_F = 32        # docs/human/TASKS.md §3.1: QMC posterior samples per candidate

# stream tags
T_INIT, T_REC, T_MC, T_TIE, T_POOL, T_RESAMPLE, T_WEIGHTS, T_TORCH = range(1, 9)


def stream(seed: int, tag: int, index: int = 0) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(seed), int(tag), int(index)]))


def sobol_normals(rng: np.random.Generator, n: int = N_F, d: int = 3) -> np.ndarray:
    """n x d standard-normal QMC points from a scrambled Sobol' sequence (n must be a power of 2)."""
    u = qmc.Sobol(d=d, scramble=True, seed=rng).random(n)
    return special.ndtri(np.clip(u, 1e-12, 1 - 1e-12))


def argmax_random_ties(values: np.ndarray, rng: np.random.Generator) -> int:
    """Index of a maximiser; exact ties are broken uniformly at random."""
    values = np.asarray(values, dtype=float)
    best = values.max()
    ties = np.flatnonzero(values == best)
    return int(ties[0] if len(ties) == 1 else rng.choice(ties))


class MethodBase:
    """Protocol bookkeeping.  Subclasses implement `select_next()` and `recommend_ids()`."""

    SPEC: dict = {}
    PRIVILEGED = False

    def __init__(self, seed: int):
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise TypeError("seed must be an int")
        self.seed = int(seed)
        self.diagnostics: dict = {}
        self._started = False

    # ---- interface -----------------------------------------------------------------
    def start(self, public: dict) -> None:
        if self._started:
            raise RuntimeError("start() may be called once")
        self._started = True
        rules = public["rules"]
        self.protocol = rules["protocol"]
        if self.protocol not in ("alternating", "multistage"):
            raise ValueError(f"unsupported protocol {self.protocol!r}")
        self.rules = rules
        self.k = int(rules["recommend_size"])
        props = public["properties"]
        self.prop_names = [p["name"] for p in props]
        if any(p["direction"] != "minimize" for p in props):
            raise ValueError("methods are written for all-minimise properties")
        designs = public["representations"]["designs"]
        self.ids = [int(d["id"]) for d in designs]
        self.X = np.array([d["onehot"] for d in designs], dtype=float)
        self.pos = {i: p for p, i in enumerate(self.ids)}
        self.init_order = stream(self.seed, T_INIT).permutation(len(self.ids))
        self.evaluated: list = []           # design ids, in order
        self.y: dict = {}                   # id -> np.ndarray(3), minimise
        self.util: dict = {}                # id -> observed utility
        self.state: dict = {}
        self._queue: list = []
        self._calls = {"mc": 0, "tie": 0, "res": 0}
        self.on_start(public)

    def act(self, feedback):
        self._ingest(feedback)
        if self._queue:
            return self._queue.pop(0)
        return self._act_alternating() if self.protocol == "alternating" else self._act_multistage()

    # ---- hooks ---------------------------------------------------------------------
    def on_start(self, public: dict) -> None:
        pass

    def on_evaluated(self, design: int, y: np.ndarray) -> None:
        pass

    def on_utilities(self, observed: list) -> None:
        pass

    def acquisition_values(self):
        """(candidate positions, acquisition values) over all unevaluated designs."""
        raise NotImplementedError

    def select_next(self) -> int:
        """Design id of the next property evaluation (called after the initial design):
        a maximiser of `acquisition_values`, exact ties broken uniformly at random."""
        cand, vals = self.acquisition_values()
        return self.ids[int(cand[argmax_random_ties(vals, self.tie_rng())])]

    def recommend_ids(self) -> list:
        raise NotImplementedError

    # ---- bookkeeping ----------------------------------------------------------------
    def _ingest(self, fb) -> None:
        if fb is None:
            return
        if not fb["accepted"]:
            raise RuntimeError(f"unexpected rejection (method bug): {fb['error']}")
        self.state = fb["state"]
        res = fb["result"]
        if "y" in res:
            i = int(res["design"])
            y = np.array([res["y"][n] for n in self.prop_names], dtype=float)
            self.evaluated.append(i)
            self.y[i] = y
            self.on_evaluated(i, y)
        elif "utility" in res:
            self.util[int(res["design"])] = float(res["utility"])
            self.on_utilities([int(res["design"])])
        elif res.get("utilities"):
            got = []
            for item in res["utilities"]:
                self.util[int(item["design"])] = float(item["utility"])
                got.append(int(item["design"]))
            self.on_utilities(got)

    def _evaluate_action(self) -> dict:
        n = len(self.evaluated)
        if n < N_INIT:
            i = self.ids[int(self.init_order[n])]
        else:
            i = int(self.select_next())
        return {"type": "evaluate", "design": int(i)}

    def _recommend_action(self) -> dict:
        return {"type": "recommend", "designs": [int(i) for i in self.recommend_ids()]}

    def unevaluated_positions(self) -> np.ndarray:
        mask = np.ones(len(self.ids), dtype=bool)
        mask[[self.pos[i] for i in self.evaluated]] = False
        return np.flatnonzero(mask)

    def evaluated_matrix(self):
        """(ids, X, Y) of evaluated designs in evaluation order."""
        ids = list(self.evaluated)
        return ids, self.X[[self.pos[i] for i in ids]], np.array([self.y[i] for i in ids])

    def tie_rng(self):
        self._calls["tie"] += 1
        return stream(self.seed, T_TIE, self._calls["tie"])

    def mc_normals(self) -> np.ndarray:
        self._calls["mc"] += 1
        return sobol_normals(stream(self.seed, T_MC, self._calls["mc"]))

    # ---- protocol flow (overridable) ---------------------------------------------------
    def evaluations_remaining(self) -> int:
        if "evaluations_remaining" in self.state:
            return int(self.state["evaluations_remaining"])
        return int(self.rules["property_budget"])

    def _act_alternating(self) -> dict:
        if self.evaluations_remaining() > 0 and len(self.evaluated) < len(self.ids):
            return self._evaluate_action()
        return self._recommend_action()

    def _act_multistage(self) -> dict:
        phase = self.state.get("phase", "evaluate")
        return self._evaluate_action() if phase == "evaluate" else self._recommend_action()

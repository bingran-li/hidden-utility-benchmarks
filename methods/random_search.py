"""Random (docs/human/TASKS.md §3.2). Reference baseline; ignores C and utility feedback."""
from __future__ import annotations

import numpy as np

from .base import MethodBase, T_REC, stream


class RandomMethod(MethodBase):
    SPEC = {
        "name": "Random",
        "a": "next property evaluation: the next design of a seeded uniform permutation of all designs (= uniform without replacement; its first 8 entries are the shared initial design)",
        "b": "recommendation (stage and final): 3 designs drawn uniformly without replacement from the evaluated designs (seeded stream per call)",
        "c": "utility observations: never requested; returned stage utilities are ignored",
        "d": "none (no model, no preprocessing)",
        "e": "never produces an illegal action; an unexpected rejection raises (algorithm_error)",
        "f": "numpy SeedSequence([seed, tag, index]) streams: initial permutation, recommendation draws",
    }

    def select_next(self) -> int:
        return self.ids[int(self.init_order[len(self.evaluated)])]

    def recommend_ids(self) -> list:
        self._calls["rec"] = self._calls.get("rec", 0) + 1
        rng = stream(self.seed, T_REC, self._calls["rec"])
        pool = sorted(self.evaluated)
        pick = rng.choice(len(pool), size=self.k, replace=False)
        return [pool[int(j)] for j in pick]

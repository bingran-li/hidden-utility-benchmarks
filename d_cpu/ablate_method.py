"""Diagnostic PILOT only. No benchmark imports; all observations via start/act.
Frozen per-seed query counts are a post-hoc timing intervention, not original KG policy.
"""
from methods.ei_uu import EIUUMethod
from methods.base import N_INIT, T_MC, T_TIE, stream, sobol_normals
from methods import preference as pref
import numpy as np


class DiagnosticEIUU(EIUUMethod):
    def __init__(self, seed, search_posterior, recommend_posterior, schedule):
        super().__init__(seed)
        self.search_posterior = bool(search_posterior)
        self.recommend_posterior = bool(recommend_posterior)
        self.schedule = tuple(int(n) for n in schedule)
        if len(self.schedule) != 6 or sorted(self.schedule) != list(self.schedule) or not all(8 <= n <= 60 for n in self.schedule):
            raise ValueError('schedule must have six nondecreasing evaluation counts in [8,60]')
        self._prior_context = False

    def on_start(self, public):
        super().on_start(public)
        if self.protocol != 'alternating':
            raise ValueError('Alternating only')
        self._prior = pref.posterior(self.W_all, np.empty((0, 3)))

    def _posterior(self):
        return self._prior if self._prior_context else super()._posterior()

    def _ei_uu_values(self):
        # Parent increments res before sampling: evaluation n uses index n-8+1.
        self._calls['res'] = len(self.evaluated) - N_INIT
        self._prior_context = not self.search_posterior
        try:
            return super()._ei_uu_values()
        finally:
            self._prior_context = False

    def mc_normals(self):
        return sobol_normals(stream(self.seed, T_MC, len(self.evaluated) - N_INIT + 1))

    def tie_rng(self):
        return stream(self.seed, T_TIE, len(self.evaluated) - N_INIT + 1)

    def recommend_ids(self):
        self._prior_context = not self.recommend_posterior
        try:
            return super().recommend_ids()
        finally:
            self._prior_context = False

    def _act_alternating(self):
        n = len(self.evaluated)
        if n < N_INIT:
            return self._evaluate_action()
        k = len(self.util)
        if k < 6 and n >= self.schedule[k]:
            # Selection of query objects always uses learned posterior, in all four arms.
            # First query pair is atomic, as in the original implementation.
            kg = self._kg_candidates()
            if kg is None:
                raise RuntimeError('no legal query candidate')
            pair = kg[1]
            if len(pair) == 2:
                if self.schedule[k:k+2] != (n, n):
                    raise RuntimeError('first query pair schedule mismatch')
                self._queue = [{'type': 'utility', 'design': int(pair[1])}]
            return {'type': 'utility', 'design': int(pair[0])}
        return self._evaluate_action() if self.evaluations_remaining() else self._recommend_action()

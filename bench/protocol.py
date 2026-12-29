"""Layer 2: interaction protocols (docs/human/TASKS.md; docs/human/TASKS.md §2).

A Session owns all hidden state.  The only things that leave it are plain-JSON
messages: `public_info()` once, then one response per `step(action)`.
Illegal actions are rejected without consuming budget; the interaction continues.
"""
from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass

from .instance import PROPERTIES, Instance

ALTERNATING = "alternating"
MULTISTAGE = "multistage"


@dataclass(frozen=True)
class Switches:
    context: bool = True            # provide C
    utility_feedback: bool = True   # open utility observations


@dataclass(frozen=True)
class AlternatingConfig:
    property_budget: int = 60
    utility_budget: int = 6
    recommend_size: int = 3
    name: str = ALTERNATING


@dataclass(frozen=True)
class MultiStageConfig:
    stages: int = 3
    evals_per_stage: int = 20
    recommend_size: int = 3
    feedback_stages: tuple = (1, 2)   # stages whose recommendation set returns U*
    name: str = MULTISTAGE


STANDARD_CONFIGS = {ALTERNATING: AlternatingConfig(), MULTISTAGE: MultiStageConfig()}


def config_to_json(cfg) -> dict:
    d = asdict(cfg)
    if "feedback_stages" in d:
        d["feedback_stages"] = list(d["feedback_stages"])
    return d


def is_standard(cfg) -> bool:
    return config_to_json(cfg) == config_to_json(STANDARD_CONFIGS[cfg.name])


# ---- public information (docs/human/TASKS.md §1.2; §7.4 switches) ---------------------
def rules_text(cfg, switches: Switches) -> dict:
    if cfg.name == ALTERNATING:
        return {
            "protocol": ALTERNATING,
            "actions": {
                "evaluate": "{'type':'evaluate','design':id} -> properties of a not-yet-evaluated design",
                "utility": "{'type':'utility','design':id} -> noiseless utility of an evaluated design whose utility was not yet observed",
                "recommend": "{'type':'recommend','designs':[ids]} -> ends the episode; ids distinct and evaluated",
            },
            "property_budget": cfg.property_budget,
            "utility_budget": cfg.utility_budget if switches.utility_feedback else 0,
            "utility_feedback": switches.utility_feedback,
            "recommend_size": cfg.recommend_size,
            "budgets_may_be_left_unused": True,
            "score": "terminal simple regret of the recommended set (best-of-set utility); not revealed",
        }
    return {
        "protocol": MULTISTAGE,
        "actions": {
            "evaluate": "{'type':'evaluate','design':id} -> properties of a not-yet-evaluated design; exactly evals_per_stage per stage",
            "recommend": "{'type':'recommend','designs':[ids]} -> stage recommendation from designs evaluated so far; ends the stage",
        },
        "stages": cfg.stages,
        "evals_per_stage": cfg.evals_per_stage,
        "recommend_size": cfg.recommend_size,
        "utility_feedback": switches.utility_feedback,
        "feedback_stages": list(cfg.feedback_stages) if switches.utility_feedback else [],
        "final_may_reuse_earlier_recommendations": True,
        "score": "terminal simple regret of the final-stage recommendation set (best-of-set utility); not revealed",
    }


def public_info(inst: Instance, cfg, switches: Switches) -> dict:
    designs = [{"id": i, "labels": inst.labels(i), "onehot": inst.onehot(i)}
               for i in range(inst.n_designs)]
    representations = {
        "parameters": [{"name": n, "options": list(o)} for n, o in zip(inst.parameter_names, inst.options)],
        "designs": designs,
        "descriptors": copy.deepcopy(inst.descriptors),
        "smiles": copy.deepcopy(inst.smiles),
    }
    return {
        "schema": "redoxmers-v2-public/1",
        "context": inst.context if switches.context else None,
        "properties": [dict(p) for p in PROPERTIES],
        "representations": representations,
        "n_designs": inst.n_designs,
        "rules": rules_text(cfg, switches),
    }


# ---- sessions -----------------------------------------------------------------
class Rejected(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


class _Session:
    def __init__(self, inst: Instance, cfg, switches: Switches):
        if cfg.recommend_size < 1:
            raise ValueError("recommend_size must be >= 1")
        self.inst, self.cfg, self.switches = inst, cfg, switches
        self.evaluated: list[int] = []         # in evaluation order
        self._evaluated_set: set[int] = set()
        self.utility_observed: list[int] = []  # designs whose U* was returned, in order
        self.stage_recommendations: list[list[int]] = []
        self.final_recommendation: list[int] | None = None
        self.done = False
        self.n_rejected = 0
        self.n_steps = 0

    # common helpers --------------------------------------------------------
    def _check_design(self, action) -> int:
        i = action.get("design")
        if not _is_int(i) or not (0 <= i < self.inst.n_designs):
            raise Rejected("bad_design", f"'design' must be an integer id in [0, {self.inst.n_designs})")
        return i

    def _check_recommendation(self, action) -> list:
        ids = action.get("designs")
        k = self.cfg.recommend_size
        if not isinstance(ids, list) or not all(_is_int(i) for i in ids):
            raise Rejected("bad_recommendation", "'designs' must be a list of integer ids")
        if len(ids) != k:
            raise Rejected("bad_recommendation", f"recommendation must contain exactly {k} designs")
        if len(set(ids)) != k:
            raise Rejected("bad_recommendation", "recommended designs must be distinct")
        missing = [i for i in ids if i not in self._evaluated_set]
        if missing:
            raise Rejected("not_evaluated", f"recommended designs must already be evaluated: {missing}")
        return list(ids)

    def _evaluate(self, i: int) -> dict:
        if i in self._evaluated_set:
            raise Rejected("already_evaluated", f"design {i} was already evaluated")
        self.evaluated.append(i)
        self._evaluated_set.add(i)
        names = (p["name"] for p in getattr(self.inst, "properties", PROPERTIES))
        return {"design": i, "y": dict(zip(names, self.inst.f(i), strict=True))}

    def _validate_shape(self, action, allowed: dict):
        if not isinstance(action, dict):
            raise Rejected("bad_action", "action must be a JSON object")
        kind = action.get("type")
        if kind not in allowed:
            raise Rejected("bad_action_type", f"'type' must be one of {sorted(allowed)}")
        extra = set(action) - {"type", allowed[kind]}
        if extra:
            raise Rejected("bad_action", f"unexpected keys {sorted(extra)}")
        return kind

    def step(self, action) -> dict:
        if self.done:
            raise RuntimeError("episode already finished")
        self.n_steps += 1
        before = self.state()
        try:
            result = self._apply(action)
        except Rejected as rej:
            self.n_rejected += 1
            assert self.state() == before, "rejected action must not change state"
            return {"accepted": False, "error": {"code": rej.code, "message": rej.message},
                    "result": None, "state": self.state()}
        return {"accepted": True, "error": None, "result": result, "state": self.state()}

    # evaluator-side ---------------------------------------------------------
    def record(self) -> dict:
        return {"evaluated": list(self.evaluated), "utility_observed": list(self.utility_observed),
                "stage_recommendations": [list(s) for s in self.stage_recommendations],
                "final_recommendation": None if self.final_recommendation is None else list(self.final_recommendation)}


class AlternatingSession(_Session):
    ACTIONS = {"evaluate": "design", "utility": "design", "recommend": "designs"}

    def utility_budget(self) -> int:
        return self.cfg.utility_budget if self.switches.utility_feedback else 0

    def state(self) -> dict:
        return {
            "protocol": ALTERNATING,
            "done": self.done,
            "evaluations_used": len(self.evaluated),
            "evaluations_remaining": self.cfg.property_budget - len(self.evaluated),
            "utility_used": len(self.utility_observed),
            "utility_remaining": self.utility_budget() - len(self.utility_observed),
        }

    def _apply(self, action) -> dict:
        kind = self._validate_shape(action, self.ACTIONS)
        if kind == "evaluate":
            i = self._check_design(action)
            if len(self.evaluated) >= self.cfg.property_budget:
                raise Rejected("property_budget_exhausted", "property evaluation budget is used up")
            return self._evaluate(i)
        if kind == "utility":
            if not self.switches.utility_feedback:
                raise Rejected("utility_disabled", "utility observations are switched off")
            i = self._check_design(action)
            if len(self.utility_observed) >= self.utility_budget():
                raise Rejected("utility_budget_exhausted", "utility observation budget is used up")
            if i not in self._evaluated_set:
                raise Rejected("not_evaluated", f"design {i} has not been evaluated")
            if i in self.utility_observed:
                raise Rejected("utility_already_observed", f"utility of design {i} was already observed")
            self.utility_observed.append(i)
            return {"design": i, "utility": self.inst.u(i)}
        ids = self._check_recommendation(action)
        self.final_recommendation = ids
        self.done = True
        return {"designs": ids, "episode_finished": True}


class MultiStageSession(_Session):
    ACTIONS = {"evaluate": "design", "recommend": "designs"}

    def __init__(self, inst, cfg, switches):
        super().__init__(inst, cfg, switches)
        if cfg.stages * cfg.evals_per_stage > inst.n_designs:
            raise ValueError("not enough designs for the stage quotas")
        self.stage = 1

    def _stage_evals(self) -> int:
        return len(self.evaluated) - (self.stage - 1) * self.cfg.evals_per_stage

    def phase(self) -> str:
        if self.done:
            return "finished"
        return "evaluate" if self._stage_evals() < self.cfg.evals_per_stage else "recommend"

    def state(self) -> dict:
        return {
            "protocol": MULTISTAGE,
            "done": self.done,
            "stage": self.stage,
            "phase": self.phase(),
            "stage_evaluations_remaining": 0 if self.done else self.cfg.evals_per_stage - self._stage_evals(),
            "evaluations_used": len(self.evaluated),
            "utility_used": len(self.utility_observed),
        }

    def _apply(self, action) -> dict:
        if isinstance(action, dict) and action.get("type") == "utility":
            raise Rejected("utility_not_an_action",
                           "multi-stage returns utilities only for stage recommendation sets")
        kind = self._validate_shape(action, self.ACTIONS)
        if kind == "evaluate":
            i = self._check_design(action)
            if self.phase() != "evaluate":
                raise Rejected("stage_quota_reached",
                               f"stage {self.stage} evaluation quota is used up; recommend next")
            return self._evaluate(i)
        if self.phase() != "recommend":
            raise Rejected("stage_quota_not_reached",
                           f"stage {self.stage} needs {self.cfg.evals_per_stage - self._stage_evals()} more evaluations")
        ids = self._check_recommendation(action)
        stage = self.stage
        self.stage_recommendations.append(ids)
        result = {"stage": stage, "designs": ids, "utilities": None}
        if self.switches.utility_feedback and stage in self.cfg.feedback_stages:
            result["utilities"] = [{"design": i, "utility": self.inst.u(i)} for i in ids]
            self.utility_observed.extend(ids)
        if stage == self.cfg.stages:
            self.final_recommendation = ids
            self.done = True
            result["episode_finished"] = True
        else:
            self.stage += 1
            result["episode_finished"] = False
        return result


def make_session(inst: Instance, cfg, switches: Switches = Switches()):
    if cfg.name == ALTERNATING:
        return AlternatingSession(inst, cfg, switches)
    if cfg.name == MULTISTAGE:
        return MultiStageSession(inst, cfg, switches)
    raise ValueError(f"unknown protocol {cfg.name}")


def finite_json(value) -> bool:
    """True if a JSON-plain value has no NaN/inf (used by tests and runner)."""
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(finite_json(v) for v in value.values())
    if isinstance(value, list):
        return all(finite_json(v) for v in value)
    return True

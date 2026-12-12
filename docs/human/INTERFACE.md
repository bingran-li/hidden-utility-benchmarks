# Code interface

**Audience: human readers and method implementers.** JSON-like action/feedback conventions; this is not an AI work plan.

## Algorithm lifecycle

`method = Method(seed)`; `method.start(public)` once; repeatedly call `method.act(previous_feedback)` until the evaluator ends the episode. First feedback is `None`. A method returns one action:

```python
{"type": "evaluate", "design": 17}
{"type": "utility", "design": 17}  # Alternating only
{"type": "recommend", "designs": [17, 23, 42]}
```

Only previously evaluated designs may be queried/recommended; no duplicate property evaluations or utility queries. Exactly three distinct recommendations. Multi-stage recommendations occur only after each quota is met. Unexpected rejected actions are method errors, not opportunities to inspect hidden state.

## Information boundary

Redoxmers public info contains property names/directions, budgets/protocol rules, design IDs and categorical one-hot vectors, and optional explicitly provided context/representations. DOCKSTRING uses compact `feature_matrix` and aligned `design_ids`, nine already-oriented minimizing properties and rules. Structural features must never contain docking scores or utility calibration.

The evaluator returns:

```python
{
    "accepted": True,
    "error": None,
    "result": {"design": 17, "y": {"property_name": 1.2}},
    "state": {"protocol": "alternating", "evaluations_remaining": 59}
}
```

The example illustrates shape, not the complete task-specific state. Actual schemas are enforced in `bench/protocol.py` and `dockstring_pilot/evaluator.py`. A utility observation returns a scalar under `result.utility`; an intermediate Multi-stage recommendation may return `result.utilities`, a list of design/utility objects. Final scores are evaluator-side, not an extra observation available to the policy.

## Independent evaluation

The runner alone connects methods to evaluator truth. `verifier/verify.py` independently reconstructs Redoxmers protocol/scoring; `dockstring_pilot/verify.py` independently enforces strict action/response/state schemas and recomputes probe9 scores. The algorithms import neither utility specification. Private evaluator arrays must not be passed in the public mapping or hidden inside features.

`methods/` is three-output reference code. `dockstring_pilot/algorithm.py` explicitly adapts dimension, directions at the evaluator boundary, preference differences and GP prediction. Passing nine columns to unmodified three-output methods is not supported.

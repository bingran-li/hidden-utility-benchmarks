"""Random reference algorithm (docs/human/TASKS.md §3.2), written only against docs/human/USAGE.md.

(a) evaluate: uniform over not-yet-evaluated designs
(b) recommend: uniform 3 (recommend_size) distinct evaluated designs
(c) utility observations: never requested; returned stage utilities are ignored
(d) no preprocessing   (e) never sends illegal actions   (f) randomness: random.Random(seed)

Imports nothing from the benchmark: all information comes from start()/act() messages.
"""
import random


class RandomAlgorithm:
    def __init__(self, seed: int):
        self.rng = random.Random(seed)

    def start(self, public: dict) -> None:
        self.rules = public["rules"]
        self.unevaluated = [d["id"] for d in public["representations"]["designs"]]
        self.evaluated = []

    def _recommend(self):
        return {"type": "recommend",
                "designs": self.rng.sample(sorted(self.evaluated), self.rules["recommend_size"])}

    def _evaluate(self):
        i = self.unevaluated.pop(self.rng.randrange(len(self.unevaluated)))
        return {"type": "evaluate", "design": i}

    def act(self, feedback):
        if feedback is not None and feedback["accepted"] and "y" in (feedback["result"] or {}):
            self.evaluated.append(feedback["result"]["design"])
        if self.rules["protocol"] == "alternating":
            remaining = (feedback["state"]["evaluations_remaining"] if feedback
                         else self.rules["property_budget"])
            return self._evaluate() if remaining > 0 and self.unevaluated else self._recommend()
        phase = feedback["state"]["phase"] if feedback else "evaluate"
        return self._evaluate() if phase == "evaluate" else self._recommend()

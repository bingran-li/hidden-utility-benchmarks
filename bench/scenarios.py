"""Evaluator-only synthetic preferences for the Redoxmers response table.

All coordinates are in d, E, G order. The original utility remains in instance.py.
"""
from dataclasses import dataclass
from math import exp


VERSION = "redoxmers-landscapes/1"
ORIGINAL = "original"
TARGETS = {
    "near": (0.07, 0.18, 0.35),
    "shallow": (0.10, 0.20, 0.34),
    "transition": (0.16, 0.25, 0.45),
    "central": (0.32, 0.42, 0.60),
    "deep": (0.50, 0.60, 0.72),
}
SCALES = {
    "localized-e": (0.08, 0.11, 0.38),
    "localized-g": (0.17, 0.20, 0.12),
}
SCENARIOS = (ORIGINAL, "aligned", *SCALES, *TARGETS, "bimodal", "diffuse", "interaction")


def _peak(z, center, width):
    return exp(-0.5 * sum(((x - t) / width) ** 2 for x, t in zip(z, center)))


@dataclass(frozen=True)
class ScenarioUtility:
    name: str
    low: tuple
    high: tuple
    front: tuple = ()

    @classmethod
    def calibrate(cls, name, outcomes):
        if name not in SCENARIOS or name == ORIGINAL:
            raise ValueError(f"unknown synthetic scenario {name!r}")
        low = tuple(map(min, zip(*outcomes)))
        high = tuple(map(max, zip(*outcomes)))
        if any(a == b for a, b in zip(low, high)):
            raise ValueError("synthetic scenarios require nonconstant d, E and G")
        utility = cls(name, low, high)
        if name != "aligned":
            return utility
        # Lexicographic order puts every possible dominator before its victim.
        front = []
        for row in sorted(set(outcomes)):
            z = utility.normalize(row)
            if not any(all(a <= b for a, b in zip(p, z)) for p in front):
                front.append(z)
        return cls(name, low, high, tuple(front))

    def spec(self):
        return {"version": VERSION, "scenario": self.name,
                "low": list(self.low), "high": list(self.high)}

    def normalize(self, y):
        # Oracle posterior draws can fall outside the observed box.
        return tuple(min(1.0, max(0.0, (x - a) / (b - a)))
                     for x, a, b in zip(y, self.low, self.high, strict=True))

    def __call__(self, y):
        z = self.normalize(y)
        if self.name == "aligned":
            # Largest simultaneous improvement available in all three costs.
            margin = max(min(x - a for x, a in zip(z, p)) for p in self.front)
            return exp(-max(0.0, margin) / 0.08)
        if self.name in SCALES:
            worst = max(x / s for x, s in zip(z, SCALES[self.name]))
            return exp(-0.5 * worst ** 2)
        if self.name in TARGETS:
            return _peak(z, TARGETS[self.name], 0.085)
        if self.name == "bimodal":
            return max(_peak(z, (0.05, 0.09, 0.34), 0.085),
                       _peak(z, (0.48, 0.55, 0.70), 0.06))
        if self.name == "diffuse":
            excess = [max(0.0, abs(x - t) - 0.20) for x, t in zip(z, TARGETS["central"])]
            return exp(-0.5 * sum((x / 0.12) ** 2 for x in excess))
        if self.name == "interaction":
            d, e, g = z
            residual = g - (0.25 + 0.90 * d ** 2 + 0.40 * e)
            return exp(-0.5 * ((residual / 0.03) ** 2 + ((d + e - 0.75) / 0.12) ** 2))
        raise ValueError(self.name)

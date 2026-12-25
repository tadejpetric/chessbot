"""Sparse, additive readouts of chess evidence, independent of the neural runtime."""

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path


def rule_version():
    root = Path(__file__).resolve().parent
    files = sorted((root / "rules").rglob("*.py")) + [root / "predictor.py"]
    sources = [(str(p.relative_to(root)), hashlib.sha256(p.read_bytes()).hexdigest()) for p in files]
    return hashlib.sha256(json.dumps(sources).encode()).hexdigest()


def load_readout(path):
    data = json.loads(Path(path).read_text())
    if data["schema"] != 1 or data["rules"] != rule_version():
        raise ValueError("Refit for the current rule revision")
    return Readout(**data["weights"])


def probabilities(logits):
    if not logits:
        return []
    peak = max(logits)
    exps = [math.exp(value - peak) for value in logits]
    total = sum(exps)
    return [value / total for value in exps]


@dataclass
class Features:
    moves: dict[str, dict[str, float]]
    position: dict[str, float]

    @classmethod
    def from_analysis(cls, analysis):
        moves = {}
        position = {}
        for match in analysis.matches:
            if match.move is None:
                terms = position
            else:
                # The position heads see the presence of a candidate feature.
                # A position-specific magnitude can be emitted under its own ID.
                if not match.policy_only and position.setdefault(match.rule, 1.) != 1.:
                    raise ValueError(f"Use a distinct position feature ID for {match.rule}")
                terms = moves.setdefault(match.move.uci(), {})
            previous = terms.setdefault(match.rule, match.activation)
            if previous != match.activation:
                raise ValueError(f"Conflicting activations for {match.rule} on {match.move}")
        return cls(moves, position)


@dataclass
class Prediction:
    policy: dict[str, float]
    wdl: list[float]
    moves_left: float | None

    @property
    def best_move(self):
        peak = max(self.policy.values(), default=0.)
        leaders = [move for move, prior in self.policy.items() if prior == peak]
        return leaders[0] if len(leaders) == 1 else None


@dataclass
class Readout:
    policy: dict[str, float] = field(default_factory=dict)
    value: dict[str, list[float]] = field(default_factory=dict)
    length: dict[str, float] = field(default_factory=dict)
    value_bias: list[float] = field(default_factory=lambda: [0., 0., 0.])
    length_bias: float | None = None

    def policy_score(self, terms):
        return sum(self.policy.get(name, 0.) * activation for name, activation in terms.items())

    def predict(self, moves, features):
        moves = tuple(moves)
        logits = [self.policy_score(features.moves.get(move, {})) for move in moves]
        value = self.value_bias.copy()
        length = self.length_bias
        for name, activation in features.position.items():
            for i, effect in enumerate(self.value.get(name, ())):
                value[i] += activation * effect
            if length is not None:
                length += activation * self.length.get(name, 0.)
        return Prediction(dict(zip(moves, probabilities(logits), strict=True)),
                          probabilities(value), None if length is None else max(0., length))

    def update(self, target, features, rate, *, policy=True):
        predicted = self.predict(target.policy if policy else (), features)
        if policy:
            for move, terms in features.moves.items():
                error = rate * (target.policy[move] - predicted.policy[move])
                for name, activation in terms.items():
                    self.policy[name] = self.policy.get(name, 0.) + activation * error
        delta = [rate * (t - p) for t, p in zip(target.wdl, predicted.wdl, strict=True)]
        for i, change in enumerate(delta):
            self.value_bias[i] += change
        for name, activation in features.position.items():
            weights = self.value.setdefault(name, [0., 0., 0.])
            for i, change in enumerate(delta):
                weights[i] += activation * change
        if target.moves_left is not None:
            # Fit the linear estimate before applying the nonnegative output constraint.
            if self.length_bias is None:
                self.length_bias = target.moves_left
            estimate = self.length_bias + sum(self.length.get(name, 0.) * x for name, x in features.position.items())
            change = rate * (target.moves_left - estimate) / (1 + sum(x*x for x in features.position.values()))
            self.length_bias += change
            for name, activation in features.position.items():
                self.length[name] = self.length.get(name, 0.) + activation * change

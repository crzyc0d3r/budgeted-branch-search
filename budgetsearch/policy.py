"""Selection rules for ExTS and a fixed-width UCT baseline."""
from dataclasses import dataclass
from math import exp, expm1, floor, fsum, isfinite, log, log2, sqrt
from random import Random

from .model import Node


@dataclass(frozen=True)
class Scale:
    """Global score bounds and linearly interpolated quartiles."""

    low: float
    high: float
    q25: float
    q75: float
    temperature: float = 0.3

    def __post_init__(self):
        if not all(isfinite(x) for x in (self.low, self.high, self.q25, self.q75, self.temperature)):
            raise ValueError("scale parameters must be finite")
        if not self.low <= self.q25 <= self.q75 <= self.high or self.temperature <= 0:
            raise ValueError("invalid quartiles or temperature")

    @classmethod
    def fit(cls, scores: list[float], temperature: float = 0.3) -> "Scale":
        if not scores or not all(map(isfinite, scores)):
            raise ValueError("a nonempty set of finite scores is required")
        values = sorted(scores)

        def quantile(q):
            rank = (len(values) - 1) * q
            i = floor(rank)
            return values[i] + (rank - i) * (values[min(i + 1, len(values) - 1)] - values[i])

        return cls(values[0], values[-1], quantile(0.25), quantile(0.75), temperature)

    def normalize(self, value: float) -> float:
        if not self.low <= value <= self.high:
            raise ValueError("observation outside current bounds")
        if self.low == self.high:
            return 0.0
        return (value - self.low) / (self.high - self.low)

    def shape(self, value: float) -> float:
        z = self.normalize(value)
        t = self.temperature
        # Algebraically equivalent to expm1(z/t)/expm1(1/t), even for small t.
        return exp((z - 1) / t) * expm1(-z / t) / expm1(-1 / t)


def capacity(node: Node, scale: Scale) -> int:
    if node.visits < 32 or (node.parent is not None and node.score < scale.q75):
        return 3
    return 3 + floor(log2(node.visits / 32))


def exuct(parent_visits: int, visits: float, hit_rate: float,
          observations: list[float], scale: Scale) -> float:
    shaped = fsum(map(scale.shape, observations)) / len(observations) if observations else 0.0
    return hit_rate ** sqrt(2) * shaped + sqrt(parent_visits) / (1 + visits)


def real_score(child: Node, scale: Scale, baseline: bool = False) -> float:
    """Call after giving unvisited children first priority."""
    n = child.visits
    if child.parent is None or not n:
        raise ValueError("expected a visited child")
    p = child.parent.visits
    if baseline:
        # The denominator includes failed proposals, whose utility is zero.
        mean = fsum(map(scale.normalize, child.rewards)) / n
        return mean + sqrt(2 * log(p) / n)
    return exuct(p, n, child.hits / n, child.rewards, scale)


@dataclass(frozen=True)
class Decision:
    at: int
    descend: int | None
    reason: str
    real: float | None = None
    virtual: float | None = None
    fair: float | None = None
    samples: int = 0


def choose(node: Node, scale: Scale, rng: Random, baseline: bool = False) -> Decision:
    """A missing descent index means expand at this node."""
    if not node.children:
        return Decision(node.index, None, "leaf")
    if baseline and len(node.children) < 3:
        return Decision(node.index, None, "fill")
    for child in node.children:
        if not child.visits:
            return Decision(node.index, child.index, "unvisited")

    best, value = max(((child, real_score(child, scale, baseline)) for child in node.children),
                      key=lambda pair: pair[1])
    if baseline:
        return Decision(node.index, best.index, "uct", value)
    if len(node.children) >= capacity(node, scale):
        return Decision(node.index, best.index, "capacity", value)
    if node.parent is not None and node.score < scale.q25:
        return Decision(node.index, best.index, "quality", value)

    fair = max(1.0, sum(c.visits for c in node.children) / len(node.children))
    rate = node.hits / node.visits
    k = max(1, floor(fair * node.hits / node.visits))
    pool = node.rewards + [node.score]
    samples = [rng.choice(pool) for _ in range(k)]
    virtual = exuct(node.visits, fair, rate, samples, scale)
    if virtual > value:
        return Decision(node.index, None, "widen", value, virtual, fair, k)
    return Decision(node.index, best.index, "deepen", value, virtual, fair, k)

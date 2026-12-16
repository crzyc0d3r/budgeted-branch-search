"""Immutable schedule values and mutable search statistics."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import NamedTuple


class Meeting(NamedTuple):
    id: str
    room: str
    start: int
    duration: int


Plan = tuple[Meeting, ...]


@dataclass(frozen=True, slots=True)
class Request:
    participants: frozenset[str]
    duration: int
    preferred: int
    weight: int


@dataclass(slots=True, eq=False)
class Node:
    index: int
    plan: Plan
    score: float
    parent: Node | None = field(default=None, repr=False)
    children: list[Node] = field(default_factory=list, repr=False)
    visits: int = 0
    rewards: list[float] = field(default_factory=list, repr=False)

    def __post_init__(self):
        if not math.isfinite(self.score):
            raise ValueError("candidate scores must be finite")

    @property
    def hits(self) -> int:
        # Each valid descendant expansion contributes one raw observation.
        return len(self.rewards)

    def path(self) -> list[int]:
        current = self
        indices = []
        while current is not None:
            indices.append(current.index)
            current = current.parent
        return indices[::-1]

"""Finite-budget candidate refinement with explicit backup paths."""
from collections.abc import Callable
from dataclasses import asdict, dataclass
from random import Random

from .model import Node, Plan
from .policy import Scale, choose
from .schedule import INITIAL, refine, validate


@dataclass
class Result:
    policy: str
    nodes: list[Node]
    best: Node
    max_depth: int
    trace: list[dict]

    def report(self, include_trace: bool = False) -> dict:
        root = self.nodes[0]
        result = {
            "policy": self.policy,
            "attempts": root.visits,
            "validation_calls": root.visits + 1,
            "invalid_fraction": 1 - root.hits / root.visits if root.visits else 0.0,
            "max_depth": self.max_depth,
            "initial_score": root.score,
            "best_score": self.best.score,
            "best_path": self.best.path(),
            "best_plan": [meeting._asdict() for meeting in self.best.plan],
        }
        if include_trace:
            result["trace"] = self.trace
        return result


def run(budget: int = 48, seed: int = 7, *, baseline: bool = False,
        initial: Plan = INITIAL, propose: Callable[[Plan, Random], Plan] = refine,
        score: Callable[[Plan], float | None] = validate, trace: bool = False) -> Result:
    """Use one proposal stream per run and an independent virtual-draw stream."""
    if type(budget) is not int or budget < 0:
        raise ValueError("budget must be a nonnegative integer")
    initial_score = score(initial)
    if initial_score is None:
        raise ValueError("infeasible initial plan")
    root = Node(0, initial, initial_score)
    result = Result("UCT" if baseline else "ExTS", [root], root, 0, [])
    edits, draws = Random(seed), Random(seed ^ 0x5A17)
    for attempt in range(1, budget + 1):
        scale = Scale.fit([n.score for n in result.nodes])
        node = root
        decisions = []
        depth = 0
        while True:
            decision = choose(node, scale, draws, baseline)
            if trace:
                decisions.append(asdict(decision))
            if decision.descend is None:
                break
            node = result.nodes[decision.descend]
            depth += 1

        plan = propose(node.plan, edits)
        reward = score(plan)
        new_index = None
        if reward is not None:
            new_index = len(result.nodes)
            child = Node(new_index, plan, reward, node)
            node.children.append(child)
            result.nodes.append(child)
            result.max_depth = max(result.max_depth, depth + 1)
            if reward > result.best.score:
                result.best = child
        if trace:
            result.trace.append({
                "attempt": attempt, "scale": asdict(scale), "decisions": decisions,
                "expanded": node.index, "created": new_index, "reward": reward,
                "best": result.best.score,
            })
        # An attempt belongs to the expansion point and its ancestors only.
        while node is not None:
            node.visits += 1
            if reward is not None:
                node.rewards.append(reward)
            node = node.parent
    return result

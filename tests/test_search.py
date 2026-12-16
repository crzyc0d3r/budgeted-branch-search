import contextlib
import io
import json
import unittest

from budgetsearch.__main__ import main
from budgetsearch.schedule import INITIAL, validate
from budgetsearch.search import run


class TestSearch(unittest.TestCase):
    def test_failure_then_success(self):
        edits = iter([(), INITIAL])
        result = run(2, propose=lambda p, r: next(edits), trace=True)
        root, child = result.nodes
        self.assertEqual((root.visits, root.hits, root.rewards), (2, 1, [74]))
        self.assertEqual((child.visits, child.hits, child.rewards), (0, 0, []))
        self.assertIsNone(result.trace[0]["created"])
        self.assertIs(result.best, root)
        self.assertEqual(result.report()["invalid_fraction"], 0.5)

    def test_deepening_and_ancestor_accounting(self):
        scores = iter([40, 80, 95, 99, None])
        result = run(4, seed=7, propose=lambda p, r: p, score=lambda p: next(scores), trace=True)
        self.assertEqual(result.trace[2]["decisions"][0]["reason"], "deepen")
        self.assertEqual(result.best.path(), [0, 1, 2, 3])
        self.assertEqual(result.nodes[0].rewards, [80, 95, 99])
        self.assertEqual(result.nodes[1].rewards, [95, 99])
        self.assertEqual(result.nodes[2].rewards, [99])
        self.assertEqual(result.nodes[3].rewards, [])
        self.assertEqual(len(result.nodes[0].children), 1)
        self.assertEqual([n.visits for n in result.nodes], [4, 3, 2, 1])

    def test_no_attempts_or_only_failures(self):
        for attempts in [0, 8]:
            result = run(attempts, propose=lambda plan, rng: ())
            self.assertEqual(result.best.path(), [0])
            self.assertEqual(result.report()["validation_calls"], attempts + 1)
            self.assertEqual(result.report()["invalid_fraction"], float(attempts > 0))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            run(1, initial=())
        with self.assertRaises(ValueError):
            run(-1)
        with self.assertRaises(ValueError):
            run(1.5)

    def test_equal_budgets_and_feasibility(self):
        for baseline in [False, True]:
            calls = []
            def objective(plan):
                calls.append(plan)
                return validate(plan)
            result = run(48, 7, baseline=baseline, score=objective, trace=True)
            self.assertEqual(len(calls), 49)
            self.assertEqual(result.nodes[0].visits, 48)
            self.assertEqual(validate(result.best.plan), result.best.score)
            self.assertGreaterEqual(result.best.score, validate(INITIAL))
            self.assertEqual(result.max_depth, max(len(n.path()) - 1 for n in result.nodes))
            for n in result.nodes:
                self.assertEqual(n.hits, sum(1 + c.hits for c in n.children))
                self.assertLessEqual(n.hits, n.visits)
            if baseline:
                self.assertEqual(len(result.nodes[0].children), 3)
                self.assertTrue(all(len(n.children) <= 3 for n in result.nodes))
            else:
                reasons = {d["reason"] for t in result.trace for d in t["decisions"]}
                self.assertTrue({"widen", "deepen", "capacity"} <= reasons)

    def test_trace_reproducible(self):
        def demo():
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                main(["--seed", "7", "--budget", "48", "--compare", "--trace"])
            return output.getvalue()
        first = demo()
        self.assertEqual(first, demo())
        rows = json.loads(first)
        self.assertEqual([row["policy"] for row in rows], ["ExTS", "UCT"])
        self.assertEqual([len(row["trace"]) for row in rows], [48, 48])

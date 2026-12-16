import itertools
import math
import random
import unittest

from budgetsearch.model import Node
from budgetsearch.policy import Scale, capacity, choose, real_score


class Draws:
    def __init__(self, values):
        self.values = iter(values)

    def choice(self, pool):
        value = next(self.values)
        if value not in pool:
            raise AssertionError("sample outside the parent pool")
        return value


class TestPolicy(unittest.TestCase):
    def test_appendix_i_all_triples(self):
        parent = Node(0, (), 52.33, visits=28, rewards=[55.33, 62.33, 60.67, 65.0])
        child = Node(1, (), 55.33, parent, visits=24, rewards=[62.33, 60.67, 65.0])
        parent.children.append(child)
        scale = Scale.fit([50.33, parent.score, *parent.rewards])
        self.assertAlmostEqual(real_score(child, scale), 0.24474658, places=7)
        pool = [*parent.rewards, parent.score]
        outcomes = [choose(parent, scale, Draws(values))
                    for values in itertools.product(pool, repeat=3)]
        self.assertEqual(len(outcomes), 125)
        self.assertTrue(all(d.fair == 24 and d.samples == 3 for d in outcomes))
        self.assertEqual(sum(d.descend is None for d in outcomes), 32)
        self.assertAlmostEqual(sum(d.virtual for d in outcomes) / 125, 0.23690804, places=7)

    def test_low_leaf_can_expand_but_internal_node_is_gated(self):
        scale = Scale.fit([0, 5, 10])
        node = Node(1, (), 0, Node(0, (), 5), visits=2, rewards=[10])
        self.assertEqual(choose(node, scale, Draws([])).reason, "leaf")
        node.children.append(Node(2, (), 10, node, visits=1))
        decision = choose(node, scale, Draws([]))
        self.assertEqual((decision.descend, decision.reason), (2, "quality"))

    def test_interpolation_and_widening(self):
        scale = Scale.fit([30, 0, 10, 20])
        self.assertEqual((scale.q25, scale.q75), (7.5, 22.5))
        root = Node(0, (), 0, visits=64)
        self.assertEqual(capacity(root, scale), 4)
        good = Node(1, (), 22.5, root, visits=63)
        self.assertEqual(capacity(good, scale), 3)
        good.visits = 64
        self.assertEqual(capacity(good, scale), 4)
        self.assertEqual(capacity(Node(2, (), 10, root, visits=128), scale), 3)

    def test_equal_scores_and_ties(self):
        scale = Scale.fit([9, 9])
        node = Node(0, (), 9, visits=4, rewards=[9, 9])
        node.children = [Node(i, (), 9, node, visits=1) for i in (1, 2)]
        decision = choose(node, scale, Draws([9]))
        self.assertEqual(decision.real, decision.virtual)
        self.assertEqual(decision.descend, 1)
        self.assertEqual(scale.shape(9), 0)

    def test_normalization_recomputed_after_new_maximum(self):
        old, new = Scale.fit([1, 2]), Scale.fit([1, 2, 5])
        self.assertEqual(old.shape(2), 1)
        self.assertLess(new.shape(2), old.shape(2))
        self.assertEqual(new.normalize(2), 0.25)
        self.assertEqual(Scale.fit([1, 2], 0.0001).shape(2), 1)

    def test_reject_nonfinite_scores_and_bad_temperatures(self):
        for value in (math.inf, -math.inf, math.nan):
            with self.assertRaises(ValueError):
                Scale.fit([1, value])
            with self.assertRaises(ValueError):
                Node(0, (), value)
        for t in (0, -1, math.nan, math.inf):
            with self.assertRaises(ValueError):
                Scale.fit([1, 2], temperature=t)

    def test_uct_counts_failures_as_zero(self):
        root = Node(0, (), 0, visits=8)
        child = Node(1, (), 1, root, visits=4, rewards=[1, 1])
        self.assertAlmostEqual(real_score(child, Scale.fit([0, 1]), True),
                               0.5 + math.sqrt(2 * math.log(8) / 4))

    def test_unvisited_children_have_first_priority(self):
        root = Node(0, (), 2, visits=4)
        root.children = [Node(i, (), 2, root) for i in (1, 2, 3)]
        for baseline in (False, True):
            self.assertEqual(choose(root, Scale.fit([2]), random.Random(5), baseline).descend, 1)

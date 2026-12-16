import random
import unittest

from budgetsearch.schedule import INITIAL, clock, refine, validate


def edited(i, **fields):
    return INITIAL[:i] + (INITIAL[i]._replace(**fields),) + INITIAL[i + 1:]


class TestSchedule(unittest.TestCase):
    def test_weighted_distance(self):
        self.assertEqual(validate(INITIAL), 74)
        self.assertEqual(validate(edited(1, start=4)), 78)
        self.assertEqual(clock(5), "10:15")

    def test_participant_conflict_across_rooms(self):
        # Intake and Demo share F. Oak and Elm are different rooms.
        self.assertIsNone(validate(edited(3, start=6)))
        self.assertIsNotNone(validate(edited(3, start=9)))

    def test_room_and_capacity(self):
        self.assertIsNone(validate(edited(3, start=3)))
        self.assertIsNone(validate(edited(2, room="Pine")))
        self.assertIsNone(validate(edited(0, room="Unknown")))

    def test_times_and_ids(self):
        for bad in (INITIAL[:-1], INITIAL + INITIAL[:1], edited(1, id="Design"),
                    edited(0, id="missing"), edited(1, start=-1), edited(4, start=15),
                    edited(4, start=12.5), edited(4, duration=1)):
            self.assertIsNone(validate(bad))
        self.assertIsNotNone(validate(edited(4, start=14)))

    def test_immutable_edits_cover_three_operations(self):
        rng = random.Random(1)
        before = repr(INITIAL)
        edits = set()
        for _ in range(80):
            updated = refine(INITIAL, rng)
            pairs = [(a, b) for a, b in zip(INITIAL, updated) if a != b]
            self.assertIn(len(pairs), [1, 2])
            if len(pairs) == 2:
                (a, b), (c, d) = pairs
                self.assertEqual((a.start, c.start), (d.start, b.start))
                edits.add("swap")
            elif pairs[0][0].room != pairs[0][1].room:
                edits.add("room")
            else:
                self.assertEqual(abs(pairs[0][0].start - pairs[0][1].start), 1)
                edits.add("shift")
        self.assertEqual(edits, {"swap", "room", "shift"})
        self.assertEqual(before, repr(INITIAL))

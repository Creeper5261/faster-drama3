import unittest
from pathlib import Path

from expert_profile import histogram, positions


class Sampling(unittest.TestCase):
    def test_exact_budget(self):
        for n in range(1, 23):
            picks = positions([1, 4, 17], n)
            self.assertEqual(sum(map(len, picks)), n)
            for selected, size in zip(picks, [1, 4, 17]):
                self.assertEqual(selected, sorted(set(selected)))
                self.assertTrue(all(0 <= i < size for i in selected))

    def test_all_and_ties(self):
        self.assertEqual(positions([1, 2]), [[0], [0, 1]])
        self.assertEqual(positions([4, 4], 3), [[1, 3], [2]])

    def test_invalid(self):
        for sizes, budget in [([], 1), ([0], None), ([3], 0), ([3], 4)]:
            with self.assertRaises(ValueError):
                positions(sizes, budget)
        with self.assertRaises(ValueError):
            histogram([Path("one"), Path("one")])

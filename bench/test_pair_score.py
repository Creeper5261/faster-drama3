import tempfile
import unittest
from pathlib import Path

from pair_score import committed, fixed, verify_attempts


class PairTest(unittest.TestCase):
    frames = [(i, 5) + (0,)*8 for i in range(9)]
    events = [(4, 4, 5, 1), (6, 7, 5, 0), (7, 7, 4, 0), (8, 8, 5, 1)]

    def test_reject_only_one_position(self):
        self.assertEqual(verify_attempts(self.frames, 15, 50, 1, self.events), [6, 7])
        self.assertEqual(verify_attempts(self.frames, 9, 100, 0,
                                         [(4, 4, 5, 1), (6, 6, 5, 1)]), [])
        self.assertEqual(verify_attempts(self.frames, 15, -1, 0, []), [])

    def test_controlled_all_rejected(self):
        events = [(i, i, 4, 0) for i in range(4, 9)]
        self.assertEqual(verify_attempts(self.frames, 15, 0, 0, events), list(range(4, 9)))

    def test_online_reject_at_eos(self):
        events = [(i, i-1, 5, 0) for i in range(4, 10)]
        self.assertEqual(verify_attempts(self.frames, 15, -2, 0, events), list(range(4, 10)))
        with self.assertRaises(ValueError):
            verify_attempts(self.frames, 15, -2, 0, events[:-1])
        with self.assertRaises(ValueError):
            verify_attempts(self.frames, 15, -3, 0, events[:-1]+[(9, 1, 1, 1)])

    def test_forged_results(self):
        for bad in (self.events[:2], self.events + self.events[-1:],
                    [(4, 4, 6, 1)] + self.events[1:],
                    [(4, 4, 5, 1), (6, 6, 5, 0), (7, 7, 5, 1)]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                verify_attempts(self.frames, 15, 50, 1, bad)

    def test_filter_only_rejected_rows(self):
        def block(n):
            return [f"{k} {n} {i}" for k in ("route", "layer_bits") for i in range(40)]
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/"trace"
            path.write_text("\n".join(block(33)+block(34)+block(33)))
            self.assertEqual(list(committed(path, iter([33]), "eos")), block(34)+block(33)+["finish eos"])
            with self.assertRaises(ValueError):
                list(committed(path, iter([30]), "eos"))

    def test_input_requires_all_books(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/"in"
            path.write_text("17 320 1 1 1 " + "1 "*9)
            with self.assertRaises(ValueError):
                fixed(path)


if __name__ == "__main__":
    unittest.main()

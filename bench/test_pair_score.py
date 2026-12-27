import tempfile
import unittest
from pathlib import Path

from pair_score import committed, fixed, inspect, verify_attempts, verify_windows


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

    def test_partial_accept_then_overlapping_rejection(self):
        # Row 6 is rejected twice and finally recomputed as a real anchor.
        events = [(4, 4, 5, 1), (5, 8, 5, 0), (6, 6, 4, 0),
                  (7, 7, 5, 1), (8, 8, 5, 1), (9, 1, 2, 0)]
        missed, windows = verify_windows(self.frames, 15, -3, 0, events, 3)
        self.assertEqual(windows, [(3, 3, 1), (5, 3, 0), (6, 3, 2)])
        self.assertEqual(missed, [5, 6, 6, 7, 8, 9])
        with self.assertRaises(ValueError):
            verify_windows(self.frames, 15, -3, 0, events[:-1], 3)
        with self.assertRaises(ValueError):
            verify_windows(self.frames, 15, -3, 0, events+[(10, 1, 2, 0)], 3)

    def test_truncated_window_and_gate(self):
        events = [(4, 4, 5, 1), (5, 5, 5, 1), (6, 6, 5, 1)]
        self.assertEqual(verify_windows(self.frames[:8], 8, 100, 0, events, 3)[1], [(3, 3, 3)])
        self.assertEqual(verify_windows(self.frames[:7], 7, 100, 0, events[:2], 3)[1], [(3, 2, 2)])
        self.assertEqual(verify_windows(self.frames, 15, -4, 0, [], 3), ([], []))
        with self.assertRaises(ValueError):
            verify_windows([self.frames[0]]*6, 15, -4, 0, [], 3)
        with self.assertRaises(ValueError):
            verify_windows(self.frames, 15, -4, 0, [], 4)

    def test_icl_without_oracle(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/"in"
            prefix = "17 320 7 248100 248046 198 248045 846 198 100 0 prefix 6 1 "
            path.write_text(prefix + "ref 0 " + "1 "*10)
            refs = {}
            self.assertEqual(fixed(path, request=True, conditioning=refs)[3], [])
            self.assertEqual(refs, {0: (1,)*10})
            for bad in ("ref 0 "+"2 "*10, "ref 1 "+"1 "*10, "ref 0 "+"1 "*9):
                path.write_text(prefix + bad)
                with self.assertRaises(ValueError):
                    fixed(path, request=True)

    def test_recorded_reference_includes_residuals(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/"frames.fixed"
            path.write_text("17 320 7 248100 248046 198 248045 846 198 100 1 " + "2 "*10 +
                            "prefix 6 1 ref 0 " + "1 "*10)
            refs = {}
            self.assertEqual(fixed(path, conditioning=refs)[3], [(2,)*10])
            self.assertEqual(refs, {0: (1,)*10})
            with self.assertRaisesRegex(ValueError, "archived reference"):
                inspect(path.parent, 0, -1, 0, False, expected_refs={0: (1,)*9 + (3,)})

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

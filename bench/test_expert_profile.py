import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from expert_profile import histogram, positions
from test_codebook import example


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

    def test_target_only_with_and_without_cached_reference(self):
        # Use distinct IDs for the envelope, target prefill and feedback.
        def fixture(icl, cached):
            rows = example()
            header = "248132" if icl else "10"
            rows[2] = f"prompt {header} 248046 198 248045 846 198 100"
            rows[3] = f"schedule 1 reused {6 if cached else 0} prefix_s 0"
            if icl:
                rows.insert(4, "ref 0 33 3 4 5 6 7 8 9 10 11")
            records = []
            for t in range(6 if cached else 0, 8):
                first = 0 if t < 6 else 8 if t == 6 else 16
                for i in range(40):
                    records.append(f"layer_bits {t} {i} 123 456")
                    records.append(f"route {t} {i}" + "".join(
                        f" {j} 0.125" for j in range(first, first+8)))
            return records + [r for r in rows if not r.startswith(("layer_bits ", "route "))]

        with TemporaryDirectory() as temp:
            paths = []
            for icl in (False, True):
                for cached in (False, True):
                    path = Path(temp) / f"{icl}-{cached}"
                    path.write_text("\n".join(fixture(icl, cached)))
                    paths.append(path)
            for row in histogram(paths):
                self.assertEqual(row, [0]*16 + [4]*8 + [0]*232)
            for row in histogram(paths, 2, prefill_weight=3):
                self.assertEqual(row, [0]*8 + [12]*8 + [2]*8 + [0]*232)
            for weight in (-1, 1.5, 2**31):
                with self.assertRaises(ValueError):
                    histogram(paths, prefill_weight=weight)

"""Codebook comparisons must distinguish sampled decisions from forced feedback."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from trials import score


class Comparisons(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        meta = dict(seed=17, prompt=1, frames=1, finish="eos", limit=3, temperature=.7, top_k=30, top_p=.7)
        (self.root / "complete.json").write_text(json.dumps(meta))
        np.savez(self.root / "sequence.npz", frames=[[1]+[0]*10, [248099]+list(range(10))])
        self.out = self.root / "0-1"
        self.out.with_suffix(".mode").write_text("free 0 4 0 17 3 1")
        self.out.with_suffix(".pcm").write_bytes(bytes(4096))

    def check(self, codes, free):
        self.out.with_suffix(".choices").write_text(" ".join(map(str, codes)))
        return score(self.root, self.out, free)

    def test_eos(self):
        self.assertTrue(self.check([*range(10), -1], True)["exact"])
        with self.assertRaises(ValueError):
            self.check([*range(10), 3], True)
        with self.assertRaises(ValueError):
            self.check(range(10), True)

    def test_provenance(self):
        for row in ("forced 1 4 0 17 3 1", "free 2 4 0 17 3 1", "free 0 4 0 18 3 1",
                    "free 0 4 0 17 3 2", "free 0 4 11 17 3 1", "free 0 4 0 17 4 1"):
            with self.subTest(row=row), self.assertRaises(ValueError):
                self.out.with_suffix(".mode").write_text(row)
                self.check([*range(10), -1], True)
        self.out.with_suffix(".mode").write_text("forced 3 0 0 17 3 1")
        self.out.with_suffix(".trace").write_text("lab feedback=free route=native")
        with self.assertRaisesRegex(ValueError, "trace mode"):
            self.check([*range(10), -1], False)

    def test_partial_capture(self):
        self.out.with_suffix(".f32").write_bytes(bytes(4 * (40961 + 4096)))
        with self.assertRaisesRegex(ValueError, "raw logits"):
            self.check([*range(10), -1], True)

    def test_forced(self):
        self.out.with_suffix(".mode").write_text("forced 3 0 0 17 3 1")
        result = self.check([0, 1, 2, 9, *range(4, 10), 8], False)
        self.assertEqual(result["first"], [0, 3, 3, 9])
        self.assertEqual(result["different"], [1, 0, 0, 1]+[0]*6)
        self.assertNotIn("exact", result)

    def test_truncated(self):
        actual = self.check([0, 1, 2, 9, *range(4, 10), -1], True)
        self.assertFalse(actual["exact"])
        self.out.with_suffix(".pcm").write_bytes(bytes(8192))
        longer = self.check([*range(10), *range(10), -1], True)
        self.assertEqual(longer["first"], [1, 0, -1, 0])


if __name__ == "__main__":
    unittest.main()

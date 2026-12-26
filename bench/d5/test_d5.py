"""Run with PYTHONPATH=bench:<upstream src> python bench/d5/test_d5.py."""
import unittest

import numpy as np
import torch

from controls import repack
from metrics import logits, routes
from unpack import signatures


class Diagnostics(unittest.TestCase):
    def test_shift_and_identity(self):
        a = np.array([[1., 2., 6.], [-20., 0., 0.]])
        for b in (a, a+128):
            row = logits(a, b)
            for field in ("kl_nats", "tv", "top1_changed", "delta_entropy", "centered_rms"):
                np.testing.assert_array_equal(row[field], 0)
        with self.assertRaises(ValueError):
            logits(a, a[:1])

    def test_flip(self):
        a = np.log([[.8, .2]])
        row = logits(a, a[:, ::-1])
        np.testing.assert_allclose(row["tv"], .6)
        np.testing.assert_allclose(row["kl_nats"], .6*np.log(4))
        self.assertTrue(row["top1_changed"][0])

    def test_route_gap_and_overlap(self):
        x = np.arange(256, dtype=np.float32)[None, ::-1]
        rng = np.random.default_rng(17)
        rng.shuffle(x[0])
        ids = np.argsort(-x, axis=1)
        a = dict(router=x, ids=ids[:, :8], hidden=x)
        b = dict(a, ids=ids[:, 1:9])
        result = routes(a, b)
        self.assertEqual(result["gap_8_9"][0], 1)
        self.assertEqual(result["overlap"][0], .875)

    def test_group_rounding(self):
        # Both values are exactly representable in FP16. Do not replace
        # numerator / peak by numerator * reciprocal(peak) in this oracle.
        x = torch.zeros(2, 128)
        x[0, :3] = torch.tensor([.42578125, .212890625, -.212890625])
        y = repack(x)
        self.assertEqual(round(y[0, 1].item()*127/x[0, 0].item()), 64)
        self.assertEqual(y[0, 1], -y[0, 2])
        self.assertFalse(y[1].any())

    def test_signature_bits(self):
        x = np.array([[0., 1.], [-0., 1.]], dtype="f4")
        self.assertNotEqual(*signatures(x))


if __name__ == "__main__":
    unittest.main()

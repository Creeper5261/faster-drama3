import unittest

import numpy as np

from route_cost import delta, fit
from route_data import calibration


class CPUReadTest(unittest.TestCase):
    def test_hot_pool_cannot_see_late_rows(self):
        x = np.tile(np.arange(8, dtype=np.uint8), (80, 40, 1))
        a = calibration(x, 11)
        x[71:, :, :] += 12
        self.assertTrue(np.array_equal(a, calibration(x, 11)))
        self.assertTrue(a[:, :8].all())
        self.assertEqual(int(a.sum()), 440)

    def test_no_credit_for_common_read_side_effect(self):
        cold = np.full((3, 40), 4)
        hits = np.zeros((3, 40, 1))
        model = np.full((3, 40), [[170], [40], [5]])
        micro = dict(wrong=-10, read=60, hit=15)
        cost = np.array([[1], [2]])
        self.assertTrue(np.allclose(delta(cold, hits, 2, model, micro, cost, 0), 2))
        self.assertTrue(np.allclose(delta(cold, hits+2, 2, model, micro, cost, .1), -22))
        with self.assertRaises(ValueError):
            delta(cold, hits+3, 2, model, micro, cost, 0)
        model[2] = 175
        self.assertTrue(np.allclose(delta(cold, hits+2, 2, model, micro, cost, 0), 2))

    def test_join_is_exposed_tail_only(self):
        x = np.tile(np.arange(8, dtype=np.uint8), (4, 40, 1))
        hot = np.zeros((40, 256), np.uint8)
        hot[:, :4] = 1
        timing = dict(rows=4, hot_hits=16, router_ready_ms=np.ones(40),
                      host_ms=np.full(40, .8), join_ms=np.full(40, .08))
        dense, per, gpu = fit(timing, x, hot)
        self.assertTrue(np.allclose(dense, 250))
        self.assertTrue(np.allclose(per, 50))
        self.assertTrue(np.allclose(gpu, 220))
        with self.assertRaises(ValueError):
            fit(timing, x, np.ones_like(hot))


if __name__ == "__main__":
    unittest.main()

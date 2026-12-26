import tempfile
import unittest
from pathlib import Path

import numpy as np

from route_verify import crossover, opportunity


class OpportunityTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.target = np.tile(np.arange(8, dtype=np.uint8), (160, 1))
        self.offline = np.zeros((160, 30), np.uint8)
        self.offline[:, :4] = [8, 9, 4, 5]
        self.offline[:, 16:20] = [7, 10, 3, 11]
        self.picks = self.offline[:, 16:20].copy()
        self.tx = np.tile(np.array([216, 11, 0, 0, 4, 1], "<u2"), (160, 1))

    def check(self, spec, trace=False):
        self.tx.tofile(self.path/"traffic.u16")
        return opportunity(self.path, spec, self.picks, self.target, self.offline, trace)

    def test_measure_only_work_performed(self):
        hits, reads, useful, info = self.check("clip4")
        self.assertEqual((hits, reads, useful), (320, 320, 160))
        self.assertEqual(info, dict(stripes=227*160, hit_stripes=216*160, withdrawn=160, lanes=640))
        for row in ([217, 0, 0, 0, 4, 1], [1, 2, 0, 0, 4, 0],
                    [1, 1, 0, 0, 4, 0], [0, 0, 0, 0, 4, 5]):
            self.tx[0] = row
            with self.assertRaisesRegex(ValueError, "stripe"):
                self.check("clip4")

    def test_empty_and_static(self):
        with self.assertRaisesRegex(ValueError, "stripe"):
            self.check("empty4")
        self.tx[:, :4] = 0
        self.assertEqual(self.check("empty4")[1:3], (0, 0))
        with self.assertRaisesRegex(ValueError, "candidate"):
            self.check("static4")
        self.picks[:] = self.offline[:, :4]
        self.check("static4")

    def test_matched_controls(self):
        self.check("half4")
        self.tx[0, 1:3] = [72, 1]
        with self.assertRaisesRegex(ValueError, "half budget"):
            self.check("half4")
        with self.assertRaisesRegex(ValueError, "drain"):
            self.check("drain4")
        self.tx[:] = [288, 288, 288, 288, 4, 0]
        self.check("drain4")

    def test_four_way_diagnostics(self):
        arm = np.repeat([0, 1, 3, 2], 40)
        self.picks[arm == 2] = self.offline[arm == 2, :4]
        self.tx[arm < 2] = 0
        self.tx[arm == 1, :4] = 288
        detail = np.zeros((160, 8), "<f8")
        detail[:, 0] = arm
        detail.tofile(self.path/"counters.f64")
        np.zeros((160, 2), "<f8").tofile(self.path/"windows.f64")
        self.assertEqual(self.check("race40", True)[1], 320)
        detail[0, 1] = 1
        detail.tofile(self.path/"counters.f64")
        with self.assertRaisesRegex(ValueError, "timer"):
            self.check("race40", True)


class CrossoverTest(unittest.TestCase):
    def test_frame_pairing_and_previous_arm(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            n = 34
            frames = np.arange(n)
            for j in range(4):
                folder = root/f"r0-q0-cross{j}"
                folder.mkdir()
                x = np.zeros((n, 40, 8), "<f8")
                # Equivalent to triangular offsets, written independently.
                x[:, :, 0] = (np.resize([0, 1, 3, 2, 2, 3, 1, 0], n)[:, None]+j) % 4
                x[:, :, 2] = np.cumsum((x[:, :, 0]+1)/1000, axis=0)
                x[:, :, 1] = 99
                x.tofile(folder/"counters.f64")
                np.zeros((n, 40, 12), np.uint8).tofile(folder/"rows.bin")
            result = crossover(root, "example", 0)
            self.assertEqual(result["frames"], n-17)
            self.assertTrue((np.array(result["transitions"]) == 4).all())
            self.assertAlmostEqual(result["arms"]["markov"]["layer"], 4)
            self.assertAlmostEqual(result["arms"]["static"]["layer"], 2)
            # Covering all arms at the same frame is insufficient if they
            # always follow the same predecessor.
            for j in range(4):
                x[:, :, 0] = (frames[:, None]+j) % 4
                x.tofile(root/f"r0-q0-cross{j}"/"counters.f64")
            with self.assertRaisesRegex(ValueError, "preceding"):
                crossover(root, "example", 0)


if __name__ == "__main__":
    unittest.main()

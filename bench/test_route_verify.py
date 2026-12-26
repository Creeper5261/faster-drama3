import tempfile
import unittest
from pathlib import Path

import numpy as np

from route_verify import crossover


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

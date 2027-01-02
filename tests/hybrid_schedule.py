"""Model-free checks for the opt-in schedule calibration gate."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import tune_hybrid as tune


class Schedule(unittest.TestCase):
    def test_candidate(self):
        for bad in ("0,18,1,1,1,1", "8,9,-1,0,1,0", "8,9,0,0,0,2", "name=1"):
            with self.assertRaises(argparse.ArgumentTypeError):
                tune.candidate(bad)
        self.assertEqual(tune.candidate("12,18,0,1,0,0")["FD3_SPINS"], "0")

    def test_reversed_validation(self):
        candidate = tune.candidate("10,16,4096,0,1,0")
        args = SimpleNamespace(candidate=[candidate], sessions=1, vram="6G")
        baseline = dict(throughput=2, first_p95=200, stalls=0, slots=41)
        faster = dict(baseline, throughput=2.1)
        def run(second, digest="same"):
            with patch.object(tune, "trial", side_effect=[
                (baseline,"same"), (faster,"same"), (second,digest), (baseline,"same")
            ]) as trial:
                result = tune.calibrate(args, Path("."))
                self.assertEqual([c.args[1] for c in trial.call_args_list], [{},candidate,candidate,{}])
                return result["recommended_environment"]
        self.assertEqual(run(faster), candidate)
        for regression in (baseline, dict(faster, first_p95=201), dict(faster, stalls=1)):
            self.assertEqual(run(regression), {})
        with self.assertRaises(RuntimeError):
            run(faster, "changed")
        with self.assertRaises(RuntimeError):
            run(dict(faster, slots=40))


if __name__ == "__main__":
    unittest.main()

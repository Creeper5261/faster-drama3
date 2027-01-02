"""Model-free checks for hardware profiles, measurement and validation."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from faster_drama3 import _autotune as t


class Calibration(unittest.TestCase):
    def test_grid(self):
        for n in range(1, 257):
            self.assertTrue(all(1 <= x <= n for x in t.grid(n)))
            self.assertIn(n, t.grid(n))
            self.assertIn(min(12, n), t.grid(n))

    def test_gate(self):
        base = dict(pcm=["abc"], throughput=2, first_ms=150, p99_ms=180, deficit_ms=0, finish=["EOS"])
        faster = dict(base, throughput=2.1)
        self.assertTrue(t.wins(base, faster))
        for key, value in dict(pcm=["xyz"], throughput=2, first_ms=151, p99_ms=181,
                               deficit_ms=1, finish=["LIMIT"]).items():
            self.assertFalse(t.wins(base, dict(faster, **{key: value})))

    def test_profile(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"FD3_TUNE_DIR":tmp}):
            for k in t.OVERRIDES:
                os.environ.pop("FD3_"+k, None)
            path = Path(tmp)/"local.json"
            cfg = (8, 12, 4096, 0, 0, 1, 0)
            with patch.object(t, "identity", return_value=({"slots":41}, path)):
                path.write_text("{")
                self.assertIsNone(t.profile(None))
                for hardware, selected in [({"slots":38},cfg), ({"slots":41},[0]*7)]:
                    t.save(path, dict(hardware=hardware, selected=selected))
                    self.assertIsNone(t.profile(None))
                t.save(path, dict(hardware={"slots":41}, selected=cfg, policy=1024))
                self.assertEqual(t.profile(None), (cfg, 1024))
                os.environ["FD3_SPINS"] = "0"
                self.assertIsNone(t.profile(None))

    def test_capture_after_configuration(self):
        def speak(text, receive, **kwargs):
            receive(b"\0"*2048)
            return SimpleNamespace(name="EOS")
        lane = SimpleNamespace(speak=speak)
        with patch.object(t, "configure") as call, ThreadPoolExecutor(2) as workers:
            r = t.measure([lane,lane],t.DEFAULT,"hello",32,workers,capture=True)
            self.assertEqual([c.args[2:] for c in call.call_args_list], [(),(1,),(),(1,)])
            self.assertEqual(r["pcm"][0], r["pcm"][1])
            self.assertEqual(r["deficit_ms"],0)

    def test_replay_peak_between_grid_points(self):
        def replay(lane, cfg, op):
            self.assertEqual(op, 2)
            return abs(cfg[0]-9)+lane
        with patch.object(t, "configure", replay), patch.object(os,"cpu_count",return_value=20), \
                ThreadPoolExecutor(2) as workers:
            rows = []
            best = t.shortlist([1,2],False,rows,workers)[0]
            self.assertEqual(best[0],9)
            self.assertEqual(min(r[1] for r in rows),2)


if __name__ == "__main__":
    unittest.main()

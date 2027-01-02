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
        self.assertTrue(t.decision([base]*3, [faster]*2)["accept"])
        for key, value in dict(pcm=["xyz"], throughput=2, first_ms=151, p99_ms=181,
                               deficit_ms=1, finish=["LIMIT"]).items():
            self.assertFalse(t.decision([base]*3, [faster,dict(faster, **{key: value})])["accept"])

    def test_noise_from_controls_only(self):
        base = dict(pcm=["a"], finish=["EOS"], deficit_ms=0, p99_ms=100,
                    throughput=2, first_ms=150)
        control = [dict(base, first_ms=x) for x in (145,150,155)]
        candidate = dict(base, first_ms=154, throughput=2.1)
        self.assertTrue(t.decision(control,[candidate]*2)["accept"])
        self.assertFalse(t.decision([base]*3,[candidate]*2)["accept"])
        self.assertFalse(t.decision(control,[candidate,dict(candidate,first_ms=200)])["accept"])
        noisy = [dict(base,throughput=x) for x in (1.8,2,2.2)]
        self.assertFalse(t.decision(noisy,[dict(base, throughput=2.1)]*2)["accept"])

    def test_gpu_search(self):
        for gpu in (lambda cap:cap, lambda cap:0):
            cap, rows = t.search_caps(lambda x:dict(host_ms=8-x+.1, gpu_ms=gpu(x),
                                                     throughput=10-abs(x-5)))
            self.assertEqual(cap,5)
            self.assertTrue({0,8}.issubset(rows))

    def test_monitor_reverts_failed_probe(self):
        cfg = t.change(t.DEFAULT,0,9)
        monitor = t.LoadMonitor(cfg)
        for x in (2,2.1,1.9,2,0.1,2):
            monitor.observe(x)
        self.assertIsNone(monitor.pending)
        for x in (1,1.1,1):
            monitor.observe(x)
        self.assertEqual(monitor.pending,t.DEFAULT)
        with patch.object(t, "_configure") as apply:
            monitor.start(None,None,None)
            apply.assert_called_once_with(None,None,t.DEFAULT)
        for x in (0.8,0.8,0.9):
            monitor.observe(x)
        self.assertEqual(monitor.pending,cfg)

    def test_monitor_retries_after_recovery(self):
        cfg = t.change(t.DEFAULT,0,9)
        monitor = t.LoadMonitor(cfg)
        def window(rate):
            for _ in range(3):
                monitor.observe(rate)
        window(2)
        window(1)
        with patch.object(t, "_configure"):
            monitor.start(None,None,None)
            window(1.5)
            self.assertEqual(monitor.current, t.DEFAULT)
            self.assertIsNone(monitor.pending)
            window(2)
            self.assertEqual(monitor.pending, cfg)
            monitor.start(None,None,None)
            window(2.1)
            self.assertEqual(monitor.current,cfg)
            self.assertIsNone(monitor.pending)

    def test_monitor_excludes_caller_latency(self):
        monitor = t.LoadMonitor(t.DEFAULT)
        sink = monitor.start(None,None,lambda data:False)
        with patch.object(t.time,"perf_counter",side_effect=[1,10,12,100]):
            self.assertFalse(sink(b"x"))
            self.assertFalse(sink(b"ab"))
        self.assertEqual((monitor.elapsed,monitor.size),(2,2))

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

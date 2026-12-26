from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

try:
    import scipy
    from oracle_trace import load
except ModuleNotFoundError as exc:
    if exc.name not in ("numpy", "scipy"):
        raise
    raise unittest.SkipTest("Install the bench extra for offline oracle tests") from exc


def example():
    lines = ["cuda cpu_layers=40 slots=1 compact=1", "request 17 64", "prompt 0 1", "schedule 127 reused 1",
             "prefill 2 2048 0.2"]
    for layer in range(40):
        lines += [f"expert layer={layer} slots=1 hot_ids=0",
                  f"timing phase=decode layer={layer} rows=5 hot_hits=5"]
        for t in range(2, 7):
            lines.append(f"route {t} {layer} " + " ".join(f"{k} 0.125" for k in range(8)))
    for f in range(5):
        if f >= 3:
            lines.append(f"pipeline {f} c01_s=0.002 tail_wait_s=0")
        lines += [f"step_s {f} 0.02 0.007", f"frame {f}", "dac_s 0.003", f"pcm 2048 0.{3+f}"]
    return "\n".join(lines + ["finish eos"])


class TraceTests(unittest.TestCase):
    def test_eos_and_local_ids(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "sample.trace"
            path.write_text(example())
            t = load(path)
            self.assertEqual(t.routes.shape, (5, 40, 8))
            self.assertEqual(t.routes[0, 1, 0], 256)
            self.assertEqual(t.hits.sum(), 200)
            for before, after in [("finish eos", "finish length"), ("route 4 1 ", "route 4 0 "),
                                  ("hot_hits=5", "hot_hits=4"), ("pcm 2048", "pcm 512")]:
                path.write_text(example().replace(before, after, 1))
                with self.assertRaises(ValueError):
                    load(path)


class SchedulerTests(unittest.TestCase):
    def setUp(self):
        from oracle_model import Cost
        import numpy as np
        self.cost = Cost(np.full(40, .30), .045, .008, 2.5, 4., np.arange(9)+2.)

    def test_lp_relaxes_cache_and_integer_l2_decisions(self):
        import numpy as np
        from oracle_model import envelope, reuse_limit
        from oracle_schedule import select
        routes = np.arange(320).reshape(1, 40, 8) + 248*np.arange(40)[None, :, None]
        routes = np.repeat(routes, 3, axis=0)
        routes[1] += 8
        # A gap of 80 layer ticks cannot fit into one slot 320 times.
        self.assertEqual(reuse_limit(routes, 1), 2)
        self.assertEqual(reuse_limit(routes, 0), 0)
        static = envelope(self.cost, routes, 80, static=True)
        dynamic = envelope(self.cost, routes, 80)
        self.assertLessEqual(dynamic["ms_floor"], static["ms_floor"]+1e-6)
        table, mask = self.cost.table("runtime")
        self.assertTrue(mask[0, 4])
        self.assertFalse(mask[0, 5])
        greedy = select(routes, table, 80)
        ms = table[np.arange(40), greedy[routes].sum(axis=2)].sum()/3+self.cost.c01
        self.assertLessEqual(static["ms_floor"], ms+1e-6)

    def test_eviction_after_last_use(self):
        import numpy as np
        from oracle_schedule import transfers
        old = np.array([True, True, False, False])
        routes = np.array([[[0, 1]]]*2 + [[[1, 3]]]*3 + [[[2, 3]]]*2)
        hits, changes = transfers(routes, [(0, old), (5, ~old)], 2, 1)
        self.assertEqual(changes[3], [(0, 2, 5)])
        self.assertEqual(changes[5], [(1, 3, 5)])
        self.assertEqual(hits.ravel().tolist(), [2, 2, 1, 1, 1, 2, 2])
        with self.assertRaises(ValueError):
            transfers(routes, [(0, old)], 1, 0)

    def test_serial_start_and_early_drain(self):
        from oracle_schedule import replay
        with TemporaryDirectory() as d:
            path = Path(d) / "t.trace"
            path.write_text(example())
            t = load(path)
            # Five emitted frames, one BB row after each, four inter-frame
            # C0/C1 calls, two serialized tails and four synchronous DACs.
            res = replay(t, self.cost, [(0, t.resident)], details=True)
            self.assertAlmostEqual(res["ms"]*4, 5*res["backbone_ms_frame"]+4*2.5+2*4+4*3)
            self.assertEqual(res["transfers"], 0)
            self.assertEqual(res["events"][0], (2048, 0.))

    def test_coincident_hits_can_beat_an_empty_greedy_layout(self):
        import numpy as np
        from oracle_schedule import groups, select
        routes = np.arange(8)[None, None, :]+256*np.arange(40)[None, :, None]
        table = np.ones((40, 9))
        table[:, 0] = 0
        table[2, 2] = -3
        table[3, 2] = -1
        self.assertFalse(select(routes, table, 2).any())
        mask = groups(routes, table, 2)
        self.assertEqual(np.flatnonzero(mask).tolist(), [512, 513])
        self.assertEqual(groups(routes, table, 3, mask, 2.).sum(), 2)
        self.assertFalse(groups(routes, table, 0).any())

    def test_fragmentation_does_not_create_service(self):
        from oracle_schedule import replay
        with TemporaryDirectory() as d:
            path = Path(d) / "t.trace"
            path.write_text(example())
            t = load(path)
            a, b = (replay(t, self.cost, [(0, t.resident)], quantum_ms=q)
                    for q in (0, .25))
            self.assertLess(b["gpu_slack_ms_frame"], a["gpu_slack_ms_frame"])
            self.assertGreaterEqual(b["ms"], a["ms"])

    def test_fixed_placement_bound_and_caps(self):
        import numpy as np
        from dispatch_bound import bound
        from oracle_schedule import replay
        empty = np.zeros((3, 40), dtype=int)
        a = bound(self.cost, empty, 4., True)
        self.assertEqual(a["shifted_per_frame"], 0.)
        hits = empty+7
        b = bound(self.cost, hits, 4., False)
        c = bound(self.cost, hits, 4., True)
        self.assertLessEqual(c["ms"], b["ms"]+1e-8)
        self.assertTrue(all(g <= h for layer, h, g, read, n in c["choices"]))
        with TemporaryDirectory() as d:
            path = Path(d) / "t.trace"
            path.write_text(example())
            t = load(path)
            cold = replay(t, self.cost, [(0, t.resident)], gpu_cap=np.zeros(5, dtype=int))
            self.assertEqual(cold["hit_rate"], 0.)
            self.assertEqual(cold["transfers"], 0)
            with self.assertRaises(ValueError):
                replay(t, self.cost, [(0, t.resident)], gpu_cap=np.array([9]*5))

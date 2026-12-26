"""Regression checks for the offline benchmark readers and route replay."""

from pathlib import Path
import tempfile
import unittest

from replay_hotset import replay
from stream_metrics import FRAME, MS, measure, overlap, percentile, read_events, summarize


class BenchmarkTests(unittest.TestCase):
    def test_readers_agree(self):
        with tempfile.TemporaryDirectory() as root:
            events = []
            for name, data in (
                ("inline", "RESULT 1 6144 121 2048 10 4096 120"),
                ("separate", "PACKET 2048 10\nPACKET 4096 120\nRESULT 1 6144 121"),
                ("api.json", '[{"n":3,"wall":121,"marks":[[1,10],[2,120]]}]'),
            ):
                path = Path(root) / name
                path.write_text(data)
                events.append(list(read_events(path)))
            self.assertEqual(events[0], events[1])
            self.assertEqual(events[0], events[2])

    def test_exclude_calibration_and_weight_by_delivered_frames(self):
        cold = measure(2 * FRAME, 3000, [(FRAME, 1000), (FRAME, 2900)])
        short = measure(3 * FRAME, 130, [(2 * FRAME, 10), (FRAME, 120)])
        long = measure(4 * FRAME, 90, [(FRAME, 15), (3 * FRAME, 85)])
        result = summarize([cold] + [short, long] * 3)
        self.assertEqual(result["ms_per_frame"], 45)
        self.assertAlmostEqual(result["whole_x"], 7 * MS / 220)
        self.assertAlmostEqual(result["buffer_ms"], max(110 - 2 * MS, 70 - MS))

    def test_overlap_and_tail(self):
        a = [(FRAME, 0), (FRAME, 21), (2*FRAME, 45), (FRAME, 55)]
        b = [(FRAME, 20), (2*FRAME, 44), (FRAME, 57)]
        stats = overlap(a, b)
        self.assertEqual(stats["overlap_ms"], 35)
        self.assertEqual(stats["rates"], [4*MS/35, 2*MS/35])
        self.assertEqual(percentile([2, 1, 7, 4], 95), 7)
        self.assertEqual(percentile(range(1, 101), 95), 95)
        with self.assertRaises(ValueError):
            overlap(a, [(FRAME, 55), (FRAME, 56)])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            summarize([])
        for packets in [[(FRAME, 5)], [(FRAME, 10), (FRAME, 9)], [(FRAME, 3), (FRAME, 12)]]:
            with self.assertRaises(ValueError):
                measure(2 * FRAME, 11, packets)

    def test_refresh_after_observation_only(self):
        initial = {0: {9}, 1: set()}
        frame = {0: set(range(8)), 1: set(range(8))}
        run = replay(initial, [[frame, frame]], 1, 1)
        self.assertEqual(run["hits"], 1)
        self.assertEqual(run["swaps"], 1)
        self.assertEqual(run["total"], 32)
        self.assertEqual(initial[0], {9})


if __name__ == "__main__":
    unittest.main()

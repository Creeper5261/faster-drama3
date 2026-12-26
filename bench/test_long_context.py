import unittest

from long_context import summarize
from stream_metrics import FRAME, MS


class Windows(unittest.TestCase):
    def test_real_packet_boundaries(self):
        count, events = 0, []
        for n in [1] + [8]*60 + [3]:
            count += n
            events.append((n*FRAME, count*MS/2))
        r = summarize(events, events[-1][1])
        self.assertEqual(r["first10"]["begin"], 1)
        self.assertEqual(r["last10"]["end"], count)
        self.assertAlmostEqual(r["worst10"]["ms_per_frame"], MS/2)
        self.assertAlmostEqual(r["steady_x"], 2)
        self.assertEqual(r["stall_ms"], 0)

    def test_stall_after_first(self):
        r = summarize([(FRAME, 50), (FRAME, 50+MS+300)], 500)
        self.assertAlmostEqual(r["stall_ms"], 100)
        self.assertNotIn("first10", r)
        self.assertTrue(summarize([(FRAME, 2)], 4)["insufficient_packets"])
        with self.assertRaises(ValueError):
            summarize([], 0)

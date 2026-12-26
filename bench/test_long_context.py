import unittest

from long_context import board_stats, playable, signal_check, summarize
from stream_metrics import FRAME, MS


class Windows(unittest.TestCase):
    def test_auto_has_no_requested_ceiling(self):
        self.assertIsNone(board_stats(0, 6, [6, 4102, 7], 0)["within_budget"])
        self.assertTrue(board_stats(0, 6, [6, 4102, 7], 4096)["within_budget"])
        self.assertFalse(board_stats(0, 6, [6, 4103, 7], 4096)["within_budget"])
        with self.assertRaises(RuntimeError):
            board_stats(0, 6, [6], 0)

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

    def test_limit_and_quiet_tail_are_ineligible(self):
        voiced = b"\xff\x3f"*FRAME
        silence = b"\x00\x00"*FRAME
        self.assertFalse(signal_check(voiced, "LIMIT")["eligible"])
        self.assertFalse(signal_check(silence, "EOS")["eligible"])
        self.assertFalse(signal_check(voiced+silence*44, "EOS")["eligible"])
        self.assertTrue(signal_check(voiced+silence*3, "EOS")["eligible"])

    def test_interior_silence_and_playback_deadline(self):
        voiced = b"\xff\x3f"*FRAME
        silence = b"\x00\x00"*FRAME
        check = signal_check(voiced+silence*44+voiced, "EOS")
        self.assertEqual(check["quiet_tail_s"], 0)
        self.assertAlmostEqual(check["quiet_begin_s"], MS/1000)
        self.assertAlmostEqual(check["longest_quiet_s"], 44*MS/1000)
        self.assertFalse(check["eligible"])
        r = dict(metrics={"stall_ms": .1}, signal=signal_check(voiced, "EOS"))
        self.assertFalse(playable(r))
        r["metrics"]["stall_ms"] = 0
        self.assertTrue(playable(r))

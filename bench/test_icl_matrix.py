import unittest

try:
    from .icl_matrix import FRAME, MS, schedule, score, summarize
except ImportError:
    from icl_matrix import FRAME, MS, schedule, score, summarize


def event(first=20., frames=5):
    return FRAME * frames, first + 90., [(FRAME, first), (FRAME * (frames-1), first + 80.)]


class ICLMatrixTest(unittest.TestCase):
    def test_isolation(self):
        requests = schedule("warm", ["a", "b", "c"], True)
        self.assertEqual([r.source for r in requests],
                         ["none", "none", "wav", "none", "none", "codes", "codes", "codes"])
        self.assertEqual([r.text for r in requests if r.source == "codes"], ["c", "b", "a"])
        self.assertEqual(requests[2].text, requests[5].text)
        for values in (["a"], ["a", "a "], ["a", "warm"], ["a", " "]):
            with self.assertRaises(ValueError):
                schedule("warm", values)

    def test_weighted_rates_and_caps(self):
        plan = schedule("warm", ["a", "b", "c"])
        events = [event(first=10000.)] + [event()] * (len(plan)-2) + [event(60., 9)]
        rows = score(plan, events, 9)
        stats = summarize(rows)
        self.assertEqual(stats["plain"]["count"], 3)
        self.assertEqual(stats["switch"]["limit"], 1)
        self.assertEqual(stats["switch"]["first_ms"], 40.)
        self.assertAlmostEqual(stats["switch"]["whole_x"], 14 * MS / 260)
        self.assertEqual(stats["plain"]["stalls_200"], 0)

    def test_bad_stream(self):
        plan = schedule("warm", ["a", "b"])
        for events in ([event()] * (len(plan) - 1), [event()] * (len(plan) + 1),
                       [event(frames=11)] * len(plan),
                       [(3*FRAME, 10., [(2*FRAME, 1.), (FRAME, 9.)])] * len(plan)):
            with self.assertRaises(ValueError):
                score(plan, events, 10)


if __name__ == "__main__":
    unittest.main()

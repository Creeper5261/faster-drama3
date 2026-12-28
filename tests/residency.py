"""Race and error paths for model-scoped CUDA residency."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import threading
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from faster_drama3 import Busy, Placement, Pool


class Lane:
    reusable = True
    placement = Placement(512, 1, 4096, True, 8, 127, 7168, 3840)

    def close(self):
        self.reusable = False

    def _reset_conditioning(self):
        pass


class Residency(unittest.TestCase):
    def managed(self, count=1, delay=None, create=None):
        def factory():
            return [Lane() for _ in range(count)]
        pool = Pool(factory(), 3)
        pool._manage(None, create or factory, delay)
        self.addCleanup(pool.close)
        return pool

    def test_release_last_lease(self):
        pool = self.managed(2, 0)
        with pool.reserve() as outer:
            with pool.reserve() as inner:
                self.assertFalse(pool.suspend())
            self.assertTrue(inner.reusable)
            self.assertFalse(pool.suspend())
        self.assertFalse(outer.reusable or inner.reusable)
        self.assertFalse(pool.suspend())
        with pool.reserve() as new:
            self.assertTrue(new.reusable)
            self.assertIsNot(new, outer)
        state = pool.state()["residency"]
        self.assertEqual((state["phase"], state["releases"], state["restores"]),
                         ("suspended", 2, 1))

    def test_retired_lanes_are_recreated_only_when_idle(self):
        pool = self.managed(2)
        with pool.reserve() as live:
            with pool.reserve() as failed:
                failed.reusable = False
            self.assertTrue(live.reusable)
            self.assertEqual(pool.state()["retired"], 1)
        self.assertFalse(live.reusable)
        self.assertEqual(pool.state()["residency"]["phase"], "suspended")
        with pool.reserve() as one, pool.reserve() as two:
            self.assertTrue(one.reusable and two.reusable)
            one.reusable = two.reusable = False
        self.assertEqual(pool.state()["retired"], 0)
        with pool.reserve() as lane:
            self.assertTrue(lane.reusable)

    def test_failed_restore_is_retryable(self):
        attempts = iter([None, [Lane()]])

        def create():
            lanes = next(attempts)
            if lanes is None:
                raise RuntimeError("budget")
            return lanes

        pool = self.managed(create=create)
        self.assertTrue(pool.suspend())
        with self.assertRaises(RuntimeError), pool.reserve(client_id="failed"):
            self.fail()
        self.assertFalse(pool._clients)
        self.assertEqual(pool.state()["active"], 0)
        self.assertEqual(pool.state()["residency"]["phase"], "suspended")
        with pool.reserve() as lane:
            self.assertTrue(lane.reusable)
        pool.close()
        self.assertFalse(lane.reusable)
        self.assertFalse(pool.suspend())

    def test_last_waiter_leaves_after_lane_return(self):
        for reason in ("disconnect", "deadline", "admit"):
            with self.subTest(reason=reason):
                pool = self.managed(delay=0)
                queued = threading.Event()

                def cancelled():
                    if pool._waiting:
                        queued.set()
                    return reason == "disconnect" and not pool._active

                def clock():
                    # Expire the ticket exactly when the lease count reaches zero.
                    return float(reason == "deadline" and bool(pool._waiting) and not pool._active)

                def wait_for_lane():
                    with pool.reserve(0.5, cancelled) as next_lane:
                        return next_lane

                with patch("faster_drama3.pool.monotonic", clock), ThreadPoolExecutor(1) as worker:
                    with pool.reserve() as lane:
                        request = worker.submit(wait_for_lane)
                        self.assertTrue(queued.wait(2))
                    if reason == "admit":
                        self.assertIs(request.result(timeout=2), lane)
                    else:
                        expected = Busy if reason == "deadline" else ConnectionAbortedError
                        with self.assertRaises(expected):
                            request.result(timeout=2)
                self.assertFalse(lane.reusable)
                state = pool.state()
                self.assertEqual((state["active"], state["waiting"]), (0, 0))
                self.assertEqual(state["residency"]["releases"], 1)

    def test_one_restore_while_waiters_can_leave(self):
        entered, release = threading.Event(), threading.Event()
        attempts = []

        def create():
            attempts.append(True)
            entered.set()
            if not release.wait(2):
                raise AssertionError("Hung restore")
            return [Lane()]

        pool = self.managed(create=create)
        pool.suspend()

        def request():
            with pool.reserve(wait_s=1):
                return True

        with ThreadPoolExecutor(2) as workers:
            one = workers.submit(request)
            self.assertTrue(entered.wait(1))
            self.assertEqual(pool.state()["residency"]["phase"], "restoring")
            with self.assertRaises(Busy), pool.reserve(0.01):
                self.fail()
            self.assertFalse(pool.suspend())
            two = workers.submit(request)
            release.set()
            self.assertTrue(one.result(timeout=2) and two.result(timeout=2))
        self.assertEqual(len(attempts), 1)

    def test_idle_clock_does_not_overlap_borrower(self):
        pool = self.managed(delay=0.03)
        with pool.reserve() as lane:
            time.sleep(0.07)
            self.assertTrue(lane.reusable)
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and lane.reusable:
            time.sleep(0.005)
        self.assertFalse(lane.reusable)
        pool.close()
        self.assertEqual(pool.state()["residency"]["phase"], "closed")


if __name__ == "__main__":
    unittest.main()

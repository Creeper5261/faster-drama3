"""Race and error paths for model-scoped CUDA residency."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from faster_drama3 import Busy, Error, Placement, Pool, cuda_pool


class ForkBudget(unittest.TestCase):
    budget = "insufficient CUDA budget for another session"

    def setUp(self):
        session = patch("faster_drama3.pool.Session")
        self.host = session.start().return_value.__enter__.return_value
        self.addCleanup(session.stop)

    def lane(self, slots=99, estimate=10206):
        lane = MagicMock()
        lane.__enter__.return_value = lane
        lane.prompt_rows.return_value = 10
        lane.speak.side_effect = lambda text, sink, max_frames: sink(bytes(8192))

        def plan(**kwargs):
            lane.placement = Placement(**kwargs, slots=slots, estimated_mib=estimate,
                                       scheduling=127, free_mib=11035)
            return lane.placement

        lane.cuda.side_effect = plan
        lane.fork.side_effect = lambda: self.lane_with_plan(lane.placement)
        return lane

    def test_rebuild_after_late_fork(self):
        first, sibling, retry = self.lane(), self.lane(), self.lane(97, 10071)
        first.fork.side_effect = [sibling, Error(self.budget)]

        def attempts():
            yield first
            sibling.__exit__.assert_called_once()
            first.__exit__.assert_called_once()
            yield retry

        self.host.fork.side_effect = attempts()
        with cuda_pool("model", positions=512, sessions=3, compact_tower=True,
                       vram_mib=10240, expert_profile=iter([7])) as pool:
            self.assertEqual(pool.capacity, 3)
            self.assertEqual(pool.placement, retry.placement)
            self.assertEqual(pool.placement.slots, 97)
            retry.cuda.assert_called_once_with(positions=512, sessions=3,
                                               compact_tower=True, vram_mib=10078)
            for lane in (first, retry):
                lane.rank_experts.assert_called_once_with((7,))
                lane.speak.assert_called_once()

    def lane_with_plan(self, plan):
        lane = self.lane()
        lane.placement = plan
        return lane

    def test_small_bank_and_restore(self):
        first, retry, restored = self.lane(2, 3658), self.lane(1, 3591), self.lane(2, 3658)
        first.fork.side_effect = Error(self.budget)
        self.host.fork.side_effect = [first, retry, restored]
        with cuda_pool("model", positions=512, sessions=2, vram_mib=3700) as pool:
            self.assertEqual(pool.placement.vram_mib, 3657)
            self.assertTrue(pool.suspend())
            with pool.reserve() as lane:
                self.assertEqual(lane.placement.vram_mib, 3700)
                self.assertEqual(pool.placement, lane.placement)

    def test_auto_budget_exhausts_retries(self):
        attempts = [self.lane(99, 10206), self.lane(97, 10071), self.lane(95, 9936)]
        self.host.fork.side_effect = attempts
        for lane in attempts:
            lane.fork.side_effect = Error(self.budget)
        with self.assertRaisesRegex(Error, self.budget), cuda_pool("model", positions=512, sessions=2):
            self.fail()
        self.assertEqual([lane.cuda.call_args.kwargs["vram_mib"] for lane in attempts],
                         [0, 10078, 9943])
        for lane in attempts:
            lane.__exit__.assert_called_once()

    def test_last_slot_without_profile(self):
        first, retry = self.lane(1, 3591), self.lane(0, 3500)
        first.fork.side_effect = Error(self.budget)
        self.host.fork.side_effect = [first, retry]
        with cuda_pool("model", positions=512, sessions=2, vram_mib=3600) as pool:
            self.assertEqual(pool.placement.slots, 0)
            self.assertEqual(pool.placement.vram_mib, 3590)

    def test_no_retry(self):
        for op, slots, message in (("speak", 99, self.budget), ("fork", 99, "different error"),
                                   ("fork", 0, self.budget), ("fork", 1, self.budget)):
            with self.subTest(op=op, slots=slots):
                lane = self.lane(slots)
                getattr(lane, op).side_effect = Error(message)
                self.host.fork.side_effect = [lane]
                with self.assertRaisesRegex(Error, message), cuda_pool(
                        "model", positions=512, sessions=2, expert_profile=[7] if slots == 1 else None):
                    self.fail()
                lane.__exit__.assert_called_once()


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

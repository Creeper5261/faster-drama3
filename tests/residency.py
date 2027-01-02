"""Race and error paths for model-scoped CUDA residency."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from faster_drama3 import Busy, Error, Placement, Pool, Session, cuda_pool
from faster_drama3._native import Pressure


class ForkBudget(unittest.TestCase):
    budget = "insufficient CUDA budget for another session"

    def setUp(self):
        session = patch("faster_drama3.pool.Session")
        self.host = session.start().return_value.__enter__.return_value
        self.addCleanup(session.stop)

    def lane(self, slots=99, estimate=10206):
        lane = MagicMock()
        lane.__enter__.return_value = lane
        lane._lib = object()  # No diagnostic fork on legacy libraries.
        lane._fork_pool.side_effect = lambda: Session._fork_pool(lane)
        lane.prompt_rows.return_value = 10
        lane.speak.side_effect = lambda text, sink, max_frames: sink(bytes(8192))

        def plan(**kwargs):
            lane.placement = Placement(**kwargs, slots=slots, estimated_mib=estimate,
                                       scheduling=127, free_mib=11035)
            return lane.placement

        lane.cuda.side_effect = plan
        lane.fork.side_effect = lambda: self.lane_with_plan(lane.placement)
        return lane

    def test_policy_replan_warms_only_final_lane(self):
        from faster_drama3._autotune import DEFAULT
        probe, final = self.lane(), self.lane()
        for lane in (probe, final):
            lane._lib = MagicMock()
        plan = final.cuda.side_effect
        final.cuda.side_effect = lambda feedback, **kw: plan(**kw)
        self.host.fork.side_effect = [probe, final]
        with patch("faster_drama3._autotune.startup", return_value=(DEFAULT, 32768)):
            with cuda_pool("model", positions=512, sessions=1):
                self.assertEqual(final.cuda.call_args.kwargs["feedback"], 32768)
                probe.speak.assert_not_called()
                self.assertEqual(final.speak.call_count, 2)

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
            event, = pool.placement.fallbacks
            self.assertEqual((event.lane, event.free_mib, event.required_mib), (3, None, None))
            retry.cuda.assert_called_once_with(positions=512, sessions=3,
                                               compact_tower=True, vram_mib=10078)
            for lane in (first, retry):
                lane.rank_experts.assert_called_once_with((7,))
                lane.speak.assert_called_once()

    def lane_with_plan(self, plan):
        lane = self.lane()
        lane.placement = plan
        return lane

    def test_measured_deficit_and_auto_budget(self):
        first, retry = self.lane(), self.lane(96, 10003)
        first._fork_pool.side_effect = [(None, Pressure(16, 514, 590, 10003))]
        self.host.fork.side_effect = [first, retry]
        with cuda_pool("model", positions=512, sessions=2) as pool:
            plan = pool.state()["placement"]
            self.assertEqual((plan["requested_vram_mib"], plan["vram_mib"]), (0, 10003))
            self.assertEqual(plan["fallbacks"][0], dict(
                reason="post_calibration_headroom", lane=2, vram_mib=0,
                slots=99, estimated_mib=10206, free_mib=514, required_mib=590, retry_mib=10003))
            with pool.reserve() as a, pool.reserve() as b:
                self.assertIs(a.placement, b.placement)

    def test_invalid_or_exhausted_native_advice(self):
        for sequence in ([0], [10206], [10320], [10071, 9936, 9801]):
            lanes = []
            for i, cap in enumerate(sequence):
                lane = self.lane(99 - 2*i, 10206 - 135*i)
                lane._fork_pool.side_effect = [(None, Pressure(16, 525, 590, cap))]
                lanes.append(lane)
            self.host.fork.side_effect = lanes
            with self.assertRaisesRegex(Error, "lane 2/2.*525 MiB.*590 MiB"), cuda_pool(
                    "model", positions=512, sessions=2):
                self.fail()
            for lane in lanes:
                lane.__exit__.assert_called_once()

    def test_small_bank_and_restore(self):
        first, retry, restored = self.lane(2, 3658), self.lane(1, 3591), self.lane(2, 3658)
        first.fork.side_effect = Error(self.budget)
        self.host.fork.side_effect = [first, retry, restored]
        with cuda_pool("model", positions=512, sessions=2, vram_mib=3700) as pool:
            self.assertEqual(pool.placement.vram_mib, 3657)
            self.assertTrue(pool.suspend())
            with pool.reserve() as lane:
                self.assertEqual(lane.placement.vram_mib, 3700)
                self.assertEqual(lane.placement.fallbacks, ())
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

    def test_elastic_borrow_and_return(self):
        first, peer = Lane(), Lane()
        first._lib = MagicMock()
        first._lib.fd3_sibling_mib.return_value = 210
        first.fork = MagicMock(side_effect=[peer, Error("insufficient CUDA budget for another session")])
        pool = Pool([first], 2)
        pool._manage(None, lambda: [first], None, elastic=True)
        self.addCleanup(pool.close)
        plan = pool.placement
        self.assertEqual(pool.resize(4), 2)
        self.assertEqual(pool.placement.estimated_mib, plan.estimated_mib + 210)
        with pool.reserve() as a, pool.reserve() as b:
            self.assertIsNot(a, b)
            self.assertEqual(pool.resize(1), 2)
        self.assertEqual(pool.resize(1), 1)
        self.assertIs(pool.placement, plan)
        self.assertFalse(peer.reusable)
        with pool.reserve() as lane:
            self.assertIs(lane, first)

    def test_elastic_refusal_preserves_single_and_retries_next_batch(self):
        first, peer = Lane(), Lane()
        first._lib = MagicMock()
        first._lib.fd3_sibling_mib.return_value = 210
        first.fork = MagicMock(side_effect=[Error("insufficient CUDA budget for another session"), peer])
        pool = Pool([first], 2)
        pool._manage(None, lambda: [first], None, elastic=True)
        self.addCleanup(pool.close)
        plan = pool.placement
        self.assertEqual(pool.resize(2), 1)
        self.assertIs(pool.placement, plan)
        with pool.reserve() as lane:
            self.assertIs(lane, first)
            self.assertEqual(pool.resize(2), 1)
        self.assertEqual(pool.resize(2), 2)
        self.assertEqual(pool.resize(1), 1)
        self.assertIs(pool.placement, plan)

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

    def test_disable_and_rearm_idle_clock(self):
        pool = self.managed()
        with pool.reserve() as lane:
            pool._set_idle_timeout(0.02)
            watcher = pool._idle_watcher
            time.sleep(0.05)
            self.assertTrue(lane.reusable)
        cutoff = pool._last_use
        pool._set_idle_timeout(None)
        self.assertFalse(pool._suspend(cutoff))
        time.sleep(0.05)
        self.assertTrue(lane.reusable)
        pool._set_idle_timeout(0.02)
        self.assertIs(pool._idle_watcher, watcher)
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and pool.state()["residency"]["phase"] != "suspended":
            time.sleep(0.005)
        self.assertFalse(lane.reusable)
        pool._set_idle_timeout(None)
        with pool.reserve() as restored:
            self.assertTrue(restored.reusable)
        self.assertEqual(pool.state()["residency"]["releases"], 1)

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

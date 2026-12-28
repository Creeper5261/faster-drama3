from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import sys
from threading import Event, Thread
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from faster_drama3 import Busy, Finish, Placement, Pool, cuda_pool
from faster_drama3.server import Server

LIBRARY = sys.argv[1]
MODEL = os.environ.get("FD3_TEST_MODEL") if "--cuda" in sys.argv else None


class Source:
    reusable = True
    reference = None

    def _reset_conditioning(self):
        self.reference = None

    def close(self):
        self.reusable = False

    placement = Placement(128, 1, 0, False, 0, 0, 0, 0)

    def prompt_rows(self, text):
        return 32

    def speak(self, text, sink, **opts):
        sink(b"1234")
        sink(b"abcd")
        return Finish.EOS


@contextmanager
def serving(pool):
    with Server(pool) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            thread.join()


def call(port, request=None, **headers):
    client = HTTPConnection("127.0.0.1", port, timeout=20)
    try:
        if request is None:
            client.request("GET", "/health", headers=headers)
        else:
            client.request("POST", "/v1/audio/speech", json.dumps(request),
                           {"Content-Type": "application/json", **headers})
        response = client.getresponse()
        body = response.read()
        if response.getheader("Content-Type") == "application/json":
            body = json.loads(body)
        return response.status, body
    finally:
        client.close()


def wait_count(pool, n):
    until = time.monotonic() + 2
    while pool.state()["waiting"] != n:
        if time.monotonic() > until:
            raise AssertionError("Unexpected queue length")
        time.sleep(0.001)


class Admission(unittest.TestCase):
    def test_listener_covers_admitted_burst(self):
        pool = Pool([Source() for _ in range(8)], 24)
        self.addCleanup(pool.close)
        with Server(pool) as server:
            self.assertGreaterEqual(server.request_queue_size, 36)

    def test_burst_requires_progress_from_every_active_lane(self):
        release, advance = Event(), Event()
        started = [Event(), Event()]

        class Stream(Source):
            def speak(self, text, sink, **opts):
                if text != "last":
                    sink(bytes(88))
                    if text == "0":
                        sink(bytes(2))
                    started[int(text)].set()
                    if text == "1" and advance.wait(3):
                        sink(bytes(2))
                    release.wait(3)
                return Finish.EOS

        with self.assertRaises(ValueError):
            Pool([Stream()], 1, burst_after_ms=1)
        pool = Pool([Stream() for _ in range(3)], 1, burst_after_ms=1)
        with ThreadPoolExecutor(3) as executor:
            try:
                active = [executor.submit(pool.speak, str(i), len) for i in range(2)]
                for event in started:
                    self.assertTrue(event.wait(2))
                self.assertEqual(pool.state()["primed"], 1)
                with self.assertRaises(Busy):
                    pool.speak("last", len)
                with self.assertRaises(ConnectionAbortedError):
                    pool.speak("last", len, wait_s=1, cancelled=lambda: True)
                pending = executor.submit(pool.speak, "last", len, wait_s=2)
                wait_count(pool, 1)
                advance.set()
                self.assertEqual(pending.result(2), Finish.EOS)
                self.assertEqual(pool.state()["primed"], 2)
            finally:
                release.set()
            for job in active:
                self.assertEqual(job.result(), Finish.EOS)
        self.assertEqual(pool.state()["primed"], 0)
        pool.close()

    def test_reference_is_local_to_borrower(self):
        pool = Pool([Source()], 0)
        with pool.reserve() as lane:
            lane.reference = "private"
        with pool.reserve() as lane:
            self.assertIsNone(lane.reference)
        pool.close()

    def test_bounded_fair_admission(self):
        pool = Pool([Source(), Source()], 4)
        self.addCleanup(pool.close)
        order = []

        def take(client):
            with pool.reserve(5, client_id=client):
                order.append(client)

        with ThreadPoolExecutor(4) as threads, pool.reserve(client_id="batch"):
            with pool.reserve():
                jobs = []
                for i, client in enumerate(("batch", "b", "c", "d")):
                    jobs.append(threads.submit(take, client))
                    wait_count(pool, i+1)
            for job in jobs:
                job.result(timeout=2)
        self.assertEqual(order, ["b", "c", "batch", "d"])
        self.assertFalse(pool._clients)

    def test_fairness_respects_deadline_barriers(self):
        from faster_drama3.pool import _Ticket
        pool = Pool([Source(), Source()], 3)
        self.addCleanup(pool.close)
        with pool.reserve(client_id="batch"):
            now = time.monotonic()
            head = _Ticket(now+4, 1, "batch", 1)
            peer = _Ticket(now+5, 3, "b", 1)
            self.assertEqual(pool._next([head, peer]), peer)
            fence = _Ticket(now+4.5, 2, None, 1)
            self.assertEqual(pool._next([head, peer, fence]), head)
            self.assertEqual(pool._next([head, peer._replace(deadline=now+5.01)]), head)
            urgent = head._replace(deadline=now+.3)
            self.assertEqual(pool._next([urgent, peer._replace(deadline=now+.4)]), urgent)

    def test_cancelled_client_leaves_no_priority_debt(self):
        pool = Pool([Source()], 1)
        self.addCleanup(pool.close)
        with pool.reserve(client_id="owner"):
            with self.assertRaises(ConnectionAbortedError):
                with pool.reserve(5, cancelled=lambda: bool(pool._waiting), client_id="peer"):
                    self.fail()
            self.assertFalse(pool._waiting)
            self.assertEqual(pool._clients, {"owner": 1})
        with self.assertRaises(RuntimeError), pool.reserve(client_id="peer"):
            raise RuntimeError("sink failed")
        self.assertFalse(pool._clients)
        self.assertEqual(pool.state()["active"], 0)

    def test_client_header(self):
        pool = Pool([Source()], 1)
        self.addCleanup(pool.close)
        with serving(pool) as port:
            for client, expected in (("alice", 200), ("has space", 400), ("x"*129, 400)):
                self.assertEqual(call(port, {"input": "Hi", "model": "drama-3", "voice": "default", "response_format": "wav"},
                                      **{"X-FD3-Client": client})[0], expected)
        self.assertFalse(pool._clients)

    def test_order_and_deadlines(self):
        pool = Pool([Source()], 2)
        order = []

        def take(seconds):
            with pool.reserve(seconds):
                order.append(seconds)

        with ThreadPoolExecutor(2) as threads:
            with pool.reserve():
                with self.assertRaises(Busy):
                    take(0)
                with self.assertRaises(Busy):
                    take(0.01)
                with self.assertRaises(ConnectionAbortedError), pool.reserve(5, lambda: True):
                    self.fail()
                first = threads.submit(take, 10)
                wait_count(pool, 1)
                second = threads.submit(take, 5)
                wait_count(pool, 2)
                with self.assertRaises(Busy):
                    take(1)
            for future in (first, second):
                future.result(timeout=3)
        self.assertEqual(order, [5, 10])
        self.assertEqual(pool.state()["active"], 0)

    def test_shutdown_and_retirement(self):
        source = Source()
        pool = Pool([source], 1)
        with self.assertRaises(ConnectionAbortedError), pool.reserve(1, lambda: True):
            self.fail()
        with ThreadPoolExecutor(1) as workers, pool.reserve():
            waiting = workers.submit(self.assert_waiter_stops, pool)
            wait_count(pool, 1)
            pool.close()
            waiting.result(timeout=1)
            self.assertTrue(source.reusable)
        self.assertFalse(source.reusable)
        self.assert_waiter_stops(pool)
        self.assertEqual(pool.state()["active"], 0)
        pool = Pool([Source()], 1)
        with pool.reserve() as lane:
            lane.reusable = False
        self.assertEqual(pool.state()["retired"], 1)
        self.assert_waiter_stops(pool)

    def assert_waiter_stops(self, pool):
        with self.assertRaises(Busy), pool.reserve(10):
            self.fail()

    def test_api(self):
        pool = Pool([Source()], 0)
        with serving(pool) as port:
            self.assertEqual(call(port)[1]["active"], 0)
            self.assertEqual(call(port, Host="other.invalid")[0], 403)
            self.assertEqual(call(port, Origin="null")[0], 403)
            for bad in ([], {}, {"input": " "}, {"input": "a", "seed": True},
                        {"input": "a", "trace_path": "unavailable"},
                        {"input": "a", "max_frames": 97}):
                self.assertEqual(call(port, bad)[0], 400)
            with pool.reserve():
                self.assertEqual(call(port, {"input": "hello"})[0], 503)
            self.assertEqual(call(port, {"input": "hello"}), (200, b"1234abcd"))


@unittest.skipUnless(MODEL, "Set FD3_TEST_MODEL in a CUDA build for live streaming")
class Live(unittest.TestCase):
    def test_live(self):
        with cuda_pool(MODEL, library=LIBRARY, positions=384, sessions=2,
                       compact_tower=True, vram_mib=4096, max_queue=1) as pool:
            request = {"input": "The wind has picked up again.", "max_frames": 20}
            with serving(pool) as port:
                expected = call(port, request)
                self.assertEqual(expected[0], 200)
                self.assertEqual(len(expected[1]), 20 * 2048 * 2)
                other = {**request, "input": "What did the letter say?", "seed": 901}
                second = call(port, other)
                self.assertEqual(second[0], 200)
                self.assertNotEqual(second, expected)
                with ThreadPoolExecutor(2) as threads:
                    for pair in (((request, expected), (other, second)),
                                 ((other, second), (request, expected))):
                        runs = [(threads.submit(call, port, body), ref) for body, ref in pair]
                        for future, ref in runs:
                            self.assertEqual(future.result(timeout=15), ref)
                with pool.reserve(), pool.reserve():
                    self.assertEqual(call(port, {**request, "wait_ms": 10})[0], 503)
                client = HTTPConnection("127.0.0.1", port, timeout=10)
                client.request("POST", "/v1/audio/speech", json.dumps(request),
                               {"Content-Type": "application/json"})
                with client.getresponse() as response:
                    self.assertEqual(response.read(4096), expected[1][:4096])
                client.close()
                until = time.monotonic() + 5
                while pool.state()["active"] and time.monotonic() < until:
                    time.sleep(0.01)
                self.assertEqual(pool.state()["active"], 0)
                self.assertEqual(call(port)[1]["disconnects"], 1)
                self.assertEqual(call(port, request), expected)
        self.assertTrue(pool.state()["closed"])
        with self.assertRaises(Busy), pool.reserve():
            self.fail()


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]])

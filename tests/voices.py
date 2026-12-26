"""Model-independent admission, name snapshot and reference lifetime checks."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import sys
from threading import Event
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from faster_drama3 import Busy, Error, Finish, Placement, Pool


class Lane:
    placement = Placement(128, 2, 0, False, 0, 0, 0, 0)
    reusable = True
    prompt = ("previous borrower",)

    def encode_wav_bytes(self, data):
        if data == b"bad":
            raise Error("bad wav")
        return ((data[0],),) * 10

    def set_references(self, refs):
        if any(t == "invalid" for t, _ in refs):
            raise Error("bad prompt")
        self.prompt = tuple((t, codes[1][0]) for t, codes in refs)

    def _reset_conditioning(self):
        self.prompt = ()

    def prompt_rows(self, text):
        return len(text) + len(self.prompt)

    def speak(self, text, sink, **settings):
        return Finish.CANCELLED if sink(self.prompt) is False else Finish.EOS

    def close(self):
        self.reusable = False


class Voices(unittest.TestCase):
    def setUp(self):
        self.pool = Pool([Lane(), Lane()], 2)
        self.addCleanup(self.pool.close)

    def read(self, **kw):
        chunks = []
        self.assertEqual(self.pool.speak("x", chunks.append, **kw), Finish.EOS)
        return chunks[0]

    def test_lifetime(self):
        self.assertEqual(self.read(), ())
        p = self.pool
        self.assertFalse(p.register_voice("春", b"a", "t")["cached"])
        self.assertTrue(p.register_voice("fall", b"a", "u")["cached"])
        self.assertEqual(self.read(references=["fall", (b"b", "v"), "春"]),
                         (("u", 97), ("v", 98), ("t", 97)))
        for wav, text in [(b"bad", "t"), (b"c", "invalid"), (b"c", "  ")]:
            with self.assertRaises(ValueError):
                p.register_voice("春", wav, text)
            self.assertEqual(self.read(voice="春"), (("t", 97),))
        self.assertEqual(p.state()["voices"]["revision"], 2)
        self.assertEqual(p.speak("x", lambda _: False, voice="春"), Finish.CANCELLED)
        self.assertEqual(self.read(), ())
        self.assertTrue(p.delete_voice("fall"))
        self.assertFalse(p.delete_voice("fall"))
        self.assertEqual(p.state()["voices"]["revision"], 3)
        with self.assertRaises(KeyError):
            self.read(voice="fall")
        self.assertEqual(p.voices(), ["春"])

    def test_atomic_update_during_use(self):
        p = self.pool
        p.register_voice("x", b"a", "a")
        with p.reserve() as lane:
            p._voices.condition(lane, "x", (), None)
            p.register_voice("x", b"b", "b")
            self.assertEqual(self.read(voice="x"), (("b", 98),))
            self.assertEqual(lane.prompt, (("a", 97),))
        self.assertEqual(lane.prompt, ())

    def test_register_while_speaking_and_suspended(self):
        class Host:
            _lib = None

            def fork(self):
                return closing(Lane())

        pool = Pool([Lane()], 1)
        pool._manage(Host(), lambda: [Lane()], 0)
        self.addCleanup(pool.close)
        pool.register_voice("x", b"a", "first")
        with pool.reserve() as lane:
            pool._voices.condition(lane, "x", (), None)
            pool.register_voice("x", b"b", "second")
            self.assertEqual(lane.prompt, (("first", 97),))
        self.assertEqual(pool.state()["residency"]["phase"], "suspended")
        pool.register_voice("y", b"a", "third")
        self.assertEqual(pool.state()["residency"]["restores"], 0)
        with pool.reserve() as lane:
            pool._voices.condition(lane, "default", ["x", "y"], None)
            self.assertEqual(lane.prompt, (("second", 98), ("third", 97)))
        pool.close()
        with self.assertRaises(Busy):
            pool.register_voice("x", b"a", "first")

    def test_cpu_registration_is_bounded_and_owns_its_fork(self):
        entered, release = Event(), Event()
        encoder = Lane()

        def encode(data):
            entered.set()
            if not release.wait(3):
                raise AssertionError("Stalled encoder")
            return Lane().encode_wav_bytes(data)

        class Host:
            _lib = None

            def fork(self):
                return closing(encoder)

        encoder.encode_wav_bytes = encode
        pool = Pool([Lane()], 1)
        pool._manage(Host(), lambda: [Lane()], None)
        self.addCleanup(pool.close)
        with ThreadPoolExecutor(1) as worker:
            writer = worker.submit(pool.register_voice, "x", b"a", "first")
            self.assertTrue(entered.wait(2))
            try:
                with self.assertRaises(Busy):
                    pool.register_voice("y", b"b", "second", wait_s=0.01)
                with self.assertRaises(ConnectionAbortedError):
                    pool.register_voice("y", b"b", "second", cancelled=lambda: True)
                self.assertTrue(pool.suspend())
                pool.close()
                self.assertTrue(encoder.reusable)
            finally:
                release.set()
            self.assertFalse(writer.result(timeout=2)["cached"])
        self.assertFalse(encoder.reusable)

    def test_single_encoder_and_cancellation(self):
        p = self.pool
        started, release, second = Event(), Event(), Event()

        def encode(data):
            started.set()
            if not release.wait(3):
                raise AssertionError("Timeout")
            return Lane().encode_wav_bytes(data)

        def cancelled():
            second.set()
            return False

        for lane in p._idle:
            lane.encode_wav_bytes = encode
        with ThreadPoolExecutor(2) as workers:
            one = workers.submit(p.register_voice, "x", b"a", "x")
            self.assertTrue(started.wait(2))
            two = workers.submit(p.register_voice, "y", b"a", "y", cancelled=cancelled)
            self.assertTrue(second.wait(2))
            release.set()
            self.assertFalse(one.result()["cached"])
            self.assertTrue(two.result()["cached"])
        self.assertEqual(p.state()["voices"]["encodes"], 1)
        with self.assertRaises(ConnectionAbortedError):
            p.register_voice("x", b"b", "z", cancelled=lambda: True)
        self.assertEqual(self.read(voice="x"), (("x", 97),))

    def test_invalid(self):
        for name in ["default", "", ".", "..", "a/b", "a b", 3]:
            with self.assertRaises(ValueError):
                self.pool.register_voice(name, b"a", "t")
        with self.assertRaises(ValueError):
            self.read(voice="v", references=["v"])
        with self.assertRaises(ValueError):
            self.read(references=[(b"a", "v")] * 17)
        with self.assertRaises(ValueError):
            self.read(max_frames=128)
        with self.assertRaises(ValueError):
            self.pool.speak("x" * 128, lambda _: None)
        self.assertEqual(self.read(), ())


if __name__ == "__main__":
    unittest.main()

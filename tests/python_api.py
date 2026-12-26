import ctypes as c
import os
from pathlib import Path
import sys
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from faster_drama3 import Error, Finish, Session, _native
from faster_drama3.session import _encode, _options
from faster_drama3.stream import stream

LIBRARY = sys.argv[1]
MODEL = os.environ.get("FD3_TEST_MODEL") if "--cuda" in sys.argv else None
TEXT = "We stopped for a moment to listen to the wind."


class Binding(unittest.TestCase):
    def test_options(self):
        lib = _native.load(LIBRARY)
        opt = _options(lib)
        self.assertEqual(opt.size, c.sizeof(opt))
        self.assertEqual(opt.seed, 17)
        self.assertEqual(opt.max_frames, 2048)
        self.assertEqual(_options(lib, sampling="ras").sampling, 2)
        for kwargs in ({"seed": -1}, {"seed": 2**32}, {"max_frames": True},
                       {"top_k": 2**31}, {"sampling": "bad"}, {"top_p": float("nan")},
                       {"temperature": float("inf")}, {"trace_path": "a\0b"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                _options(lib, **kwargs)
        with self.assertRaises(ValueError):
            _encode("a\0b")

    def test_open_error(self):
        with self.assertRaises(Error):
            Session("", library=LIBRARY)

    def test_bounded_reader(self):
        stopped = threading.Event()

        class Source:
            def speak(self, text, sink):
                for i in range(100):
                    if not sink(bytes([i])):
                        stopped.set()
                        return Finish.CANCELLED
                return Finish.EOS

        with stream(Source(), "", {}) as chunks:
            self.assertEqual(next(iter(chunks)), bytes([0]))
        self.assertTrue(stopped.is_set())
        self.assertEqual(chunks.finish, Finish.CANCELLED)
        with stream(Source(), "", {}) as chunks:
            self.assertEqual(b"".join(chunks), bytes(range(100)))
        self.assertEqual(chunks.finish, Finish.EOS)


@unittest.skipUnless(MODEL, "set FD3_TEST_MODEL with CUDA to exercise real audio")
class Speech(unittest.TestCase):
    def test_references(self):
        with Session(MODEL, library=LIBRARY) as s:
            base = s.prompt_rows(TEXT)
            s.set_references([("A", [[0, 1]] * 10)])
            n = s.prompt_rows(TEXT)
            self.assertGreater(n, base)
            for bad in ([[False]]*10, [[1.0]]*10, [[4096]]*10, [[]]*10, [[0]]*9):
                with self.assertRaises(ValueError):
                    s.set_references([("B", bad)])
                self.assertEqual(s.prompt_rows(TEXT), n)
            with self.assertRaises(Error):
                s.set_references([(" ", [[0]]*10)])
            self.assertEqual(s.prompt_rows(TEXT), n)
            s.set_references()
            self.assertEqual(s.prompt_rows(TEXT), base)

    def test_roundtrip(self):
        with Session(MODEL, library=LIBRARY) as session:
            rows = session.prompt_rows(TEXT)
            settings = dict(max_frames=16, seed=17)
            plan = session.cuda(positions=rows+16, sessions=2, vram_mib=4096, compact_tower=True)
            self.assertLessEqual(plan.estimated_mib, 4096)
            self.assertGreaterEqual(plan.positions, rows+16)
            with self.assertRaises(Error):
                session.fork()
            self.assertEqual(session.speak(TEXT, lambda _: None, **settings), Finish.LIMIT)
            with session.fork() as other:
                def reject(_):
                    with self.assertRaises(Error):
                        other.close()
                    raise LookupError("sink stopped")

                with self.assertRaisesRegex(Error, "invalid sampling parameters"):
                    other.speak(TEXT, lambda _: None, epsilon=0.1, **settings)
                self.assertTrue(other.reusable)
                with self.assertRaisesRegex(LookupError, "sink stopped"):
                    other.speak(TEXT, reject, **settings)
                self.assertEqual(other.speak(TEXT, lambda _: False, **settings), Finish.CANCELLED)
                ref = []
                self.assertEqual(session.speak(TEXT, ref.append, **settings), Finish.LIMIT)
                with other.stream(TEXT, **settings) as chunks:
                    self.assertEqual(list(chunks), ref)
                    self.assertEqual(chunks.finish, Finish.LIMIT)
                self.assertEqual(len(b"".join(ref)), 16 * 2048 * 2)
                with other.stream("", **settings) as chunks, self.assertRaises(Error):
                    list(chunks)
                with other.stream(TEXT, **settings) as chunks:
                    self.assertEqual(next(iter(chunks)), ref[0])
                self.assertEqual(chunks.finish, Finish.CANCELLED)
                self.assertEqual(other.speak(TEXT, lambda _: False, **settings), Finish.CANCELLED)
        session.close()
        self.assertFalse(session.reusable)
        with self.assertRaises(Error):
            session.prompt_rows(TEXT)


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]])

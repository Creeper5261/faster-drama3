import ctypes as c
import os
from pathlib import Path
import sys
import threading
import tempfile
import unittest
import wave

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


@unittest.skipUnless(os.environ.get("FD3_TEST_MODEL"), "set FD3_TEST_MODEL to exercise CPU decoding")
class CpuSpeech(unittest.TestCase):
    def test_mono_pcm(self):
        # Exercise the CPU decoder even when the native library also supports CUDA.
        pcm = bytearray()
        with Session(os.environ["FD3_TEST_MODEL"], library=LIBRARY) as session:
            finish = session.speak(TEXT, pcm.extend, seed=17, max_frames=4)
        self.assertEqual(finish, Finish.LIMIT)
        self.assertEqual(len(pcm), 4 * 2048 * 2)
        self.assertTrue(any(pcm))


@unittest.skipUnless(MODEL, "set FD3_TEST_MODEL with CUDA to exercise real audio")
class Speech(unittest.TestCase):
    def test_only_a_complete_take_becomes_the_reference(self):
        def reject(_):
            raise LookupError("sink stopped")

        with tempfile.TemporaryDirectory() as tmp, Session(MODEL, library=LIBRARY) as session:
            session.cuda(positions=512, vram_mib=4096, compact_tower=True)
            first, second = Path(tmp) / "first.trace", Path(tmp) / "second.trace"
            keep = session._speak_as_reference
            self.assertEqual(keep("I saved you a seat.", len, max_frames=160,
                                  trace_path=first), Finish.EOS)
            self.assertEqual(keep(TEXT, len, max_frames=2), Finish.LIMIT)
            self.assertEqual(keep(TEXT, lambda _: False, max_frames=8), Finish.CANCELLED)
            with self.assertRaisesRegex(LookupError, "sink stopped"):
                keep(TEXT, reject, max_frames=8)
            session.speak(TEXT, len, max_frames=2, trace_path=second)
            codes = [r.split()[2:12] for r in first.read_text().splitlines() if r.startswith("frame ")]
            refs = [r.split()[2:] for r in second.read_text().splitlines() if r.startswith("ref ")]
            self.assertTrue(codes)
            self.assertEqual(refs, codes)

    def test_expert_profile(self):
        counts = ([1]*8 + [0]*248)*40
        with Session(MODEL, library=LIBRARY) as session:
            with self.assertRaises(Error):
                session.rank_experts(counts)
            plan = session.cuda(positions=256, vram_mib=4096, compact_tower=True)
            self.assertGreater(plan.slots, 0)
            for invalid in [[], counts[:-1], [True]+counts[1:], [-1]+counts[1:]]:
                with self.assertRaises(ValueError):
                    session.rank_experts(invalid)
            for bad in [[0]*len(counts), [2, 0]+counts[2:], counts[:-1]+[1],
                        [2*x for x in counts[:256]]+counts[256:]]:
                with self.assertRaises(Error):
                    session.rank_experts(bad)
            session.rank_experts(counts)
            session.speak(TEXT, lambda _: None, max_frames=2)
            with self.assertRaises(Error):
                session.rank_experts(counts)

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

    def test_text_cache_precedes_sampling(self):
        with tempfile.TemporaryDirectory() as tmp, Session(MODEL, library=LIBRARY) as session:
            session.cuda(positions=256, vram_mib=4096, compact_tower=True, cache_text=True)

            def render(name, seed):
                pcm = []
                log = Path(tmp) / (name + ".trace")
                finish = session.speak(TEXT, pcm.append, seed=seed, max_frames=16, trace_path=log)
                lines = log.read_text().splitlines()
                reused = next(int(r.split()[3]) for r in lines if r.startswith("schedule "))
                frames = [r.split()[2:12] for r in lines if r.startswith("frame ")]
                self.assertTrue(frames)
                return reused, frames, finish, pcm

            cold = render("cold", 17)
            self.assertEqual(cold[0], 0)
            hit = render("hit", 901)
            self.assertEqual(hit[0], session.prompt_rows(TEXT))
            self.assertNotEqual(cold[1], hit[1])
            session.reset_cache(0)
            fresh = render("fresh", 901)
            self.assertEqual(fresh[0], 0)
            self.assertEqual(hit[1:], fresh[1:])

    def test_reference_cache(self):
        alternate = "<|speaker:2|>Different opening."
        with tempfile.TemporaryDirectory() as tmp, Session(MODEL, library=LIBRARY) as session:
            path = Path(tmp) / "ref.wav"
            with wave.open(str(path), "wb") as wav:
                wav.setparams((1, 2, 44100, 0, "NONE", ""))
                wav.writeframes(b"\x01\x00" * 2049)
            codes = session.encode_wav(path)
            self.assertEqual(session.encode_wav_bytes(path.read_bytes()), codes)
            with self.assertRaises(Error):
                session.encode_wav_bytes(path.read_bytes()[:-1])
            self.assertEqual([len(book) for book in codes], [2] * 10)
            session.set_references([("A", codes)])
            rows = session.prompt_rows(TEXT)
            with self.assertRaises(Error):
                session.encode_wav(Path(tmp) / "missing.wav")
            self.assertEqual(rows, session.prompt_rows(TEXT))
            session.cuda(positions=256, sessions=2, vram_mib=4096, compact_tower=True)

            def render(handle, name, text):
                output = []
                log = Path(tmp) / (name + ".trace")
                handle.speak(text, output.append, seed=17, max_frames=5, trace_path=log)
                lines = log.read_text().splitlines()
                reused = next(int(r.split()[3]) for r in lines if r.startswith("schedule "))
                frames = [r.split()[2:12] for r in lines if r.startswith("frame ")]
                self.assertTrue(frames)
                return reused, frames, b"".join(output)

            session.reset_cache(256)
            self.assertEqual(session.cache_stats()["entries"], 0)
            first = render(session, "first", TEXT)
            self.assertEqual(first[0], 0)
            with session.fork() as sibling:
                self.assertEqual(sibling.prompt_rows(TEXT), rows)
                self.assertGreater(render(sibling, "new", "Another line.")[0], 16)
                changed = [list(book) for book in codes]
                changed[9][-1] ^= 1
                sibling.set_references([("A", changed)])
                self.assertEqual(render(sibling, "changed", TEXT)[0], 0)
                sibling.set_references()
                self.assertLess(sibling.prompt_rows(TEXT), rows)
                self.assertEqual(render(sibling, "clear", TEXT)[0], 0)
                # No speaker tag or first word may enter the plain user header.
                plain = render(sibling, "plain", alternate)
                self.assertGreater(plain[0], 0)
            hit = render(session, "hit", TEXT)
            self.assertGreater(hit[0], 16)
            self.assertEqual(hit[1:], first[1:])
            stats = session.cache_stats()
            self.assertEqual((stats["entries"], stats["hits"], stats["misses"]), (3, 3, 3))
            self.assertLessEqual(stats["peak_bytes"], 256 << 20)
            session.reset_cache(0)
            disabled = render(session, "disabled", TEXT)
            self.assertEqual(disabled, first)
            session.set_references()
            self.assertEqual(render(session, "plain_disabled", alternate)[1:], plain[1:])
            self.assertEqual(session.cache_stats()["bytes"], 0)

    def test_roundtrip(self):
        with Session(MODEL, library=LIBRARY) as session:
            rows = session.prompt_rows(TEXT)
            settings = dict(max_frames=16, seed=17)
            with self.assertRaisesRegex(Error, r"FP16 Tower, 256 positions, 2 session.*compact Tower"):
                session.cuda(positions=201, sessions=2, vram_mib=1)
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

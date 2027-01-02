from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
import time
import unittest
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from faster_drama3 import Busy, Error, Finish, Placement, Pool, cuda_pool
from faster_drama3.server import Server

LIBRARY = sys.argv[1]
MODEL = os.environ.get("FD3_TEST_MODEL") if "--cuda" in sys.argv else None


class Source:
    reusable = True
    reference = None

    def encode_wav_bytes(self, wav):
        return ((1,),) * 10

    def set_references(self, pairs):
        self.reference, = pairs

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


class FileOutput(unittest.TestCase):
    def test_preview_silent_prefix_is_bounded_before_publishing(self):
        from faster_drama3._audio import SilentStart
        noise = b"\x2a\x00" + bytes(4094)
        voice = b"\xff\x30" * 2048
        calls, parts = [], []

        class Reader(Source):
            def speak(self, text, sink, **opts):
                for i in range(60):
                    calls.append(i)
                    if sink(noise if i < self.delay else voice) is False:
                        return Finish.CANCELLED
                    if i == self.delay:
                        self_test.assertEqual(b"".join(parts), noise*i+voice)
                        return Finish.EOS
                return Finish.LIMIT

        self_test = self
        reader = Reader()
        pool = Pool([reader], 0)
        self.addCleanup(pool.close)
        reader.delay = 50
        with self.assertRaises(SilentStart):
            pool.speak("你好。", parts.append, progressive=True, _guard=True)
        self.assertEqual(len(calls), 32)
        self.assertFalse(parts)
        pool.speak("[pause]你好。", parts.append, progressive=True, _guard=True)
        for reader.delay in (0, 10):
            parts.clear()
            pool.speak("你好。", parts.append, progressive=True, _guard=True)
            self.assertEqual(b"".join(parts), noise*reader.delay+voice)

    def test_progressive_commits_segments_and_matches_file(self):
        line = "清晨六点，车站外面下起了小雨。" * 5
        seen, parts, file = [], [], []

        class Reader(Source):
            def speak(self, text, sink, **opts):
                sink(bytes(4096))
                seen.append(len(parts))
                return Finish.EOS

        pool = Pool([Reader()], 0)
        self.addCleanup(pool.close)
        self.assertEqual(pool.speak(line, parts.append, progressive=True), Finish.EOS)
        self.assertGreater(len(parts), 1)
        self.assertEqual(seen, list(range(1, len(parts) + 1)))
        self.assertEqual(pool.speak(line, file.append, complete=True), Finish.EOS)
        self.assertEqual(file, [b"".join(parts)])

    def test_progressive_retries_only_before_publication(self):
        class Reader(Source):
            def speak(self, text, sink, **opts):
                if text == "One longer sentence. Another sentence.":
                    return Finish.LIMIT
                sink(text.encode())
                return Finish.EOS

        pool = Pool([Reader()], 0)
        self.addCleanup(pool.close)
        parts = []
        self.assertEqual(pool.speak("One longer sentence. Another sentence.", parts.append, progressive=True), Finish.EOS)
        self.assertEqual(parts, [b"One longer sentence.", b"Another sentence."])

    def test_live_continuation_can_retry_while_first_sentence_plays(self):
        calls, packets = [], []
        class Reader(Source):
            def speak(self, text, sink, **opts):
                calls.append(text)
                if len(calls) == 1:
                    sink(bytes(4096 * 24))
                    self_test.assertEqual(len(packets), 1)
                elif len(calls) == 2:
                    sink(b"bad")
                    return Finish.LIMIT
                else:
                    sink(b"ok")
                return Finish.EOS

        self_test = self
        pool = Pool([Reader()], 0)
        self.addCleanup(pool.close)
        text = "<|speaker:0|>" + "A" * 62 + ".<|speaker:1|>One. Two."
        self.assertEqual(pool.speak(text, packets.append, progressive=True), Finish.EOS)
        self.assertEqual(packets, [bytes(4096 * 24), b"ok", b"ok"])

    def test_observed_pace_avoids_replaying_slow_continuations(self):
        sentences = ["<|speaker:0|>" + "A" * 19 + "!", "<|speaker:1|>" + "B" * 19 + "!",
                     "<|speaker:1|>" + "C" * 19 + "!"]
        calls = []

        class Slow(Source):
            def prompt_rows(self, text):
                return 50  # 78 free frames, enough for one sentence at this pace.

            def speak(self, text, sink, **opts):
                calls.append(text)
                sink(bytes(4096 * 48))
                return Finish.EOS

        pool = Pool([Slow()], 0)
        self.addCleanup(pool.close)
        for live in (True, False):
            calls.clear()
            self.assertEqual(pool.speak(sentences[0] + sentences[1] + sentences[2][-20:], len,
                                        complete=True, progressive=live), Finish.EOS)
            self.assertEqual(calls, sentences)

    def test_checked_short_pcm_limit_aborts_transport(self):
        from http.client import IncompleteRead

        class Short(Source):
            def speak(self, text, sink, **opts):
                sink(b"1234")
                return Finish.LIMIT

        pool = Pool([Short()], 0)
        self.addCleanup(pool.close)
        with serving(pool) as port:
            with self.assertRaises(IncompleteRead) as exc:
                call(port, {"input": "Hi", "model":"drama-3", "voice":"default", "response_format": "pcm", "sample_rate": 44100},
                     **{"X-FD3-Complete": "1", "X-FD3-Progressive": "1"})
            self.assertEqual(exc.exception.partial, b"1234")

    def test_plan_uses_the_space_left_after_the_prompt(self):
        line = "“明天见！”“路上小心。”" * 4
        calls = []

        class Reader(Source):
            placement = Placement(256, 1, 0, False, 0, 0, 0, 0)

            def prompt_rows(self, text):
                if len(text) > len(line):
                    return 300
                return 120 if self.reference else 20

            def speak(self, text, sink, **opts):
                calls.append(text)
                sink(b"abcd")
                return Finish.EOS

        pool = Pool([Reader()], 0)
        self.addCleanup(pool.close)
        pool.register_voice("guide", b"recording", "Listen.")
        for opts in ({}, {"voice": "guide", "max_frames": 10}, {"voice": "guide", "trace_path": "trace"}):
            self.assertEqual(pool.speak(line, len, complete=True, **opts), Finish.EOS)
        self.assertEqual(calls, [line] * 3)
        calls.clear()
        self.assertEqual(pool.speak(line * 4, len, complete=True), Finish.EOS)
        self.assertEqual(calls[0], "“明天见！”“路上小心。”")
        self.assertEqual("".join(calls), line * 4)
        for whisper in ("“<whisper>别出声。</whisper>”", "<whisper>Wait</whisper>!"):
            calls.clear()
            self.assertEqual(pool.speak(("走吧。" + whisper + "快点。") * 4, len, complete=True), Finish.EOS)
            self.assertEqual(calls[:2], ["走吧。", whisper])
            self.assertEqual(calls.count(whisper), 4)
        for copies in (1, 4):
            calls.clear()
            self.assertEqual(pool.speak(line * copies, len, complete=True, voice="guide"), Finish.EOS)
            self.assertEqual("".join(calls), line * copies)
            self.assertTrue(1 < len(calls) < 8 * copies)
            self.assertTrue(all(part.endswith("”") for part in calls))

    def test_first_word_can_use_more_than_its_estimated_share(self):
        class Reader(Source):
            def speak(self, text, sink, **opts):
                calls.append(text)
                frames = 45 if text.startswith("Super") else 9
                sink(bytes(4096 * min(frames, opts["max_frames"])))
                return Finish.LIMIT if frames > opts["max_frames"] else Finish.EOS

        pool = Pool([Reader()], 0)
        self.addCleanup(pool.close)
        calls = []
        parts = ["Supercalifragilisticexpialidocious.", "This is a complicated sentence."]
        line = " ".join(parts)
        self.assertEqual(pool.speak(line, len, complete=True), Finish.EOS)
        self.assertEqual(calls, parts)

    def test_slow_opening_leaves_room_for_the_next_sentence(self):
        class Reader(Source):
            placement = Placement(384, 1, 0, False, 0, 0, 0, 0)

            def prompt_rows(self, text):
                rows = 25 + len(text)
                if self.reference:
                    transcript, frames = self.reference
                    rows += 20 + len(transcript) + frames
                return rows

            def encode_wav_bytes(self, wav):
                return (len(wav) - 44) // 4096

            def speak(self, text, sink, **opts):
                needed = len(text.replace("！", "")) * 17
                sink(bytes(min(needed, opts["max_frames"]) * 4096))
                return Finish.LIMIT if needed > opts["max_frames"] else Finish.EOS

        pool = Pool([Reader()], 0)
        self.addCleanup(pool.close)
        sizes = []
        self.assertEqual(pool.speak("快走！等等！" * 9, lambda data: sizes.append(len(data)),
                                    complete=True), Finish.EOS)
        self.assertEqual(sizes, [18 * 34 * 4096])

    def test_retry_keeps_dialogue_and_titles_intact(self):
        class Reader(Source):
            def speak(self, text, sink, **opts):
                calls.append(text)
                sink(b"abcd")
                return Finish.LIMIT if text == line else Finish.EOS

        pool = Pool([Reader()], 0)
        self.addCleanup(pool.close)
        for line, expected in (("“你好！”“再见！”", ["“你好！”", "“再见！”"]),
                               ("“好，”她说。", ["“好，”", "她说。"]),
                               ('"Go!""No!"', ['"Go!"', '"No!"']),
                               ("你好世界 我爱你 ！", ["你好世界", "我爱你 ！"]),
                               ("你好世界 ！", ["你好", "世界 ！"]),
                               ("等等！……别走。", ["等等！……", "别走。"]),
                               ('Dr. Smith said "Go!" We did.', ['Dr. Smith said "Go!"', "We did."])):
            calls = []
            self.assertEqual(pool.speak(line, len, complete=True), Finish.EOS)
            self.assertEqual(calls, [line, *expected])

    def test_retry_packs_short_sentences_after_unexpected_limit(self):
        calls = []

        class Reader(Source):
            placement = Placement(384, 1, 0, False, 0, 0, 0, 0)

            def speak(self, text, sink, **opts):
                calls.append(text)
                needed = text.count("Go!") * 12
                sink(bytes(min(needed, opts["max_frames"]) * 4096))
                return Finish.LIMIT if needed > opts["max_frames"] else Finish.EOS

        pool = Pool([Reader()], 0)
        self.addCleanup(pool.close)
        pool.register_voice("guide", b"recording", "Listen.")
        line = "Go! " * 40
        self.assertEqual(pool.speak(line, len, complete=True, voice="guide"), Finish.EOS)
        self.assertEqual(calls, [line, ("Go! " * 20).strip(), ("Go! " * 20).strip()])

    def test_only_delivered_audio_can_release_a_burst_lane(self):
        class Reader(Source):
            def speak(self, text, sink, **opts):
                sink(bytes(4096))
                observed.append(pool.state()["primed"])
                return Finish.LIMIT if text == "One. Two." else Finish.EOS

        pool = Pool([Reader(), Reader()], 0, burst_after_ms=1)
        self.addCleanup(pool.close)
        observed, received = [], []
        self.assertEqual(pool.speak("One. Two.", received.append, complete=True), Finish.EOS)
        self.assertEqual(observed, [0, 0, 0])
        self.assertEqual(received, [bytes(8192)])

    def test_cancel_after_last_packet_does_not_publish(self):
        stop = Event()

        class Reader(Source):
            def speak(self, text, sink, **opts):
                sink(b"abcd")
                stop.set()
                return Finish.LIMIT if opts["max_frames"] == 1 or text == "limit" else Finish.EOS

        pool = Pool([Reader()], 0)
        self.addCleanup(pool.close)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "take.wav"
            for opts in ({}, {"max_frames": 1}, {"max_frames": 2}, {"trace_path": "trace"}):
                stop.clear()
                self.assertEqual(pool.save("Wait!", path, cancelled=stop.is_set, **opts), Finish.CANCELLED)
                self.assertFalse(path.exists())
            stop.clear()
            self.assertEqual(pool.save("limit", path, trace_path="trace", cancelled=stop.is_set), Finish.CANCELLED)
            self.assertFalse(path.exists())

    def test_cancel_during_tokenization_skips_generation(self):
        stop = Event()

        class Reader(Source):
            def prompt_rows(self, text):
                stop.set()
                return 32

            def speak(self, *args, **kwargs):
                raise AssertionError("Cancelled during tokenization")

        pool = Pool([Reader()], 0)
        self.addCleanup(pool.close)
        for complete in (False, True):
            stop.clear()
            self.assertEqual(pool.speak("Wait!", self.fail, complete=complete, cancelled=stop.is_set),
                             Finish.CANCELLED)

    def test_retry_work_is_bounded_even_if_each_word_fits(self):
        calls = []

        class Reader(Source):
            def speak(self, text, sink, **opts):
                frames = opts["max_frames"] if " " in text else 1
                calls.append(frames)
                sink(bytes(frames * 4096))
                return Finish.LIMIT if " " in text else Finish.EOS

        pool = Pool([Reader()], 0)
        self.addCleanup(pool.close)
        pool.register_voice("guide", b"recording", "Listen.")
        line = " ".join(["go"] * 128)
        delivered = []
        self.assertEqual(pool.speak(line, delivered.append, complete=True, voice="guide"), Finish.LIMIT)
        self.assertFalse(delivered)
        self.assertLessEqual(sum(calls), 2 * 4096)

    def test_long_file_retries_at_sentence_boundaries_on_the_same_lane(self):
        calls = []

        class Reader(Source):
            def encode_wav_bytes(self, wav):
                return wav[44:]

            def speak(self, text, sink, **opts):
                calls.append((text, self.reference, opts["seed"]))
                sink({"到站了。": b"1111", "请下车！": b"2222"}.get(text, b"cut!"))
                return Finish.LIMIT if "。请" in text else Finish.EOS

        pool = Pool([Reader()], 0)
        self.addCleanup(pool.close)
        line = "到站了。请下车！"
        with TemporaryDirectory() as directory:
            path = Path(directory) / "line.wav"
            self.assertEqual(pool.save(line, path, seed=19), Finish.EOS)
            with wave.open(str(path)) as wav:
                self.assertEqual(wav.readframes(wav.getnframes()), b"11112222")
            self.assertEqual(calls, [(line, None, 19), ("到站了。", None, 19),
                                     ("请下车！", ("到站了。", b"1111"), 19)])
            self.assertEqual(pool.save(line, path.with_name("preview.wav"), seed=19, max_frames=2),
                             Finish.LIMIT)
            self.assertEqual(calls[3:], [(line, None, 19)])
            with serving(pool) as port:
                req = dict(input=line, model="tts-1", voice="default", seed=19,
                           response_format="wav", sample_rate=44100)
                self.assertEqual(call(port, req), (200, path.read_bytes()))

    def test_no_truncated_download_for_unbreakable_input(self):
        class Short(Source):
            def speak(self, text, sink, **opts):
                if text == "empty":
                    return Finish.EOS
                sink(b"cut!")
                return Finish.LIMIT

        pool = Pool([Short()], 0)
        self.addCleanup(pool.close)
        with serving(pool) as port:
            req = dict(input="Unbreakable", model="tts-1", voice="default", response_format="wav")
            status, body = call(port, req)
            self.assertEqual(status, 422)
            self.assertEqual(body["error"]["code"], "context_length_exceeded")
            self.assertEqual(call(port, dict(req, max_frames=1))[0], 200)
            self.assertEqual(call(port, dict(req, response_format="pcm", sample_rate=44100)),
                             (200, b"cut!"))
            for fmt in ("pcm", "wav"):
                status, body = call(port, dict(req, input="empty", response_format=fmt, sample_rate=44100))
                self.assertEqual(status, 500)
                self.assertEqual(body["error"]["code"], "empty_audio")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "line.wav"
            with self.assertRaisesRegex(ValueError, "positions"):
                pool.save("<|speaker:0|>Hello. Goodbye.", path)
            self.assertFalse(path.exists())

    def test_oversized_prompts_reuse_the_registered_voice(self):
        class Named(Source):
            def prompt_rows(self, text):
                if text == "Where are you now? Come back!":
                    raise Error("prompt exceeds 8192 rows")
                if text == "invalid":
                    raise Error("invalid prompt")
                return 128 if len(text) > 10 else 60

            def speak(self, text, sink, **opts):
                calls.append((text, self.reference[0], opts["max_frames"]))
                sink(b"abcd")
                return Finish.EOS

        pool = Pool([Named()], 0)
        self.addCleanup(pool.close)
        pool.register_voice("alloy", b"recording", "My voice.")
        for line, parts in (("Cost 3.50, next. Go now!", ["Cost 3.50,", "next.", "Go now!"]),
                            ("Keep going home", ["Keep going", "home"]),
                            ("请各位旅客提前整理随身物品", ["请各位旅客提前", "整理随身物品"])):
            calls, chunks = [], []
            self.assertEqual(pool.speak(line, chunks.append, complete=True, voice="alloy"), Finish.EOS)
            self.assertEqual(calls, [(s, "My voice.", 68) for s in parts])
            self.assertEqual(b"".join(chunks), b"abcd" * len(parts))
        for line in ("[laughs] One.", "<whisper>One. Two.</whisper>", "One. Two. [audio tokens: 65]"):
            self.assertEqual(pool.speak(line, self.fail, complete=True, voice="alloy"), Finish.LIMIT)
        with self.assertRaises(ValueError):
            pool.speak("invalid", self.fail, complete=True, voice="alloy")
        self.assertEqual(pool.speak("Where are you now? Come back!", len, complete=True, voice="alloy"), Finish.EOS)

    def test_split_speakers_and_keep_directions_with_their_words(self):
        class Reader(Source):
            def _speak_as_reference(self, text, sink, **opts):
                anchors.append(text)
                return self.speak(text, sink, **opts)

            def encode_wav_bytes(self, wav):
                raise AssertionError("generated codes were already captured")

            def speak(self, text, sink, **opts):
                sink(b"ok")
                if text not in pieces:
                    return Finish.LIMIT
                spoken.append(text)
                return Finish.EOS

        pool = Pool([Reader()], 0)
        self.addCleanup(pool.close)
        # Role markers take prompt rows but do not consume spoken time.
        line = "<|speaker:0|>Shall we go now?<|speaker:1|>Let's go.<|speaker:0|>Good idea."
        anchors, spoken, pieces = [], [], [line]
        self.assertEqual(pool.speak(line, len, complete=True), Finish.EOS)
        self.assertEqual((spoken, anchors), ([line], []))
        for line, pieces in (
            ("[laughs] One. Two.", ["[laughs] One.", "Two."]),
            ("A [angry] B", ["A", "[angry] B"]),
            ("A. [angry]\nB.", ["A.", "[angry]\nB."]),
            ("先走。[叹气]“……我不去了。”", ["先走。", "[叹气]“……我不去了。”"]),
            ("她说：[轻声]“……等一等。”", ["她说：", "[轻声]“……等一等。”"]),
            ("<|speaker:2|> 别出声。<whisper>嘘！听到了吗？</whisper><|speaker:1|>[pause] 听到了。",
             ["<|speaker:2|> 别出声。", "<|speaker:2|> <whisper>嘘！听到了吗？</whisper>",
              "<|speaker:1|>[pause] 听到了。"]),
            ("<slow>Wait. Stay here.</slow> [sighs, then laughs] Okay.",
             ["<slow>Wait. Stay here.</slow>", "[sighs, then laughs] Okay."]),
        ):
            anchors, spoken, output = [], [], []
            self.assertEqual(pool.speak(line, output.append, complete=True), Finish.EOS)
            self.assertEqual(spoken, pieces)
            self.assertEqual(anchors[-1], pieces[0])
            self.assertEqual(output, [b"ok" * len(pieces)])
        pieces, anchors = [], []
        for line in ("<|speaker:0|>A.<whisper><|speaker:1|>B!</whisper> C.",
                     "<whisper>[pause]</whisper><|speaker:1|>Welcome!",
                     "[pause] <|speaker:1|>Welcome!", "<|speaker:0|>[angry]<|speaker:2|>Wait."):
            self.assertEqual(pool.speak(line, self.fail, complete=True), Finish.LIMIT)
        self.assertFalse(anchors)

    def test_late_limit_discards_the_entire_file_and_counts_previous_frames(self):
        class Reader(Source):
            placement = Placement(8192, 1, 0, False, 0, 0, 0, 0)

            def speak(self, text, sink, **opts):
                budgets.append(opts["max_frames"])
                sink(b"\0" * (2 * 2048 * 2))
                return Finish.EOS if text == "One." else Finish.LIMIT

        budgets = []
        pool = Pool([Reader()], 0)
        self.addCleanup(pool.close)
        pool.register_voice("narrator", b"recording", "My voice.")
        finish = pool.speak("One. Two.", self.fail, voice="narrator", complete=True)
        self.assertEqual(finish, Finish.LIMIT)
        self.assertEqual(budgets, [4096, 4096, 4094])

    def test_failed_save_can_be_retried_without_overwriting_a_take(self):
        pool = Pool([Source()], 0)
        self.addCleanup(pool.close)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "line.wav"
            with pool.reserve(), self.assertRaises(Busy):
                pool.save("Wait!", path)
            self.assertFalse(path.exists())
            with self.assertRaises(KeyError):
                pool.save("Wait!", path, voice="missing")
            aliases = [path.parent / ".." / path.parent.name / path.name]
            if os.name == "nt":
                aliases.extend(str(path) + suffix for suffix in (".", " ", "::$DATA"))
            for alias in aliases:
                with self.subTest(trace=alias), self.assertRaisesRegex(ValueError, "trace_path"):
                    pool.save("Wait!", path, trace_path=alias)
            self.assertFalse(path.exists())
            self.assertEqual(pool.save("Wait!", path), Finish.EOS)
            with self.assertRaises(FileExistsError):
                pool.save("Other line.", path)
            with wave.open(str(path)) as wav:
                self.assertEqual(wav.readframes(wav.getnframes()), b"1234abcd")

    def test_save_publishes_only_the_winning_take(self):
        class Writer(Source):
            def speak(self, text, sink, **opts):
                if text == "empty":
                    return Finish.EOS
                sink(b"1234")
                if text == "race":
                    path.write_bytes(b"other take")
                return Finish.CANCELLED if text == "cancel" else Finish.EOS

        pool = Pool([Writer()], 0)
        self.addCleanup(pool.close)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "line.wav"
            self.assertEqual(pool.save("cancel", path), Finish.CANCELLED)
            with self.assertRaises(RuntimeError):
                pool.save("empty", path)
            self.assertEqual(list(path.parent.iterdir()), [])
            with self.assertRaises(FileExistsError):
                pool.save("race", path)
            self.assertEqual(path.read_bytes(), b"other take")


class Admission(unittest.TestCase):
    def test_exit_cancels_queued_stream_before_lane_is_free(self):
        pool = Pool([Source()], 1)
        self.addCleanup(pool.close)

        def preview():
            with pool.stream("Wait!", wait_s=10) as packets:
                wait_count(pool, 1)
            return packets.finish

        with ThreadPoolExecutor(1) as workers, pool.reserve():
            self.assertEqual(workers.submit(preview).result(timeout=2), Finish.CANCELLED)
            self.assertEqual(pool.state()["waiting"], 0)
        with pool.stream("Wait!", cancelled=lambda: True) as packets:
            with self.assertRaises(ConnectionAbortedError):
                list(packets)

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

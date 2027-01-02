"""Local HTTP protocol tests with a deterministic, model-free PCM source."""

import base64
from contextlib import contextmanager, ExitStack
from http.client import HTTPConnection, IncompleteRead
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
from threading import Event, Thread
from tempfile import TemporaryDirectory
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.parse import quote
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from faster_drama3 import Busy, Error, Finish, Placement, Pool
from faster_drama3._workspace import Workspace
from faster_drama3._protocol import Problem
from faster_drama3.server import Server, _parser, _prepare_icl, _run, _warmup_mode


SPEECH = "/v1/audio/speech"
VOICES = "/v1/audio/voices"
BASE = dict(model="drama-3", voice="default", input="One, two.")
RAW = dict(BASE, response_format="pcm", sample_rate=44100)
SAMPLES = [round(12000 * math.sin(2 * math.pi * 880 * i / 44100)) for i in range(4096)]
PCM = struct.pack("<4096h", *SAMPLES)
SOXR = importlib.util.find_spec("soxr")
MP3 = importlib.util.find_spec("soundfile")


class Engine:
    """Only the server-facing SDK contract. No model files or device state."""

    capacity = 1

    def __init__(self):
        self.placement = SimpleNamespace(positions=512)
        self.recordings = {}
        self.calls = []
        self.pause = Event()
        self.pause.set()
        self.aborted = Event()
        self.failure = None

    def state(self):
        return dict(max_queue=1, retired=0, closed=False, active=0)

    def voices(self):
        return list(self.recordings)

    def register_voice(self, name, wav, transcript, *, wait_s, cancelled):
        self.recordings[name] = (wav, transcript)
        return {"id": name}

    def delete_voice(self, name):
        return self.recordings.pop(name, None) is not None

    def speak(self, text, sink, *, wait_s, cancelled, **settings):
        self.calls.append((text, wait_s, settings))
        if "voice" in settings and settings["voice"] not in self.recordings:
            raise KeyError
        if self.failure == "empty":
            return Finish.EOS
        if self.failure == "after":
            sink(PCM[:4096])
            raise Error("Internal details must not be sent")
        if self.failure == "timeout":
            time.sleep(0.05)
        elif self.failure:
            raise self.failure
        for packet in (PCM[:4096], PCM[4096:]):
            if cancelled():
                self.aborted.set()
                raise ConnectionAbortedError
            sink(packet)
            self.pause.wait(2)
        return Finish.LIMIT if "max_frames" in settings else Finish.EOS


@contextmanager
def serving(engine, **options):
    with Server(engine, **options) as server:
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        worker.start()
        try:
            yield server.server_port
        finally:
            if isinstance(engine, Engine):
                engine.pause.set()
            server.shutdown()
            worker.join()


def request(port, method="POST", path=SPEECH, body=None, **headers):
    client = HTTPConnection("127.0.0.1", port, timeout=3)
    try:
        if body is not None and not isinstance(body, bytes):
            body = json.dumps(body).encode()
        client.request(method, path, body, {"Content-Type": "application/json", **headers})
        with client.getresponse() as response:
            data = response.read()
            if response.getheader("Content-Type") == "application/json":
                data = json.loads(data)
            return response.status, response.headers, data
    finally:
        client.close()


class Protocol(unittest.TestCase):
    def setUp(self):
        self.engine = Engine()
        service = serving(self.engine)
        self.port = service.__enter__()
        self.addCleanup(service.__exit__, None, None, None)

    def call(self, *args, **kwargs):
        return request(self.port, *args, **kwargs)

    @unittest.skipUnless(MP3 and importlib.util.find_spec("numpy"), "Install server audio dependencies")
    def test_prepare_uses_active_context_and_preserves_original(self):
        from faster_drama3._audio import _wav
        audio = base64.b64encode(_wav(PCM * 100, 44100)).decode()
        recognized = []
        with TemporaryDirectory() as folder, serving(
                self.engine, preview_library=folder, transcriber=lambda wav: recognized.append(wav) or "clip") as port:
            def call(**body):
                return request(port, path="/preview/references", body=body, Origin=f"http://127.0.0.1:{port}")
            rec = call(action="save", name="voice", audio=audio, transcript="original")[2]
            for count, frames in [(1, 172), (2, 128)]:
                status, _, item = call(action="prepare", id=rec["id"], seconds=8, count=count)
                self.assertEqual(status, 200)
                self.assertEqual(item["transcript"], "clip")
                self.assertEqual(item["original"], "original")
                self.assertEqual(base64.b64decode(item["audio"]), recognized[-1])
                self.assertTrue(44 + frames * 3072 <= len(recognized[-1]) <= 44 + frames * 4096)
            self.assertEqual(call(action="read", id=rec["id"])[2]["audio"], audio)
            self.assertEqual(call(action="prepare", id=rec["id"], seconds=8, count=0)[0], 400)

            self.assertEqual(call(action="prepare", id=rec["id"], seconds=8, count=1)[1]["X-FD3-Reference-Cache"], "hit")
            self.assertEqual(len(recognized), 2)

    def test_prepare_priority_and_persistent_clip(self):
        from faster_drama3._audio import _wav
        audio = base64.b64encode(_wav(PCM * 100, 44100)).decode()
        started, release = Event(), Event()
        order = []

        def recognize(wav):
            order.append("clip" if len(wav) < len(PCM)*100 else "background")
            if len(order) == 1:
                started.set()
                release.wait(2)
            return "recognized"

        def call(**body):
            status, headers, result = request(port, path="/preview/references", body=body,
                                              Origin=f"http://127.0.0.1:{port}")
            self.assertEqual(status, 200, result.get("error"))
            return result

        with TemporaryDirectory() as folder:
            with serving(self.engine, preview_library=folder, transcriber=recognize) as port:
                key = call(action="save", name="speaker", audio=audio, transcript="original")["id"]
                call(action="enqueue", name="a", audio=audio)
                self.assertTrue(started.wait(1))
                call(action="enqueue", name="b", audio=audio)
                results = []
                def prepare():
                    results.append(call(action="prepare", id=key, seconds=6, count=1))
                workers = [Thread(target=prepare) for _ in range(2)]
                for worker in workers:
                    worker.start()
                time.sleep(.1)
                release.set()
                for worker in workers:
                    worker.join(3)
                self.assertEqual(len(results), 2)
                self.assertEqual(results[0], results[1])
                for _ in range(100):
                    if len(order) == 3:
                        break
                    time.sleep(.01)
                self.assertEqual(order, ["background", "clip", "background"])
            with serving(self.engine, preview_library=folder, transcriber=recognize) as port:
                call(action="edit", id=key, transcript="corrected")
                cached = call(action="prepare", id=key, seconds=6, count=1)
                self.assertEqual(cached, dict(results[0], original="corrected"))
                self.assertEqual(len(order), 3)

    def test_preview_clip_handles(self):
        output = io.BytesIO()
        with wave.open(output, "wb") as wav:
            wav.setparams((1, 2, 44100, 0, "NONE", ""))
            wav.writeframes(PCM)
        with TemporaryDirectory() as tmp:
            with serving(self.engine, preview_library=tmp) as port:
                def call(**body):
                    return request(port, path="/preview/references", body=body, Origin=f"http://127.0.0.1:{port}")
                _, _, rec = call(action="save", name="voice", transcript="test",
                                 audio=base64.b64encode(output.getvalue()).decode())
                _, headers, _ = call(action="prepare", id=rec["id"], seconds=8, count=1)
                origin = f"http://127.0.0.1:{port}"
                handle = headers["X-FD3-Clip"]
                named = dict(audio=handle, transcript="alternate transcript")
                self.assertEqual(request(port, body=dict(RAW, references=[named]), Origin=origin)[0], 200)
                self.assertEqual(self.engine.calls[-1][2]["references"],
                                 ((output.getvalue(), named["transcript"]),))
                named["audio"] = "@expired"
                self.assertEqual(request(port, body=dict(RAW, references=[named]), Origin=origin)[0], 409)
                self.assertEqual(self.call(body=dict(RAW, references=[named]))[0], 400)
                self.assertEqual(len(self.engine.calls), 1)

    def test_long_reference_only_skips_speculative_encoding(self):
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav:
            wav.setparams((1, 2, 44100, 0, "NONE", ""))
            wav.writeframes(b"\x10\x01" * (192 * 2048 + 1))
        ref = dict(audio=base64.b64encode(buf.getvalue()).decode(), transcript="hello")
        body = dict(BASE, response_format="pcm", sample_rate=44100, references=[ref], max_frames=1)
        with TemporaryDirectory() as folder, serving(self.engine, preview_library=folder) as port:
            self.assertEqual(request(port, body=body, **{"X-FD3-Warmup": "1"})[0], 204)
            self.assertFalse(self.engine.calls)
            self.assertEqual(request(port, body=body)[0], 200)
            self.assertEqual(len(self.engine.calls), 1)

    def test_admission_default_and_explicit_opt_out(self):
        for body, wait in ((RAW, 10.0), (dict(RAW, wait_ms=0), 0.0),
                           (dict(RAW, params=dict(wait_ms=250)), .25), (dict(input="Hi"), 0.0)):
            self.assertEqual(self.call(body=body)[0], 200)
            self.assertEqual(self.engine.calls[-1][1], wait)
        self.engine.failure = Busy("No free lane")
        status, headers, body = self.call(body=RAW)
        self.assertEqual((status, headers["Retry-After"], body["error"]["code"]), (503, "1", "busy"))
        with self.assertRaises(ValueError):
            Server(self.engine, queue_wait_ms=60001)

    def test_server_queue_cap(self):
        for cap in (0, 150):
            with serving(self.engine, max_queue_wait_ms=cap) as port:
                state = request(port, "GET", "/health")[2]
                self.assertEqual((state["queue_wait_ms"], state["max_queue_wait_ms"]), (cap, cap))
                for body, wait in ((RAW, cap), (dict(RAW, wait_ms=60000), cap),
                                   (dict(RAW, params=dict(wait_ms=50)), min(cap, 50)),
                                   (dict(input="Hi", wait_ms=60000), cap)):
                    self.assertEqual(request(port, body=body)[0], 200)
                    self.assertEqual(self.engine.calls[-1][1], wait / 1000)
        for cap in (-1, 60001, True):
            with self.assertRaises(ValueError):
                Server(self.engine, max_queue_wait_ms=cap)

    def test_pool_queue_disconnect_and_distinct_timeouts(self):
        lane = SimpleNamespace(placement=Placement(128, 1, 0, False, 0, 0, 0, 0),
                               reusable=True, _reset_conditioning=lambda: None,
                               prompt_rows=lambda text: 32, close=lambda: None)
        pool = Pool([lane], 1)
        self.addCleanup(pool.close)

        def wait_for(count):
            deadline = time.monotonic() + 2
            while pool.state()["waiting"] != count and time.monotonic() < deadline:
                time.sleep(0.005)
            self.assertEqual(pool.state()["waiting"], count)

        with Server(pool, max_queue_wait_ms=500) as server, pool.reserve():
            worker = Thread(target=server.serve_forever, args=(0.01,))
            worker.start()
            port = server.server_port
            try:
                client = HTTPConnection("127.0.0.1", port, timeout=2)
                try:
                    client.request("POST", SPEECH, json.dumps(dict(RAW, wait_ms=5000)),
                                   {"Content-Type": "application/json"})
                    wait_for(1)
                    self.assertEqual(request(port, body=dict(RAW, wait_ms=5000))[0], 503)
                finally:
                    client.close()
                wait_for(0)
                status, headers, body = request(port, body=dict(RAW, wait_ms=60000))
                self.assertEqual((status, headers["Retry-After"], body["error"]["code"]), (503, "1", "busy"))
                self.assertEqual(pool.state()["waiting"], 0)
                for wait, total, status in ((10, 5000, 503), (5000, 20, 504)):
                    body = dict(RAW, wait_ms=wait, timeout_ms=total)
                    self.assertEqual(request(port, body=body)[0], status)
                    self.assertEqual(pool.state()["waiting"], 0)
            finally:
                server.shutdown()
                worker.join(2)
        self.assertEqual(pool.state()["active"], 0)
        self.assertEqual(server.disconnects, 1)

    @unittest.skipUnless(os.name == "nt" and MP3, "Windows managed server with audio extra")
    def test_first_mp3_with_live_parent(self):
        # A fresh interpreter matters. Importing NumPy before starting the
        # watcher hides the Windows pipe/DLL initialization deadlock.
        child = """
import os, sys
sys.path.insert(0, os.getcwd())
from http_service import Engine, Server, BASE, request, Thread, time
with Server(Engine()) as server:
    server.watch_stdin(0)
    worker = Thread(target=server.serve_forever, args=(0.01,))
    worker.start()
    try:
        time.sleep(0.1)
        status, headers, audio = request(server.server_port, body=BASE)
        assert status == 200 and headers['Content-Type'] == 'audio/mpeg' and audio
        assert request(server.server_port, 'GET', '/health')[0] == 200
    finally:
        server.shutdown()
        worker.join(2)
"""
        with subprocess.Popen([sys.executable, "-B", "-c", child], stdin=subprocess.PIPE,
                              cwd=Path(__file__).resolve().parent) as proc:
            try:
                self.assertEqual(proc.wait(timeout=15), 0)
            except subprocess.TimeoutExpired:
                proc.kill()
                self.fail("First MP3 request blocked while parent pipe was open")

    def test_parent_pipe_close(self):
        with Server(self.engine) as server:
            read_fd, write_fd = os.pipe()
            try:
                with os.fdopen(write_fd, "wb", buffering=0) as writer:
                    server.watch_stdin(read_fd)
                    writer.write(b"parent still running")
                    worker = Thread(target=server.serve_forever, args=(0.01,))
                    worker.start()
                    self.assertEqual(request(server.server_port, "GET", "/health")[0], 200)
                worker.join(2)
                self.assertFalse(worker.is_alive())
            finally:
                server.shutdown()
                os.close(read_fd)

    def test_startup_exposes_preview_without_admitting_requests(self):
        with Server(None, startup_slots=3) as server:
            worker = Thread(target=server.serve_forever, kwargs={"poll_interval": .01})
            worker.start()
            try:
                port = server.server_port
                instance = server.instance_id
                self.assertEqual(request(port, "GET", "/")[0], 200)
                self.assertEqual(request(port, "GET", VOICES)[2]["voices"][0]["id"], "default")
                for mode in ("calibration", "prefault"):
                    if mode == "prefault":
                        server.pool = self.engine
                        server.warmup = dict(phase="warming", mode=mode)
                    code, headers, state = request(port, "GET", "/health")
                    self.assertEqual((code, state["ready"], state["instance_id"]), (503, False, instance))
                    self.assertEqual(state["warmup"], dict(phase="warming", mode=mode))
                    self.assertEqual(headers["Retry-After"], "1")
                    for verb, path in (("POST", SPEECH), ("POST", "/preview/residency"),
                                       ("PUT", VOICES + "/tester"), ("DELETE", VOICES + "/tester")):
                        payload = dict(RAW, references=[{"audio": "x" * 512000}]) if path == SPEECH else RAW
                        code, headers, problem = request(port, verb, path, payload)
                        self.assertEqual((code, headers["Retry-After"], problem["error"]["code"]),
                                         (503, "1", "warming_up"))
                self.assertFalse(self.engine.calls)
                server.warmup = dict(phase="ready", mode="prefault", elapsed_ms=20)
                state = request(port, "GET", "/health")[2]
                self.assertTrue(state["ready"])
                self.assertEqual(state["warmup"]["elapsed_ms"], 20)
                self.assertEqual(request(port, body=RAW)[2], PCM)
            finally:
                server.shutdown()
                worker.join()

    def test_startup_policy_and_legacy_fallback(self):
        plan = SimpleNamespace(device="cuda", slots=11, expert_format="Q4_K")
        pool = SimpleNamespace(placement=plan)
        with patch.dict(os.environ, {"FD3_SSD_MAPPED": "0", "FD3_SSD_DIR": ""}), \
                patch("faster_drama3.server._prefault_room", return_value=True) as room:
            def mode(**kw):
                return _warmup_mode(pool, kw.get("mode", "auto"), kw.get("preload", False),
                                    kw.get("idle_s"), kw.get("cache"))
            self.assertEqual(mode(), "prefault")
            for opts in (dict(mode="off"), dict(cache=0), dict(cache=128), dict(idle_s=0)):
                self.assertEqual(mode(**opts), "off")
            for opts in (dict(mode="prefix"), dict(preload=True)):
                self.assertEqual(mode(**opts), "prefix")
            with patch.dict(os.environ, {"FD3_SSD_MAPPED": "1"}):
                self.assertEqual(mode(), "prefix")
            with patch.object(plan, "expert_format", "Q8_0"):
                self.assertEqual(mode(), "prefix")
            with patch.object(plan, "slots", 256):
                self.assertEqual(mode(), "prefix")
            room.return_value = False
            self.assertEqual(mode(), "prefix")
            plan.device = "cpu"
            self.assertEqual(mode(), "off")

        lane = Mock(reusable=True)

        @contextmanager
        def reserve():
            yield lane

        pool.reserve = reserve
        lane._lib = object()
        self.assertEqual(_prepare_icl(pool, "prefix"), "off")
        lane.warmup_icl.assert_not_called()
        lane._lib = SimpleNamespace(fd3_warmup_icl=True)
        lane.warmup_icl.side_effect = [Error("memory pressure"), None]
        self.assertEqual(_prepare_icl(pool, "prefault"), "prefix")
        self.assertEqual([c.kwargs for c in lane.warmup_icl.call_args_list], [{"prefault": True}, {}])
        lane.warmup_icl.side_effect = Error("incompatible")
        self.assertEqual(_prepare_icl(pool, "prefix"), "off")
        lane.reusable = False
        with self.assertRaises(Error):
            _prepare_icl(pool, "prefault")

    def test_startup_does_not_accept_connections_before_voice_registration(self):
        # TCP connects placed on the listen backlog during WAV encoding
        # can time out long before a handler serves the first health check.
        args = _parser().parse_args(["-m", "model", "--voices-dir", "voices"])
        with patch("faster_drama3.server._open_pool") as opening, \
                patch("faster_drama3.server.Server") as listener:
            pool = opening.return_value.__enter__.return_value
            pool.load_voices.side_effect = ValueError("invalid recording")
            with self.assertRaisesRegex(ValueError, "invalid recording"):
                _run(vars(args))
            pool.load_voices.assert_called_once_with("voices")
            listener.assert_not_called()
            opening.return_value.__exit__.assert_called_once()

    def test_release_on_return_does_not_park_warmup_memory(self):
        for seconds in (None, "0", "3"):
            opts = ["--idle-seconds", seconds] if seconds else []
            args = _parser().parse_args(["-m", "model", "--voices-dir", "voices", *opts])
            with patch("faster_drama3.server._open_pool") as opening, \
                    patch("faster_drama3.server.Server") as listener:
                pool = opening.return_value.__enter__.return_value
                pool.state.return_value = {}
                listener.return_value.__enter__.return_value.server_port = 8000
                _run(vars(args))
                pool.load_voices.assert_called_once_with("voices")
                self.assertEqual(pool.suspend.call_count, int(seconds == "0"))
                self.assertEqual(listener.call_args.kwargs["idle_control"], seconds is None)

    def test_cli(self):
        args = _parser().parse_args(["-m", "model", "--vram", "4G", "--voices-dir", "voices"])
        self.assertEqual((args.model, args.vram_mib, args.cache_mib, args.voices_dir),
                         ("model", 4096, None, "voices"))
        args = _parser().parse_args(["--model", "model", "--vram-mib", "6144"])
        self.assertEqual(args.vram_mib, 6144)
        for options in (["--idle-seconds", "0"], ["--vram", "4G"],
                        ["--cache-mib", "0"], ["--compact-tower"]):
            cpu = _parser().parse_args(["-m", "model", "--device", "cpu", *options])
            with self.assertRaises(ValueError):
                _run(vars(cpu))
        for options in ([], ["--device", "cpu", "--sessions", "2"]):
            burst = _parser().parse_args(["-m", "model", "--burst-after-ms", "1", *options])
            with self.assertRaisesRegex(ValueError, "burst-after-ms"):
                _run(vars(burst))
        invalid = _parser().parse_args(["-m", "model", "--max-queue-wait-ms", "60001"])
        with self.assertRaisesRegex(ValueError, "max-queue-wait-ms"):
            _run(vars(invalid))
        idle = _parser().parse_args(["-m", "model", "--idle-seconds", "0"])
        self.assertEqual((idle.device, idle.idle_s), ("cuda", 0))

    def test_discovery_and_loopback(self):
        status, _, state = self.call("GET", "/health")
        self.assertEqual((status, state["service"], state["api_version"], state["ready"]),
                         (200, "faster-drama3", 1, True))
        self.assertEqual(state["instance_id"], self.call("GET", "/health")[2]["instance_id"])
        with Server(self.engine) as second:
            self.assertNotEqual(state["instance_id"], second.instance_id)
        self.assertEqual(self.call("GET", "/v1/models")[2]["data"][0]["id"], BASE["model"])
        self.assertEqual(self.call("GET", "/v1/audio/models")[2]["models"][0]["id"], BASE["model"])
        self.assertEqual(self.call("GET", VOICES)[2]["voices"], [dict(id="default", name="default")])
        for headers in ({"Host": "other.invalid"}, {"Origin": "null"}):
            self.assertEqual(self.call(body=RAW, **headers)[0], 403)
        self.assertEqual(self.call("GET", "/unknown")[0], 404)
        self.assertFalse(self.engine.calls)

    @unittest.skipUnless(MP3 and importlib.util.find_spec("numpy"), "Install server audio dependencies")
    def test_preview_library_is_local_explicit_and_survives_port_change(self):
        path = "/preview/references"
        self.assertEqual(self.call(path=path, body={"action": "list"})[0], 404)
        output = io.BytesIO()
        with wave.open(output, "wb") as wav:
            wav.setparams((1, 2, 44100, 0, "NONE", ""))
            wav.writeframes(PCM)
        clip = dict(audio=base64.b64encode(output.getvalue()).decode(), transcript="测试。")
        save = dict(action="save", name="旁白 · 开心", **clip)
        with TemporaryDirectory() as tmp:
            with serving(self.engine, preview_library=tmp) as port:
                origin = f"http://127.0.0.1:{port}"
                self.assertIn(b"desk.js", request(port, "GET", "/")[2])
                self.assertEqual(request(port, "GET", VOICES)[1]["X-FD3-References"], "1")
                self.assertEqual(request(port, "GET", path)[0], 404)
                self.assertEqual(request(port, path=path, body=save)[0], 403)
                self.assertEqual(request(port, path=path, body=save, Origin="null")[0], 403)
                for bad in (dict(name=" "), dict(transcript=""), dict(audio="AA=="), dict(file="path")):
                    self.assertEqual(request(port, path=path, body=save | bad, Origin=origin)[0], 400)
                status, _, rec = request(port, path=path, body=save, Origin=origin)
                self.assertEqual((status, rec["name"]), (200, save["name"]))
                self.assertEqual(request(port, path=path, body=save, Origin=origin)[0], 409)
            with serving(self.engine, preview_library=tmp) as port:
                def call(**body):
                    return request(port, path=path, body=body, Origin=f"http://127.0.0.1:{port}")

                self.assertEqual(call(action="list")[2], {"items": [rec]})
                self.assertEqual(call(action="read", id=rec["id"])[2], clip)
                ready = call(action="prepare", id=rec["id"], seconds=8, count=1)[2]
                self.assertEqual(ready, dict(clip, original=clip["transcript"]))
                status, headers, data = call(action="audio", id=rec["id"])
                self.assertEqual((status, headers["Content-Type"]), (200, "audio/wav"))
                self.assertEqual(data, base64.b64decode(clip["audio"]))
                self.assertEqual(call(action="progress", ids=[])[0], 400)
                self.assertEqual(call(action="progress", ids=[rec["id"]])[2]["items"][0]["id"], rec["id"])
                info = dict(action="metadata", id=rec["id"])
                for bad in (dict(starred=1), dict(tags="x"*161, note=""), dict(tags="", note=[])):
                    self.assertEqual(call(**info, **bad)[0], 400)
                self.assertEqual(call(**info, starred=True)[0], 200)
                self.assertEqual(call(**info, tags="轻快", note="开头有笑声")[0], 200)
                catalog = call(action="catalog")[2]["items"][0]
                self.assertEqual((catalog["starred"], catalog["tags"], catalog["note"]), (True, "轻快", "开头有笑声"))
                self.assertEqual(call(action="read", id=rec["id"])[2], clip)
                palette = dict(action="palette", kind="reference", version=0, changes={"轻快": "清晰"},
                               groups=[dict(name="分类", items=[dict(name="清晰", token="清晰")])])
                self.assertEqual(call(**palette, affected={})[0], 409)
                affected = {rec["id"]: "轻快"}
                self.assertEqual(call(**dict(palette, kind="expression"), affected=affected)[0], 400)
                self.assertEqual(call(**palette, affected=affected)[2]["updated"], {rec["id"]: "清晰"})
                self.assertEqual(call(**palette, affected=affected)[0], 409)
                self.assertEqual(call(**info, tags="轻快", note="", previous=["轻快", "开头有笑声"])[0], 409)
                self.assertEqual(call(action="palette", kind="expression")[2]["version"], 0)
                self.assertEqual(call(action="read", id=rec["id"])[2], clip)
                self.assertEqual(call(**(save | {"name": "other", "filename": "../a.wav"}))[0], 400)
                extra = call(**(save | {"name": "other", "filename": "test.wav"}))[2]["id"]
                self.assertEqual(call(action="catalog")[2]["items"][0]["filename"], "test.wav")
                def combine(ids):
                    return call(action="combine", id=rec["id"], clips=ids)[0]
                params = dict(temperature=0.8, top_k=40, top_p=0.75)
                voice = dict(action="save_preset", name="开场", refs=[extra, rec["id"]], sampling=params)
                for invalid in ({"name": " "}, {"refs": []}, {"refs": [extra, extra]},
                                {"sampling": dict(params, top_k=0)}, {"sampling": {"seed": 1}}):
                    self.assertEqual(call(**(voice | invalid))[0], 400)
                self.assertEqual(call(**dict(voice, refs=["0"*32]))[0], 404)
                preset = call(**voice)[2]
                self.assertEqual(call(**voice)[0], 409)
                self.assertEqual(call(action="presets")[2]["items"], [preset])
                self.assertEqual(preset["refs"], voice["refs"])
                self.assertEqual(preset["sampling"], params)
                update = dict(voice, id=preset["id"], refs=[extra], sampling=None)
                self.assertEqual(call(**dict(update, name="其他"))[0], 404)
                self.assertEqual(call(**dict(update, id=""))[0], 400)
                self.assertEqual(call(**update)[2], dict(preset, refs=[extra], sampling=None))
                self.assertEqual(len(call(action="presets")[2]["items"]), 1)
                self.assertEqual(call(action="forget_preset", id=preset["id"])[0], 200)
                self.assertEqual(call(action="presets")[2]["items"], [])
                self.assertEqual(call(**dict(voice, sampling=None))[0], 200)
                self.assertEqual(combine([extra]), 200)
                self.assertEqual(call(action="list")[2]["items"][-1], dict(rec, extra=1))
                self.assertEqual(combine([extra, extra]), 400)
                self.assertEqual(combine([rec["id"]]), 400)
                self.assertEqual(combine(["0" * 32]), 404)
                self.assertEqual(call(action="read", id=rec["id"])[2]["clips"], [extra])
                tagged = "<|speaker:1|> [开心] 测试。"
                for invalid in (" ", None, "x" * 32769):
                    self.assertEqual(call(action="edit", id=extra, transcript=invalid)[0], 400)
                self.assertEqual(call(action="edit", id=extra, transcript=tagged)[0], 200)
                self.assertEqual(call(action="read", id=extra)[2], dict(clip, transcript=tagged))
                self.assertEqual(call(action="read", id=rec["id"])[2]["clips"], [extra])
                self.assertEqual(call(action="remove", id=extra)[0], 200)
                self.assertEqual(call(action="edit", id=extra, transcript=tagged)[0], 404)
                self.assertEqual(call(action="read", id=rec["id"])[2], clip)
                self.assertEqual(call(action="presets")[2]["items"], [])
                self.assertEqual(call(action="remove", id=rec["id"])[0], 200)
                self.assertEqual(call(action="read", id=rec["id"])[0], 404)
                self.assertEqual(call(action="list")[2], {"items": []})
        self.assertFalse(self.engine.calls)
        self.assertFalse(self.engine.voices())

    def test_background_import_keeps_manual_edits_and_resumes(self):
        output = io.BytesIO()
        with wave.open(output, "wb") as wav:
            wav.setparams((1, 2, 44100, 0, "NONE", ""))
            wav.writeframes(PCM)
        data = base64.b64encode(output.getvalue()).decode()
        started, release = Event(), Event()

        def recognize(wav):
            started.set()
            release.wait(2)
            return "automatic"

        def call(**body):
            code, _, result = request(port, path="/preview/references", body=body,
                                      Origin=f"http://127.0.0.1:{port}")
            self.assertEqual(code, 200)
            return result

        with TemporaryDirectory() as tmp:
            with serving(self.engine, preview_library=tmp, transcriber=recognize) as port:
                key = call(action="enqueue", name="p", audio=data)["id"]
                self.assertTrue(started.wait(1))
                self.assertEqual(call(action="read", id=key)["audio"], data)
                call(action="edit", id=key, transcript="manual")
                release.set()
            with serving(self.engine, preview_library=tmp, transcriber=recognize) as port:
                self.assertEqual(call(action="catalog")["items"][0]["transcript"], "manual")
                call(action="enqueue", name="q", audio=data)
                for _ in range(100):
                    if call(action="catalog")["items"][0]["transcript"] == "automatic":
                        break
                    time.sleep(.01)
                else:
                    self.fail("no background transcription")

    def test_pause_import_resume_and_preserve_edits(self):
        def audio(frames):
            out = io.BytesIO()
            with wave.open(out, "wb") as wav:
                wav.setparams((1, 2, 44100, 0, "NONE", ""))
                wav.writeframes(frames)
            return base64.b64encode(out.getvalue()).decode()

        started, release, second = Event(), Event(), Event()
        calls = []

        def recognize(wav):
            calls.append(wav)
            if len(calls) == 1:
                started.set()
                release.wait(5)
            else:
                second.set()
            return "auto"

        def call(status=200, **body):
            code, _, result = request(port, path="/preview/references", body=body,
                                      Origin=f"http://127.0.0.1:{port}")
            self.assertEqual(code, status, result)
            return result

        with TemporaryDirectory() as tmp, serving(self.engine, preview_library=tmp, transcriber=recognize) as port:
            clip = dict(action="enqueue", audio=audio(PCM), source_sha256="a"*64)
            key = call(name="a", **clip)["id"]
            self.assertTrue(started.wait(2))
            call(action="transcription", paused=True)
            call(action="edit", id=key, transcript="manual")
            other = call(name="b", **clip)["id"]
            self.assertEqual(call(name="b", **clip)["id"], other)
            self.assertEqual(call(name="a", **clip)["transcript"], "manual")
            call(409, name="b", **dict(clip, audio=audio(PCM*2)))
            release.set()
            self.assertTrue(call(action="catalog")["paused"])
            self.assertFalse(second.wait(.15))
            call(action="transcription", paused=False)
            self.assertTrue(second.wait(2))
            for _ in range(100):
                rows = call(action="catalog")["items"]
                if rows[0]["transcript"]:
                    break
                time.sleep(.01)
            self.assertEqual([r["transcript"] for r in rows], ["auto", "manual"])
            self.assertEqual(len(calls), 2)

    def test_engine_controls_require_local_origin_and_idle_workspace(self):
        args = dict(device="cuda", model="drama3-Q4_K.gguf", sessions=1, elastic=True,
                    vram_mib=0, positions=512)
        with ExitStack() as stack, Server(self.engine, preview_library=".") as server:
            self.engine._elastic = True
            self.engine.placement = SimpleNamespace(slots=40)
            self.engine.resize = Mock()
            self.engine.state = lambda: dict(residency={"phase": "resident"})
            w = Workspace(args, stack, Mock(), Mock())
            server.workspace = w
            port = server.server_port
            worker = Thread(target=server.serve_forever, kwargs={"poll_interval": .01})
            worker.start()
            try:
                def call(body, origin=None):
                    headers = {"Origin": origin} if origin else {}
                    return request(port, path="/preview/engine", body=body, **headers)[0]

                origin = f"http://127.0.0.1:{port}"
                self.assertEqual(call({"action": "open_models"}), 403)
                self.assertEqual(call({"action": "open_models", "path": "."}, origin), 400)
                self.assertEqual(call({"action": "scan"}, origin), 200)
                if os.name == "nt":
                    with patch("os.startfile") as opened:
                        self.assertEqual(call({"action": "open_models"}, origin), 200)
                        opened.assert_called_once_with(str(w.initial.parent))
                self.assertEqual(call({"batch": 2}), 403)
                self.assertEqual(call({"batch": 2}, "http://example.com"), 403)
                self.assertEqual(call({"batch": True}, origin), 400)
                self.assertEqual(call(dict(w.selection, model="../evil.gguf"), origin), 400)
                self.assertEqual(call({"batch": 5}, origin), 200)
                self.engine.resize.assert_called_once_with(2)
                with w.use():
                    self.assertEqual(call(dict(w.selection, vram=4096), origin), 503)
                w.open_pool.assert_not_called()
            finally:
                server.shutdown()
                worker.join()

    def test_model_swap_rollback(self):
        args = dict(device="cuda", model="drama3-Q4_K.gguf", sessions=1, elastic=True,
                    vram_mib=0, positions=512)
        loads = []

        @contextmanager
        def opening(config):
            loads.append(config["vram_mib"])
            if config["vram_mib"] == 1:
                raise Error("bad budget")
            engine = Engine()
            engine._elastic = config.get("elastic", False)
            engine.state = lambda: dict(closed=False, residency={"idle_s": None})
            yield engine

        with ExitStack() as stack:
            server = SimpleNamespace(pool=stack.enter_context(opening(args)))
            w = Workspace(args, stack, opening, Mock(return_value="prefix"))
            with self.assertRaises(Problem):
                w.apply(server, dict(w.selection, vram=1))
            self.assertEqual(loads, [0, 1, 0])
            self.assertEqual(w.selection["vram"], 0)
            self.assertEqual(server.warmup["phase"], "ready")
            result = w.apply(server, dict(w.selection, device="cpu", parallel=1))
            self.assertFalse(result["elastic"])
            self.assertFalse(server.idle_control)

    def test_silent_preview_has_one_bounded_retry(self):
        from faster_drama3._audio import SilentStart
        seeds = []
        def speak(text, sink, **options):
            seeds.append(options["seed"])
            if options.get("_guard") and (text == "silent" or len(seeds) == 1):
                raise SilentStart()
            sink(PCM)
            return Finish.EOS
        self.engine.speak = speak
        with TemporaryDirectory() as folder, serving(self.engine, preview_library=folder) as port:
            flags = {"X-FD3-Guard":"1", "X-FD3-Seed-Step":"3", "X-FD3-Complete":"1",
                     "X-FD3-Progressive":"1", "Origin":f"http://127.0.0.1:{port}"}
            status, headers, data = request(port, body=dict(RAW,seed=17), **flags)
            self.assertEqual((status, data, headers["X-FD3-Retry-Seed"]), (200, PCM, "20"))
            self.assertEqual(seeds, [17,20])
            status, _, data = request(port, body=dict(RAW,input="silent",seed=4294967295), **flags)
            self.assertEqual((status, data["error"]["code"]), (422, "silent_start"))
            self.assertEqual(seeds[2:], [4294967295,2])
            flags["X-FD3-Guard"] = "stop"
            for live in ("0", "1"):
                flags["X-FD3-Progressive"] = live
                seeds.clear()
                status, headers, data = request(port, body=dict(RAW,input="silent",seed=17), **flags)
                self.assertEqual((status, data["error"]["code"]), (422, "silent_start"))
                self.assertNotIn("X-FD3-Retry-Seed", headers)
                self.assertEqual(seeds, [17])

    def test_preview_assets(self):
        for path, mime in (("/", "text/html"), ("/desk.css", "text/css"), ("/preview.css", "text/css"),
                           ("/LICENSE-speech.txt", "text/plain"),
                           *((f"/{name}.js", "text/javascript")
                             for name in ("desk", "production", "cue-tags", "speech-engine", "history", "timing", "upload",
                                          "preview", "voice-warmup", "studio", "recordings", "workbench", "pcm", "player", "waveform", "wav"))):
            status, headers, data = self.call("GET", path)
            self.assertEqual((status, headers.get_content_type()), (200, mime))
            self.assertTrue(data)
            self.assertEqual(headers["X-Content-Type-Options"], "nosniff")
            self.assertIn("frame-ancestors 'none'", headers["Content-Security-Policy"])
            self.assertIsNone(headers.get("Access-Control-Allow-Origin"))
        for path in ("/server.py", "/../server.py", "/%2e%2e/server.py", "/preview.js/.."):
            self.assertEqual(self.call("GET", path)[0], 404)
        self.assertFalse(self.engine.calls)

    def test_preview_origin(self):
        for host in ("localhost", "127.0.0.1"):
            authority = f"{host}:{self.port}"
            local = {"Host": authority, "Origin": "http://" + authority}
            self.assertEqual(self.call("GET", "/preview.js", **local)[0], 200)
            self.assertEqual(self.call("GET", VOICES, **local)[0], 200)
            self.assertEqual(self.call(body=RAW, **local)[2], PCM)
            self.assertEqual(self.call("PUT", VOICES + "/name", body={}, **local)[0], 403)
            self.assertEqual(self.call("DELETE", VOICES + "/name", **local)[0], 403)
        for origin in ("null", "https://example.com", f"http://localhost:{self.port}",
                       f"http://127.0.0.1:{self.port + 1}", f"http://127.0.0.1:{self.port}/"):
            self.assertEqual(self.call(body=RAW, Origin=origin)[0], 403)
        self.assertEqual(len(self.engine.calls), 2)

    def test_preview_rejection_with_separate_header_and_body_writes(self):
        for _ in range(12):
            client = HTTPConnection("127.0.0.1", self.port, timeout=2)
            try:
                client.putrequest("POST", "/preview/residency")
                client.putheader("Origin", "null")
                client.putheader("Content-Type", "application/json")
                client.putheader("Content-Length", "2")
                client.endheaders()
                client.send(b"{}")
                with client.getresponse() as response:
                    self.assertEqual(response.status, 403)
                    self.assertEqual(json.loads(response.read())["error"]["code"], "forbidden")
            finally:
                client.close()

    def test_preview_idle_policy_and_restore(self):
        path = "/preview/residency"
        self.assertEqual(self.call(path=path, body={"resident": False})[0], 403)

        def lanes():
            return [SimpleNamespace(placement=Placement(128, 1, 0, False, 0, 0, 0, 0),
                                    reusable=True, _reset_conditioning=lambda: None, close=lambda: None)]

        pool = Pool(lanes(), 1)
        self.addCleanup(pool.close)
        pool._manage(None, lanes, None)
        with serving(pool, idle_control=True) as port:
            origin = f"http://127.0.0.1:{port}"
            state = request(port, "GET", "/health", Origin=origin)[2]
            self.assertTrue(state["idle_control"])
            self.assertIsNone(state["residency"]["idle_s"])
            self.assertEqual(request(port, path=path, body={"resident": False}, Origin="null")[0], 403)
            for invalid in ({}, {"resident": 1}, {"resident": True, "other": 1}):
                self.assertEqual(request(port, path=path, body=invalid, Origin=origin)[0], 400)
            self.assertIsNone(pool.state()["residency"]["idle_s"])
            with pool.reserve():
                status, _, state = request(port, path=path, body={"resident": False}, Origin=origin)
                self.assertEqual((status, state["idle_s"], state["phase"]), (200, 60, "resident"))
            self.assertTrue(pool.suspend())
            status, _, state = request(port, path=path, body={"resident": True}, Origin=origin)
            self.assertEqual((status, state["idle_s"], state["phase"], state["restores"]),
                             (200, None, "resident", 1))

    def test_transcription_is_opt_in_and_separate_from_speech(self):
        path = "/preview/transcribe"
        job = {"audio": base64.b64encode(b"example").decode()}
        self.assertNotIn("X-FD3-ASR", self.call("GET", VOICES)[1])
        self.assertEqual(self.call(path=path, body=job)[0], 404)
        calls = []

        def transcribe(wav):
            calls.append(wav)
            return "Good morning."

        with serving(self.engine, transcriber=transcribe) as port:
            local = {"Origin": f"http://127.0.0.1:{port}"}
            self.assertEqual(request(port, "GET", VOICES, **local)[1]["X-FD3-ASR"], "SenseVoiceSmall")
            self.assertEqual(request(port, path=path, body=job, Origin="null")[0], 403)
            for invalid in ({}, {"audio": "!"}, dict(job, path="wav"), dict(job, transcript="x")):
                self.assertEqual(request(port, path=path, body=invalid, **local)[0], 400)
            # Enabling the preview helper must not relax ICL request validation.
            self.assertEqual(request(port, body=dict(RAW, references=[dict(job, transcript="")]))[0], 400)
            self.assertFalse(calls)
            status, _, result = request(port, path=path, body=job, **local)
            self.assertEqual((status, result, calls), (200, {"text": "Good morning."}, [b"example"]))
            self.assertFalse(self.engine.calls)

    def test_transcriber_recovers_after_failure(self):
        path = "/preview/transcribe"
        job = {"audio": "AA=="}
        results = iter([ValueError(), RuntimeError("private"), "", "done"])

        def transcribe(wav):
            value = next(results)
            if isinstance(value, Exception):
                raise value
            return value

        with serving(self.engine, transcriber=transcribe) as port:
            for expected in (400, 500, 400, 200):
                status, _, result = request(port, path=path, body=job)
                self.assertEqual(status, expected)
                self.assertNotIn("private", str(result))

    def test_transcription_has_an_independent_slot(self):
        with Server(self.engine, transcriber=lambda wav: "hi") as server:
            worker = Thread(target=server.serve_forever, args=(0.01,))
            worker.start()
            try:
                with server.asr_lock:
                    self.assertEqual(request(server.server_port, path="/preview/transcribe",
                                             body={"audio": "AA=="})[0], 503)
                    self.assertEqual(request(server.server_port, body=RAW)[2], PCM)
            finally:
                server.shutdown()
                worker.join()

    @unittest.skipUnless(MP3 and importlib.util.find_spec("numpy"), "Install server audio dependencies")
    def test_reference_input_guard_and_empty_recognition(self):
        from faster_drama3 import _asr

        def recording(samples, rate=16000):
            output = io.BytesIO()
            with wave.open(output, "wb") as wav:
                wav.setparams((1, 2, rate, 0, "NONE", ""))
                wav.writeframes(samples)
            return output.getvalue()

        with patch.object(_asr, "_weights", return_value=Path(".")) as weights, \
                patch.dict(sys.modules, {"sherpa_onnx": unittest.mock.Mock()}) as modules:
            factory = modules["sherpa_onnx"].OfflineRecognizer.from_sense_voice
            transcribe = _asr.Transcriber("")
            with serving(self.engine, transcriber=transcribe) as port:
                self.assertFalse(request(port, "GET", "/health")[2]["asr"]["loaded"])
                self.assertEqual(request(port, body=RAW)[0], 200)
                manual = {"audio": "AA==", "transcript": "Hi"}
                self.assertEqual(request(port, body=dict(RAW, references=[manual]))[0], 200)
            for invalid in (b"no WAV", recording(bytes(31 * 32000))):
                with self.assertRaises(ValueError):
                    transcribe(invalid)
            self.assertEqual(transcribe(recording(bytes(32000))), "")
            factory.assert_not_called()
            weights.assert_not_called()
            stream = factory.return_value.create_stream.return_value
            stream.result.text = "。"
            self.assertEqual(transcribe(recording(PCM)), "")
            stream.result.text = "  下车了。  "
            self.assertEqual(transcribe(recording(PCM)), "下车了。")
            factory.assert_called_once()
            weights.assert_called_once()
            self.assertEqual(factory.call_args.kwargs["provider"], "cpu")
            # Send the full recording at model rate in one OfflineStream call.
            import numpy as np
            import soxr
            stream.accept_waveform.reset_mock()
            factory.return_value.decode_stream.reset_mock()
            wav = recording(np.arange(110250, dtype="<i2").tobytes(), 44100)
            transcribe(wav)
            stream.accept_waveform.assert_called_once()
            rate, samples = stream.accept_waveform.call_args.args
            self.assertEqual((rate, len(samples)), (16000, 40000))
            audio, source_rate = _asr.reference_samples(wav)
            np.testing.assert_allclose(samples, soxr.resample(audio, source_rate, 16000), atol=1e-6)
            factory.return_value.decode_stream.assert_called_once_with(stream)

    def test_legacy_pcm_and_finish(self):
        with socket.create_connection(("127.0.0.1", self.port), timeout=3) as conn:
            body = json.dumps(dict(input="Hello", seed=5, max_frames=2, wait_ms=100)).encode()
            conn.sendall((f"POST {SPEECH} HTTP/1.1\r\nHost: localhost:{self.port}\r\n"
                          f"Content-Length: {len(body)}\r\nContent-Type: application/json\r\n\r\n"
                          ).encode() + body)
            with conn.makefile("rb") as stream:
                headers, data = stream.read().split(b"\r\n\r\n", 1)
        self.assertIn(b"Content-Type: application/octet-stream", headers)
        self.assertIn(b"X-Audio-Format: pcm_s16le; rate=44100; channels=1", headers)
        self.assertEqual(data, b"1000\r\n" + PCM[:4096] + b"\r\n1000\r\n" + PCM[4096:]
                         + b"\r\n0\r\nX-Finish: limit\r\n\r\n")
        self.assertEqual(self.engine.calls, [("Hello", 0.1, dict(seed=5, max_frames=2))])

    def test_wav_and_sampling(self):
        status, headers, data = self.call(body=dict(BASE, model="tts-1", speed=1.0,
                                                    response_format="wav", params={
                                                        "seed": 0, "temperature": 0.5, "top_k": 8,
                                                        "top_p": 0.8, "max_frames": 7}))
        self.assertEqual((status, headers["Content-Type"], headers["X-Finish"]),
                         (200, "audio/wav", "limit"))
        self.assertEqual(int(headers["Content-Length"]), len(data))
        with wave.open(io.BytesIO(data)) as w:
            self.assertEqual((w.getnchannels(), w.getframerate(), w.getsampwidth()), (1, 44100, 2))
            self.assertEqual(w.readframes(w.getnframes()), PCM)
        self.assertEqual(self.engine.calls[-1][2],
                         dict(seed=0, temperature=0.5, top_k=8, top_p=0.8, max_frames=7))

    def test_voice_lifecycle_and_references(self):
        status, _, body = self.call(body=dict(RAW, voice="alloy"))
        self.assertEqual(status, 404)
        self.assertIn("default", body["error"]["message"])
        path = VOICES + "/" + quote("角色.1")
        wav = self.call(body=dict(BASE, response_format="wav"))[2]
        rec = dict(audio=base64.b64encode(wav).decode(), transcript="One.")
        with serving(self.engine, max_queue_wait_ms=200) as port, \
                patch.object(self.engine, "register_voice", wraps=self.engine.register_voice) as register:
            self.assertEqual(request(port, "PUT", path, dict(rec, wait_ms=60000))[0], 200)
            self.assertEqual(register.call_args.kwargs["wait_s"], 0.2)
        self.assertEqual(self.call("GET", VOICES)[2]["voices"][-1], dict(id="角色.1", name="角色.1"))
        self.assertEqual(self.call(body=dict(RAW, voice={"id": "角色.1"}))[2], PCM)
        self.assertEqual(self.engine.calls[-1][2]["voice"], "角色.1")
        self.assertEqual(self.call(body=dict(RAW, references=["角色.1", rec]))[2], PCM)
        self.assertEqual(self.engine.calls[-1][2]["references"], ("角色.1", (wav, "One.")))
        self.assertEqual(self.call("PUT", path, dict(rec, transcript="Updated"))[0], 200)
        self.assertEqual(self.engine.recordings["角色.1"], (wav, "Updated"))
        self.assertEqual(self.call("DELETE", path)[0], 200)
        self.assertEqual(self.call("DELETE", path)[0], 404)
        self.assertEqual(self.call(body=dict(RAW, voice="角色.1"))[2]["error"]["code"],
                         "voice_not_found")

    def test_legacy_long_stream_and_error_shape(self):
        legacy = dict(input="Long speech.")
        self.assertIsInstance(self.call(body=dict(legacy, seed=-1))[2]["error"], str)
        self.engine.failure = Busy("No free lane")
        status, headers, body = self.call(body=legacy)
        self.assertEqual((status, headers["Retry-After"], body), (503, "1", {"error": "No free lane"}))
        self.engine.failure = None
        original = self.engine.speak
        with patch("faster_drama3.server.monotonic", return_value=0) as clock:
            def long_speech(*args, **kwargs):
                clock.return_value += 121
                return original(*args, **kwargs)

            self.engine.speak = long_speech
            self.assertEqual(self.call(body=legacy)[2], PCM)
            self.assertEqual(self.call(body=RAW)[0], 504)

    def test_rejected_before_admission(self):
        for bad in ([], {}, {"input": " "}, {"input": "\ud800"}, {"input": "a", "seed": True},
                    {"input": "text", "speed": 1}, b'{"input":"a","input":"b"}',
                    b'{"input":"a","seed":1e1000}', {"input": "a", "trace_path": "bad"}):
            self.assertEqual(self.call(body=bad)[0], 400)
        for opts in (dict(model="unknown"), dict(voice=None), dict(voice={"id": "a", "name": "b"}),
                     dict(response_format="flac"), dict(sample_rate=48000), dict(speed=0.8),
                     dict(speed=True), dict(top_k=0), dict(temperature=float("nan")),
                     dict(top_p=float("inf")), dict(temperature=-1), dict(top_p=0),
                     dict(seed=2**32), dict(max_frames=4097), dict(wait_ms=-1), dict(timeout_ms=0),
                     dict(references=[]), dict(voice="x", references=["y"]), dict(params=None),
                     dict(params={"seed": 3}, seed=4), dict(params={"trace_path": "file"}),
                     dict(references=[{"audio_path": "file", "transcript": "hi"}]),
                     dict(references=[{"audio": "!", "transcript": "hi"}]),
                     dict(stream_format="sse")):
            with self.subTest(opts=opts):
                status, _, reply = self.call(body=dict(RAW, **opts))
                self.assertEqual(status, 400)
                self.assertEqual(reply["error"]["type"], "invalid_request_error")
        self.assertEqual(self.call("PUT", VOICES + "/default", {})[0], 400)
        self.assertEqual(self.call("PUT", VOICES + "/name", {"path": "file"})[0], 400)
        self.assertFalse(self.engine.calls)

    def test_errors_and_recovery(self):
        for failure, status in ((ValueError(), 400), (Busy("Busy"), 503), ("timeout", 504),
                                ("empty", 500), (Error("internal"), 500)):
            self.engine.failure = failure
            request_body = dict(RAW, timeout_ms=10) if failure == "timeout" else RAW
            reply = self.call(body=request_body)
            self.assertEqual(reply[0], status)
            self.assertNotIn("internal", reply[2]["error"]["message"])
        self.engine.failure = "after"
        with self.assertRaises(IncompleteRead) as exc:
            self.call(body=RAW)
        self.assertEqual(exc.exception.partial, PCM[:4096])
        self.assertEqual(self.call(body=dict(BASE, response_format="wav"))[0], 500)
        self.engine.failure = None
        self.assertEqual(self.call(body=RAW)[2], PCM)

    def test_first_packet_and_disconnect(self):
        self.engine.pause.clear()
        client = HTTPConnection("127.0.0.1", self.port, timeout=1)
        try:
            client.request("POST", SPEECH, json.dumps(RAW), {"Content-Type": "application/json"})
            with client.getresponse() as response:
                self.assertEqual(response.getheader("Content-Type"), "audio/pcm")
                self.assertEqual(response.read(4096), PCM[:4096])
                self.assertFalse(self.engine.pause.is_set())
        finally:
            client.close()
            self.engine.pause.set()
        self.assertTrue(self.engine.aborted.wait(2))
        self.assertEqual(self.call(body=RAW)[2], PCM)

    def test_unavailable_codecs_do_not_consume_a_lane(self):
        with patch.dict(sys.modules, {"soundfile": None, "soxr": None}):
            for body in (BASE, dict(BASE, response_format="pcm")):
                self.assertEqual(self.call(body=body)[2]["error"]["code"], "codec_unavailable")
            self.assertFalse(self.engine.calls)
            self.assertEqual(self.call(body=RAW)[2], PCM)

    @unittest.skipUnless(SOXR, "Install the server extra to check resampling")
    def test_pcm_default_and_wav_resampling(self):
        status, headers, raw = self.call(body=dict(BASE, response_format="pcm"))
        self.assertEqual((status, headers["X-Sample-Rate"]), (200, "24000"))
        self.assertEqual(len(raw), round(len(SAMPLES) * 24000 / 44100) * 2)
        data = self.call(body=dict(BASE, response_format="wav", sample_rate=24000))[2]
        with wave.open(io.BytesIO(data)) as w:
            self.assertEqual(w.getframerate(), 24000)
            self.assertEqual(w.readframes(w.getnframes()), raw)

    @unittest.skipUnless(MP3, "Install the server extra to decode MP3")
    def test_default_mp3(self):
        import soundfile as sf
        status, headers, data = self.call(body=BASE)
        self.assertEqual((status, headers["Content-Type"]), (200, "audio/mpeg"))
        samples, rate = sf.read(io.BytesIO(data), dtype="int16")
        self.assertEqual((len(samples), rate, samples.ndim), (len(SAMPLES), 44100, 1))
        error = sum((int(a)-b)**2 for a, b in zip(samples, SAMPLES))
        self.assertLess(error, sum(x*x for x in SAMPLES) * 0.1)


if __name__ == "__main__":
    unittest.main()

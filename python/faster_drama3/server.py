"""Local speech service. Run python -m faster_drama3.server --help."""

import argparse
from collections import OrderedDict
from contextlib import contextmanager, ExitStack, nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
import json
import os
from pathlib import Path
import re
import select
import socket
import stat
import sys
from threading import BoundedSemaphore, Lock, Thread
from time import monotonic, sleep, time
from urllib.parse import unquote
from uuid import uuid4

from . import Error, Finish
from ._audio import Audio, CodecUnavailable, EmptyAudio, SilentStart
from ._protocol import (MAX_BODY, MODEL, Problem, deadlines, decode_wav, legacy_speech,
                        parse_json, registration, speech, voice_name)
from .pool import Busy, _LIMIT_HINT, cpu_pool, cuda_pool
from .session import _int


_PAGES = {
    "/": ("index.html", "text/html"),
    "/desk.css": ("desk.css", "text/css"),
    "/preview.css": ("preview.css", "text/css"),
    **{f"/{name}.js": (f"{name}.js", "text/javascript")
       for name in ("desk", "production", "cue-tags", "speech-engine", "history", "timing", "upload",
                    "books", "book-parser", "preview", "voice-warmup", "studio", "recordings", "workbench", "pcm", "player", "wav", "waveform")},
    "/LICENSE-speech.txt": ("LICENSE-speech.txt", "text/plain"),
}
_VOICES = "/v1/audio/voices"
_TRANSCRIBE = "/preview/transcribe"
_ENGINE = "/preview/engine"
_RESIDENCY = "/preview/residency"
_REFERENCES = "/preview/references"
_MIME = {"pcm": "audio/pcm", "wav": "audio/wav", "mp3": "audio/mpeg"}


def interface_root():
    if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "Faster-Drama3"


def interface_gpu(root, enabled=None):
    path = root / "ui-gpu"
    if enabled is not None:
        root.mkdir(parents=True, exist_ok=True)
        temp = root / ("ui-gpu-" + uuid4().hex)
        temp.write_bytes(b"1" if enabled else b"0")
        temp.replace(path)
        return enabled
    try:
        return path.read_bytes() == b"1"
    except FileNotFoundError:
        return False


def interface_preferences(root, body):
    valid = {
        "enabled": lambda v: type(v) is bool,
        "theme": lambda v: v in ("light", "dark"),
        "autoplay": lambda v: type(v) is bool,
        "batchListen": lambda v: type(v) is bool,
        "refSeconds": lambda v: type(v) in (int, float) and 1 <= v <= 8.9,
    }
    if any(k not in valid or not valid[k](v) for k, v in body.items()):
        raise Problem("Invalid interface preference")
    result = {"enabled": interface_gpu(root, body.get("enabled"))}
    for key in ("theme", "autoplay", "batchListen", "refSeconds"):
        path = root / ("ui-" + key)
        if key in body:
            root.mkdir(parents=True, exist_ok=True)
            temp = root / (path.name + "-" + uuid4().hex)
            temp.write_text(json.dumps(body[key]), encoding="utf8")
            temp.replace(path)
        try:
            value = json.loads(path.read_text(encoding="utf8"))
        except (FileNotFoundError, ValueError):
            continue
        if valid[key](value):
            result[key] = value
    return result


class Deadline(TimeoutError):
    """The utterance deadline expired, independently of the socket timeout."""


def _short_references(settings):
    """Do not occupy a foreground lane with an uninterruptible long CPU encode."""
    import io
    import wave

    for reference in settings.get("references", ()):
        if isinstance(reference, str):
            continue
        try:
            with wave.open(io.BytesIO(reference[0])) as wav:
                # CudaReference::max_frames, codec hop and native sample rate.
                if wav.getnframes() * 44100 > 192 * 2048 * wav.getframerate():
                    return False
        except (EOFError, wave.Error):
            return False
    return True


class ClipCache:
    """Short-lived handles for prepared WAVs on the loopback preview server."""

    def __init__(self, limit=32 * 1024 * 1024):
        self.lock = Lock()
        self.items = OrderedDict()
        self.limit = limit
        self.size = 0

    def put(self, data):
        key = "@" + uuid4().hex
        with self.lock:
            self.items[key] = data
            self.size += len(data)
            while self.size > self.limit or len(self.items) > 128:
                self.size -= len(self.items.popitem(last=False)[1])
        return key

    def decode(self, audio):
        if not isinstance(audio, str) or not audio.startswith("@"):
            return decode_wav(audio)
        with self.lock:
            if audio not in self.items:
                raise Problem("Prepared clip expired", status=409, code="clip_expired")
            self.items.move_to_end(audio)
            return self.items[audio]


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 10
    disable_nagle_algorithm = True

    def log_request(self, code="-", size="-"):
        # Do not log voice IDs, arbitrary URLs, or request bodies.
        if self.command == "GET" and self.path == "/health" and (code == 200 or self.server.warming):
            return
        trace = getattr(self, "import_trace", None)
        if trace:
            self.log_message("import %s %s %s", trace, self.import_stage, code)
        else:
            self.log_message("%s %s", self.command, code)

    def _headers(self, status, mime, length, **headers):
        self.started = True
        self.send_response(status)
        self.send_header("Content-Type", mime)
        if length is None:
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Trailer", "X-Finish")
        else:
            self.send_header("Content-Length", str(length))
        for name, value in headers.items():
            self.send_header(name, value)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()

    def _json(self, status, value, **headers):
        data = json.dumps(value, separators=(",", ":")).encode()
        self._headers(status, "application/json", len(data), **headers)
        self.wfile.write(data)

    def _error(self, status, message, code, param=None):
        # Once audio starts, a missing chunk terminator signals truncation.
        if not self.started:
            self.connection.settimeout(self.timeout)
            headers = {"Retry-After": "1"} if code in ("busy", "warming_up") else {}
            if self.legacy:
                return self._json(status, {"error": message}, **headers)
            kind = "invalid_request_error" if status < 500 else "server_error"
            error = dict(message=message, type=kind, param=param, code=code)
            self._json(status, {"error": error}, **headers)

    def _body(self):
        lengths = self.headers.get_all("Content-Length", [])
        if (len(self.headers.get_all("Content-Type", [])) != 1
                or self.headers.get_content_type() != "application/json"
                or "Content-Encoding" in self.headers):
            raise Problem("Expected uncompressed application/json")
        if ("Transfer-Encoding" in self.headers or len(lengths) != 1
                or not re.fullmatch(r"[0-9]{1,10}", lengths[0])):
            raise Problem("Expected a single Content-Length")
        size = int(lengths[0])
        if size > MAX_BODY:
            raise Problem("Request exceeds 32 MiB", status=413, code="request_too_large")
        data = bytearray()
        while len(data) < size:
            remaining = self.deadline - monotonic()
            if remaining <= 0:
                raise Problem("Request body timed out", status=408, code="timeout")
            self.connection.settimeout(remaining)
            try:
                chunk = self.rfile.read1(min(size - len(data), 65536))
            except TimeoutError as exc:
                raise Problem("Request body timed out", status=408, code="timeout") from exc
            if not chunk:
                raise Problem("Incomplete body")
            data.extend(chunk)
        return parse_json(data)

    def _remaining(self):
        remaining = self.deadline - monotonic()
        if remaining <= 0:
            raise Deadline
        return remaining

    def _cancelled(self):
        self._remaining()
        # One request per connection. A client must stay connected for the reply.
        ready, _, errors = select.select([self.connection], [], [self.connection], 0)
        return bool(errors or (ready and not self.connection.recv(1, socket.MSG_PEEK)))

    def _prepare_write(self):
        self.connection.settimeout(min(self.timeout, self._remaining()))

    def _speak(self):
        body = self._body()
        self.legacy = legacy_speech(body)
        req = speech(body, default_wait_ms=self.server.queue_wait_ms,
                     decode=self.server.clips.decode if self.server.preview_library else decode_wav)
        self.deadline = self.start + req.timeout_s
        self._remaining()
        mime = "application/octet-stream" if req.legacy else _MIME[req.fmt]
        encoding = "pcm_s16le" if req.fmt == "pcm" else req.fmt
        headers = {"X-Audio-Format": f"{encoding}; rate={req.rate}; channels=1",
                   "X-Sample-Rate": str(req.rate)}

        def send(data):
            self._prepare_write()
            if not self.started:
                self._headers(200, mime, None, **headers)
            self.wfile.write(b"%x\r\n" % len(data) + data + b"\r\n")

        output = Audio(req.fmt, req.rate, send)
        wait = min(req.wait_s, self.server.max_queue_wait_ms / 1000, self._remaining())
        client = self.headers.get("X-FD3-Client")
        if client is not None:
            if not re.fullmatch(r"[!-~]{1,128}", client) or len(self.headers.get_all("X-FD3-Client")) != 1:
                raise Problem("Expected one printable client identifier", "X-FD3-Client")
            req.settings["client_id"] = client
        # Batch writes a file but uses the same checked PCM transport as bench.
        buffered = req.fmt != "pcm" or self.headers.get("X-FD3-Complete") == "1"
        if buffered and "max_frames" not in req.settings:
            req.settings["complete"] = True
            if req.fmt == "pcm" and self.headers.get("X-FD3-Progressive") == "1":
                req.settings["progressive"] = True
            # A clean chunk terminator guarantees EOS, even without browser trailers.
            headers["X-FD3-Complete"] = "1"
        server = self.server
        speculative = server.preview_library and self.headers.get("X-FD3-Warmup") == "1"
        if server.preview_library and self.headers.get("X-FD3-Context") == "1":
            def context(total, used):
                headers["X-FD3-Context"] = f"{total},{used}"
            req.settings["_context"] = context
        if speculative and not _short_references(req.settings):
            return self._headers(204, mime, 0)
        cancelled = self._cancelled
        if server.preview_library:
            with server.priority_lock:
                if speculative:
                    if server.foreground or server.priming or req.settings.get("max_frames") != 1:
                        raise Busy("引擎忙")
                    server.priming = True
                    epoch = server.generation
                    cancelled = lambda: epoch != server.generation or self._cancelled()
                    wait = 0
                else:
                    server.foreground += 1
                    server.generation += 1
        try:
            if server.preview_library and req.settings.get("progressive"):
                # A single-use HTTP thread feeds CUDA and sends live PCM.
                from ._references import worker_priority
                worker_priority(1)  # ABOVE_NORMAL, only while streaming
            policy = self.headers.get("X-FD3-Guard")
            guard = (server.preview_library and req.settings.get("complete") and
                     "seed" in req.settings and policy in ("1", "stop"))
            if guard:
                req.settings["_guard"] = True
            for attempt in range(2):
                try:
                    finish = server.pool.speak(req.text, output.write, wait_s=wait,
                                               cancelled=cancelled, **req.settings)
                    break
                except SilentStart:
                    if policy == "stop":
                        raise Problem("开头持续静音，已停止生成并保留原种子", status=422, code="silent_start")
                    if not guard or attempt or output.received or cancelled():
                        raise Problem("开头持续静音，请换种子或参考重试", status=422, code="silent_start")
                    # Step past adjacent candidates in this submission.
                    stride = self.headers.get("X-FD3-Seed-Step", "1")
                    step = int(stride) if re.fullmatch(r"[1-9][0-9]{0,7}", stride) else 1
                    seed = (req.settings["seed"] + step) & 0xffffffff
                    req.settings["seed"] = seed
                    headers["X-FD3-Retry-Seed"] = str(seed)
                    wait = min(wait, self._remaining())
        finally:
            if server.preview_library:
                with server.priority_lock:
                    if speculative:
                        server.priming = False
                    else:
                        server.foreground -= 1
        if self._cancelled():
            raise ConnectionAbortedError
        if finish == Finish.CANCELLED:
            raise Problem("Generation cancelled", status=503, code="cancelled")
        if finish == Finish.LIMIT and "max_frames" not in req.settings:
            if buffered:
                raise Problem(_LIMIT_HINT, "input", status=422, code="context_length_exceeded")
            self.log_message("X-Finish: limit. %s", _LIMIT_HINT)
        if not req.legacy and not output.received:
            raise Problem("No audio produced", status=500, code="empty_audio")
        reason = finish.name.lower()
        # The lane is back in the pool before file encoding and transfer.
        file = output.finish()
        self._prepare_write()
        if file is None:
            if not self.started:
                self._headers(200, mime, None, **headers)
            self.wfile.write(b"0\r\nX-Finish: " + reason.encode() + b"\r\n\r\n")
        else:
            headers["X-Finish"] = reason
            self._headers(200, mime, len(file), **headers)
            self._prepare_write()
            self.wfile.write(file)

    def _transcribe(self):
        if self.server.transcriber is None:
            raise Problem("Start fd3-server with --asr", status=404, code="asr_disabled")
        body = self._body()
        if set(body) != {"audio"}:
            raise Problem("Expected a reference WAV", "audio")
        wav = decode_wav(body["audio"])
        queue = self.server.import_queue
        with queue.slot(1) if queue else nullcontext():
            text = self._recognize(wav)
        self._prepare_write()
        self._json(200, {"text": text})

    def _recognize(self, wav):
        if self.server.transcriber is None:
            raise Problem("Start fd3-server with --asr", status=404, code="asr_disabled")
        # The first transcription may fetch the pinned model. Keep the short
        # request-body timeout, but allow initialization before sending a reply.
        self.deadline = self.start + 300
        if not self.server.asr_lock.acquire(blocking=False):
            raise Busy("Another recording is being transcribed")
        try:
            text = self.server.transcriber(wav)
        except (ImportError, OSError) as exc:
            raise Problem("Install faster-drama3[asr] or enter a transcript",
                          status=503, code="asr_unavailable") from exc
        except ValueError as exc:
            raise Problem("Use a short speech WAV (up to 30 seconds)", "audio") from exc
        except RuntimeError as exc:
            if getattr(self.server.transcriber, "recognizer", True) is None:
                raise Problem("Could not load SenseVoiceSmall. Check the model or network",
                              status=503, code="asr_load_failed") from exc
            raise Problem("Transcription failed", status=500, code="asr_failed") from exc
        finally:
            self.server.asr_lock.release()
        if not text:
            raise Problem("No speech recognized", "audio", code="no_speech")
        return text

    def _prepare_reference(self, body, pool):
        from base64 import b64encode
        from ._audio import reference_frames
        from ._references import prepared_recording

        if set(body) - {"warm"} != {"action", "id", "seconds", "count"} or not isinstance(body.get("warm", False), bool):
            raise Problem("Expected recording, duration and reference count")
        if pool is None:
            raise Busy("Engine starting")
        try:
            frames = reference_frames(body["seconds"], pool.placement.positions, body["count"])
        except ValueError as exc:
            raise Problem("Check reference and context length", "audio") from exc
        self.deadline = self.start + 300
        queue = self.server.import_queue
        slot = queue.slot(2 if body.get("warm") else 0) if queue else nullcontext()
        def recognize(wav):
            if body.get("warm"):
                from ._references import worker_priority
                with self.server.priority_lock:
                    if self.server.foreground or self.server.warming or self._cancelled():
                        raise Busy("Foreground synthesis has priority")
                worker_priority(-1)
            return self._recognize(wav)

        clip, transcript, original, cache = prepared_recording(
            self.server.preview_library, body["id"], frames, slot, recognize)
        result = dict(original=original, transcript=transcript, audio=b64encode(clip).decode("ascii"))
        self._prepare_write()
        self._json(200, result, **{"X-FD3-Reference-Cache": cache,
                                   "X-FD3-Clip": self.server.clips.put(clip)})

    def _residency(self):
        if not self.server.idle_control:
            raise Problem("Idle policy fixed at startup", status=403, code="forbidden")
        body = self._body()
        if set(body) != {"resident"} or type(body["resident"]) is not bool:
            raise Problem("Expected a resident boolean", "resident")
        pool = self.server.pool
        pool._set_idle_timeout(None if body["resident"] else 60)
        if body["resident"] and pool.state()["residency"]["phase"] in ("releasing", "suspended"):
            # Reuse normal admission and the existing single-owner restore path.
            self.deadline = self.start + 120
            with pool.reserve(wait_s=self._remaining(), cancelled=self._cancelled):
                pass
        self._prepare_write()
        self._json(200, pool.state()["residency"])

    def _voice(self):
        name = voice_name(unquote(self.path[len(_VOICES)+1:], errors="strict"))
        if self.command == "DELETE":
            if not self.server.pool.delete_voice(name):
                raise KeyError(name)
            return self._json(200, {"id": name, "deleted": True})
        body = self._body()
        wait, total = deadlines(body)
        self.deadline = self.start + total
        wav, transcript = registration(body)
        wait = min(wait, self.server.max_queue_wait_ms / 1000, self._remaining())
        result = self.server.pool.register_voice(name, wav, transcript, wait_s=wait,
                                                 cancelled=self._cancelled)
        self._prepare_write()
        self._json(200, result)

    def _get(self):
        pool = self.server.pool
        if self.path in _PAGES:
            name, mime = _PAGES[self.path]
            if self.path == "/" and self.server.preview_library:
                name = "desk.html"
            try:
                data = files(__package__).joinpath("web").joinpath(name).read_bytes()
            except OSError:
                raise Problem("Missing preview asset", status=404, code="not_found") from None
            if name == "desk.html" and monotonic() < self.server.trace_until:
                data = data.replace(b"<head", b'<head data-trace="on"', 1)
            self._headers(200, mime + "; charset=utf-8", len(data), **{
                "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; "
                                           "connect-src 'self'; media-src blob:; img-src data:; frame-ancestors 'none'; "
                                           "base-uri 'none'; form-action 'none'",
                "X-Content-Type-Options": "nosniff",
                "Cross-Origin-Resource-Policy": "same-origin",
                "Referrer-Policy": "no-referrer",
            })
            self.wfile.write(data)
            return
        if self.path == "/health":
            warmup = self.server.warmup
            state = pool.state() if pool is not None else {}
            state["idle_control"] = self.server.idle_control and pool is not None
            if self.server.transcriber is not None:
                state["asr"] = dict(loaded=getattr(self.server.transcriber, "recognizer", True) is not None,
                                    busy=self.server.asr_lock.locked())
            if self.server.workspace and pool is not None:
                state["workspace"] = self.server.workspace.info(pool)
            setup = self.server.setup
            if setup:
                state["setup"] = setup.info()
            state["warmup"] = warmup
            ready = (pool is not None and warmup["phase"] != "warming" and not state["closed"]
                     and state["retired"] < pool.capacity)
            with self.server.stats_lock:
                state["disconnects"] = self.server.disconnects
            state.update(service="faster-drama3", api_version=1, model=MODEL, ready=ready,
                         instance_id=self.server.instance_id, queue_wait_ms=self.server.queue_wait_ms,
                         max_queue_wait_ms=self.server.max_queue_wait_ms)
            return self._json(200 if ready else 503, state, **({} if ready else {"Retry-After": "1"}))
        if self.path == "/v1/models":
            model = dict(id=MODEL, object="model", owned_by="faster-drama3", created=0)
            return self._json(200, {"object": "list", "data": [model]})
        if self.path == "/v1/audio/models":
            return self._json(200, {"models": [dict(id=MODEL, name=MODEL)]})
        if self.path == _VOICES:
            names = ["default"] if pool is None else ["default", *pool.voices()]
            headers = {"X-FD3-ASR": "SenseVoiceSmall"} if self.server.transcriber is not None else {}
            if self.server.preview_library:
                headers["X-FD3-References"] = "1"
            return self._json(200, {"voices": [dict(id=v, name=v) for v in names]}, **headers)
        raise Problem("Unexpected path", status=404, code="not_found")

    def _dispatch(self):
        hosts = self.headers.get_all("Host", [])
        origins = self.headers.get_all("Origin", [])
        if len(hosts) != 1 or hosts[0].lower() not in self.server.hosts:
            raise Problem("Local clients only", status=403, code="forbidden")
        if self.path == "/window" and self.server.preview_library and interface_root():
            if origins != ["http://" + hosts[0].lower()] or self.command != "POST":
                raise Problem("Local preview only", status=403, code="forbidden")
            body = self._body()
            return self._json(200, interface_preferences(interface_root(), body))
        if (self.command == "POST" and self.path == "/preview/timing" and self.server.preview_library
                and monotonic() < self.server.trace_until):
            if origins != ["http://" + hosts[0].lower()]:
                raise Problem("Local preview only", status=403, code="forbidden")
            if int(self.headers.get("Content-Length","0")) > 65536:
                raise Problem("Timing packet too large")
            rows = self._body().get("rows")
            if not isinstance(rows,list) or len(rows)>400:
                raise Problem("Invalid timing packet")
            for row in rows:
                if (not isinstance(row,list) or len(row)!=4 or
                        any(type(row[i]) not in (int,float) or not 0<=row[i]<1e14 for i in (0,3)) or
                        any(not isinstance(row[i],str) or not re.fullmatch(r"[a-zA-Z0-9/-]{1,48}",row[i]) for i in (1,2))):
                    raise Problem("Invalid timing event")
            print("UI_TRACE",json.dumps([int(time()*1000),rows],separators=(",",":")),file=sys.stderr,flush=True)
            return self._json(200, {})
        if self.command == "POST" and self.path == "/preview/books" and self.server.preview_library:
            if origins != ["http://" + hosts[0].lower()]:
                raise Problem("Local preview only", status=403, code="forbidden")
            from ._books import handle
            return handle(self, self.server.preview_library, self._body())
        if self.command == "POST" and self.path == _ENGINE and self.server.workspace:
            if origins != ["http://" + hosts[0].lower()]:
                raise Problem("Local preview only", status=403, code="forbidden")
            setup = self.server.setup
            if setup:
                return self._json(200, setup.submit(self._body()))
            if self.server.warming:
                raise Busy("引擎预热中")
            return self._json(200, self.server.workspace.apply(self.server, self._body()))
        if self.command == "POST" and self.path == _REFERENCES and self.server.preview_library:
            if origins != ["http://" + hosts[0].lower()]:
                raise Problem("Local preview only", status=403, code="forbidden")
            from ._references import references
            trace = self.headers.get("X-FD3-Import", "")
            self.import_trace = trace if re.fullmatch(r"[a-f0-9-]{36}", trace) else None
            self.import_stage = "receive"
            body = self._body()
            self.import_stage = "library"
            queue = self.server.import_queue
            if body.get("action") == "transcription":
                if not queue:
                    raise Problem("Transcription unavailable", status=404, code="asr_disabled")
                if set(body) != {"action", "paused"} or not isinstance(body["paused"], bool):
                    raise Problem("Expected a pause flag", "paused")
                if body["paused"]:
                    queue.paused.set()
                else:
                    queue.paused.clear()
                    queue.wake.set()
                return self._json(200, {"paused": queue.paused.is_set()})
            if body.get("action") == "prepare":
                return self._prepare_reference(body, self.server.pool)
            if body.get("action") in ("enqueue", "priority") and not self.server.transcriber:
                raise Problem("Start fd3-server with --asr", status=404, code="asr_disabled")
            began = monotonic()
            result = references(self.server.preview_library, body)
            self.import_stage = "reply"
            timing = {"Server-Timing": f"library;dur={(monotonic()-began)*1000:.2f}"}
            if body["action"] == "audio":
                self._headers(200, "audio/wav", len(result), **timing)
                return self.wfile.write(result)
            if queue and body["action"] in ("catalog", "progress") and queue.paused.is_set():
                result["paused"] = True
            if body["action"] == "preferences":
                self.server.auto_asr = result["values"].get("asr", True)
                if queue and self.server.auto_asr and "values" in body:
                    queue.wake.set()
            if queue and (body["action"] in ("enqueue", "priority") or
                          body["action"] == "catalog" and any(not r["transcript"] and not r["failed"]
                                                              for r in result["items"])):
                queue.wake.set()
            self._prepare_write()
            return self._json(200, result, **timing)
        # Browser access is limited to the preview's own origin and endpoints.
        preview = (self.command == "GET" and (self.path in _PAGES or self.path in (_VOICES, "/health"))
                   or self.command == "POST" and self.path in ("/v1/audio/speech", _TRANSCRIBE, _RESIDENCY))
        if origins and (not preview or origins != ["http://" + hosts[0].lower()]):
            raise Problem("Local clients only", status=403, code="forbidden")
        if self.command == "GET":
            return self._get()
        if self.server.warming and (self.path in ("/v1/audio/speech", _RESIDENCY)
                                    or self.path.startswith(_VOICES + "/")):
            raise Problem("The engine is warming up", status=503, code="warming_up")
        if self.command == "POST" and self.path == "/v1/audio/speech":
            return self._speak()
        if self.command == "POST" and self.path == _TRANSCRIBE:
            return self._transcribe()
        if self.command == "POST" and self.path == _RESIDENCY:
            return self._residency()
        if self.command in ("PUT", "DELETE") and self.path.startswith(_VOICES + "/"):
            return self._voice()
        raise Problem("Unexpected path", status=404, code="not_found")

    def _serve(self):
        try:
            workspace = self.server.workspace
            guarded = workspace and self.command != "GET" and self.path not in (_ENGINE, _REFERENCES, _TRANSCRIBE, "/preview/books", "/preview/timing", "/window")
            with workspace.use() if guarded else nullcontext():
                self._dispatch()
        except Problem as exc:
            self._error(exc.status, str(exc), exc.code, exc.param)
            # Unread request bytes can reset the reply on Windows. Allow
            # a bounded drain for inline WAVs without decoding or storing them.
            if (exc.status in (403, 404) or exc.code == "warming_up") and self.command != "GET":
                limit = MAX_BODY if exc.code == "warming_up" else 65536
                length = self.headers.get("Content-Length", "")
                if re.fullmatch(r"[0-9]{1,10}", length) and 0 < int(length) <= limit:
                    end = monotonic() + .1
                    left = int(length)
                    while left:
                        remaining = end - monotonic()
                        if remaining <= 0:
                            break
                        self.connection.settimeout(remaining)
                        try:
                            data = self.rfile.read1(min(left, 65536))
                        except OSError:
                            break
                        if not data:
                            break
                        left -= len(data)
        except KeyError:
            message = "Voice not registered"
            if self.command == "POST":
                message += ". Use 'default' or a voice listed at /v1/audio/voices"
            self._error(404, message, "voice_not_found", "voice")
        except (Busy, Deadline) as exc:
            if isinstance(exc, Deadline) or monotonic() >= self.deadline:
                self._error(504, "Request deadline expired", "timeout", "timeout_ms")
            else:
                self._error(503, str(exc), "busy")
        except ValueError:
            self._error(400, "Invalid prompt, reference or context length", "invalid_request")
        except CodecUnavailable as exc:
            self._error(503, str(exc), "codec_unavailable")
        except EmptyAudio:
            self._error(500, "No audio produced", "empty_audio")
        except RuntimeError:
            self._error(500, "Generation failed", "generation_failed")

    def _handle(self):
        self.close_connection = True
        self.started = False
        self.legacy = False
        self.start = monotonic()
        self.deadline = self.start + self.timeout
        try:
            self._serve()
        except (ConnectionError, TimeoutError):
            if getattr(self, "import_trace", None):
                self.log_message("import %s disconnected %s", self.import_trace, self.import_stage)
            with self.server.stats_lock:
                self.server.disconnects += 1

    do_GET = do_POST = do_PUT = do_DELETE = _handle


def _wait_for_parent(fd):
    if os.name == "nt" and stat.S_ISFIFO(os.fstat(fd).st_mode):
        import _winapi
        import msvcrt

        # On a synchronous Windows pipe a pending ReadFile can block DLL
        # initialization on other threads, including the first MP3 request.
        # The owner pipe has exactly one reader. Only drain bytes already there.
        handle = msvcrt.get_osfhandle(fd)
        while True:
            available, _ = _winapi.PeekNamedPipe(handle, 0)
            if not available:
                sleep(0.1)
            elif not _winapi.ReadFile(handle, min(available, 4096))[0]:
                return
    else:
        while os.read(fd, 4096):
            pass


class Server(ThreadingHTTPServer):
    """Bound network handlers independently of the model admission queue."""

    daemon_threads = False

    def __init__(self, pool, port=0, *, queue_wait_ms=10000, max_queue_wait_ms=60000,
                 transcriber=None, idle_control=False, preview_library=None, startup_slots=None):
        if type(queue_wait_ms) is not int or not 0 <= queue_wait_ms <= 60000:
            raise ValueError("Expected a queue wait between 0 and 60000 ms")
        self.max_queue_wait_ms = _int("max_queue_wait_ms", max_queue_wait_ms, 0, 60000)
        self.queue_wait_ms = min(queue_wait_ms, max_queue_wait_ms)
        # listen() runs inside the base constructor. A backlog smaller than
        # a burst of admitted clients can add a full TCP retry before accept().
        capacity = (pool.capacity + pool.state()["max_queue"] if pool is not None else startup_slots) + 4
        self.request_queue_size = max(self.request_queue_size, min(capacity, socket.SOMAXCONN))
        super().__init__(("127.0.0.1", port), Handler)
        self.hosts = {f"{name}:{self.server_port}" for name in ("localhost", "127.0.0.1")}
        self.setup = None
        self.workspace = None
        self.pool = pool
        self.warmup = (dict(phase="warming", mode="calibration") if startup_slots is not None
                       else dict(phase="skipped", mode="off"))
        self.idle_control = idle_control
        self.preview_library = preview_library
        self.clips = ClipCache()
        self.auto_asr = True
        self.foreground = 0
        self.generation = 0
        self.priming = False
        self.priority_lock = Lock()
        self.transcriber = transcriber
        self.asr_lock = Lock()
        self.instance_id = uuid4().hex
        self.stats_lock = Lock()
        self.disconnects = 0
        self.trace_until = monotonic()+1200 if os.environ.get("FD3_UI_TRACE")=="1" else 0
        self._slots = BoundedSemaphore(max(14, capacity) if preview_library else capacity)
        self.import_queue = None
        if preview_library and transcriber is not None:
            from ._references import TranscriptionQueue
            self.import_queue = TranscriptionQueue(self)

    def server_close(self):
        if getattr(self, "import_queue", None):
            self.import_queue.close()
        super().server_close()

    @property
    def warming(self):
        return self.warmup["phase"] in ("warming", "missing_model")

    def watch_stdin(self, fd):
        """An owning process can close its private input pipe to request shutdown."""
        def wait_for_eof():
            try:
                _wait_for_parent(fd)
            except OSError:
                pass
            self.shutdown()

        Thread(target=wait_for_eof, daemon=True).start()

    def process_request(self, request, address):
        if not self._slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, address)
        except BaseException:
            self._slots.release()
            raise

    def process_request_thread(self, request, address):
        try:
            super().process_request_thread(request, address)
        finally:
            self._slots.release()


def _vram(value):
    match = re.fullmatch(r"(\d+)([gGmM])?", value)
    if not match:
        raise argparse.ArgumentTypeError("Expected MiB or an integral size such as 4G")
    return int(match[1]) * (1024 if (match[2] or "").lower() == "g" else 1)


def _parser():
    parser = argparse.ArgumentParser(
        prog="fd3-server", description=__doc__,
        epilog="Send X-FD3-Client with a stable opaque ID per caller for fair admission "
               "among similar deadlines. Omit for deadline ordering. This hint does not "
               "authenticate users or reserve capacity.")
    parser.add_argument("-m", "--model", required=True)
    runtime_options(parser)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--preview-library", metavar="DIR",
                        help="Allow the local preview to save recordings and transcripts in DIR")
    parser.add_argument("--icl-warmup", choices=("auto", "prefix", "off"), default="auto",
                        help="Prepare the shared reference prefix at startup. Auto also touches "
                             "mapped Q4_K weights on hosts with enough free memory")
    # Only the bundled launcher opts in to a pre-ready stdout event.
    parser.add_argument("--preview-download", help=argparse.SUPPRESS)
    parser.add_argument("--preview-startup", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--asr", nargs="?", const="", metavar="DIR",
                        help="Enable CPU transcription in the preview. Load SenseVoiceSmall on first "
                             "transcription, downloading it if needed unless DIR is supplied")
    parser.add_argument("--burst-after-ms", type=int, default=0,
                        help="Hold the last CUDA session until each active stream emits this much audio")
    parser.add_argument("--queue-wait-ms", type=int, default=10000,
                        help="Default wait for OpenAI speech when busy (0 to reject immediately)")
    parser.add_argument("--max-queue-wait-ms", type=int, default=60000,
                        help="Cap speech and voice registration queue waits, including explicit wait_ms "
                             "(0 to reject immediately when busy)")
    parser.add_argument("--exit-on-stdin-eof", action="store_true",
                        help="Stop accepting requests when the parent closes stdin")
    return parser


def runtime_options(parser):
    parser.add_argument("--library")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--idle-seconds", dest="idle_s", type=float,
                        help="Release CUDA after this many idle seconds. Zero releases after use")
    parser.add_argument("--positions", type=int, default=384)
    parser.add_argument("--sessions", type=int, default=1)
    parser.add_argument("--max-queue", type=int, default=2)
    parser.add_argument("--vram-mib", "--vram", type=_vram, default=0,
                        help="Device budget in MiB, or use a G suffix for GiB")
    parser.add_argument("--cache-mib", type=int, help="CUDA reference state budget in host MiB (default 512)")
    parser.add_argument("--voices-dir", help="Directory with paired .wav and .txt files")
    parser.add_argument("--compact-tower", action="store_true")
    parser.add_argument("--preload", action="store_true")
    parser.add_argument("--warmup", help="Use this text for expert calibration")


def _validate_runtime(args):
    _int("--positions", args["positions"], 1, 12288)
    _int("--sessions", args["sessions"], 1, 64 if args["device"] == "cpu" else 2**32-1)
    _int("--max-queue", args["max_queue"])
    _int("--vram", args["vram_mib"])
    if args["cache_mib"] is not None:
        _int("--cache-mib", args["cache_mib"])
    if args["idle_s"] is not None and not 0 <= args["idle_s"] <= 86400:
        raise ValueError("Expected --idle-seconds between 0 and 86400")
    if args["device"] == "cpu" and (args["vram_mib"] or args["compact_tower"] or any(
            args[name] is not None for name in ("idle_s", "cache_mib", "warmup"))):
        raise ValueError("CUDA options cannot be used with --device cpu")


def _open_pool(args):
    if args.pop("device") == "cpu":
        for name in ("vram_mib", "compact_tower", "idle_s", "cache_mib", "warmup"):
            del args[name]
        return cpu_pool(**args)
    for name in ("warmup", "cache_mib"):
        if args[name] is None:
            del args[name]
    return cuda_pool(**args)


def _prefault_room():
    # A calibrated Q4_K process reaches ~22 GiB after touching the routed
    # experts. Include the native 2 GiB reserve and never start a page
    # walk with less than 6 GiB free, even on an already warm process.
    from ._host import memory, rss
    total, available = memory()
    current = rss()
    if not total or not available or not current:
        return False
    if sys.platform.startswith("linux"):
        # Host MemAvailable can exceed a container's entire allowance.
        from pathlib import Path
        for name in ("memory.max", "memory/memory.limit_in_bytes"):
            try:
                limit = Path("/sys/fs/cgroup", name).read_text().strip()
            except FileNotFoundError:
                continue
            except OSError:
                return False
            if limit != "max" and (not limit.isdigit() or int(limit) < total * 2**20):
                return False
    return total >= 28672 and available >= max(6144, 24576 - current)


def _warmup_mode(pool, mode, preload, idle_s, cache_mib):
    # The LRU reserves the incoming voice before restoring its instruction.
    # A voice needs at least as much space as the ~66 MiB instruction.
    if (mode == "off" or idle_s == 0 or pool.placement.device != "cuda"
            or (cache_mib is not None and cache_mib < 2 * 66)):
        return "off"
    plan = pool.placement
    if (mode == "auto" and not preload and plan.expert_format == "Q4_K" and plan.slots < 256
            and not os.environ.get("FD3_SSD_DIR") and os.getenv("FD3_SSD_MAPPED", "0") == "0"
            and _prefault_room()):
        return "prefault"
    return "prefix"


def _prepare_icl(pool, mode):
    if mode == "off":
        return mode
    # All forks share this checkpoint. Reserve only one idle lane, once,
    # after calibration and any pressure-driven replan have succeeded.
    with pool.reserve() as lane:
        if not hasattr(lane._lib, "fd3_warmup_icl"):
            return "off"
        if mode == "prefault":
            try:
                lane.warmup_icl(prefault=True)
                return "prefault"
            except Error as exc:
                if not lane.reusable:
                    raise
                print(f"ICL prefault unavailable ({exc}). Trying prefix only.", file=sys.stderr, flush=True)
        try:
            lane.warmup_icl()
            return "prefix"
        except Error as exc:
            if not lane.reusable:
                raise
            print(f"Skipping optional ICL warmup ({exc}).", file=sys.stderr, flush=True)
            return "off"


@contextmanager
def _listening(server):
    # Keep the model on its initializing thread. The HTTP thread exposes
    # the page and health while the first real speech request is gated.
    listener = Thread(target=server.serve_forever, name="fd3-http")
    listener.start()
    try:
        yield listener
    finally:
        server.shutdown()
        listener.join()


def _run(args):
    _validate_runtime(args)
    port = args.pop("port")
    icl = args.pop("icl_warmup", "auto")
    early = args.pop("preview_startup", False)
    preload, idle_s, cache_mib = args["preload"], args.get("idle_s"), args.get("cache_mib")
    burst = _int("--burst-after-ms", args.pop("burst_after_ms", 0), 0, 60000)
    if burst:
        if args["device"] != "cuda" or args["sessions"] < 2:
            raise ValueError("--burst-after-ms requires two or more CUDA sessions")
        args["burst_after_ms"] = burst
    wait_ms = args.pop("queue_wait_ms")
    max_wait_ms = _int("--max-queue-wait-ms", args.pop("max_queue_wait_ms", 60000), 0, 60000)
    if not 0 <= wait_ms <= 60000:
        raise ValueError("Expected a queue wait between 0 and 60000 ms")
    if not 0 <= port <= 65535:
        raise ValueError("Expected port 0 to 65535")
    voices = args.pop("voices_dir")
    preview_library = args.pop("preview_library", None)
    preferences = {}
    if preview_library:
        from ._references import references
        preferences = references(preview_library, {"action": "preferences"})["values"]
        if not preferences.get("startup", True):
            icl = "off"
    release_warmup = args.get("idle_s") == 0
    idle_control = args["device"] == "cuda" and args.get("idle_s") is None
    owner = None
    if args.pop("exit_on_stdin_eof"):
        if sys.stdin is None:
            raise ValueError("Expected an open stdin pipe")
        owner = sys.stdin.fileno()
    asr = args.pop("asr", None)
    transcriber = None
    if asr is not None:
        from ._asr import Transcriber
        transcriber = Transcriber(asr)
    print("Preparing the model and sessions...", file=sys.stderr, flush=True)
    # The portable launcher can open the editor during calibration. Keep
    # the ordinary stdout handshake and voice registration contract intact.
    config = args.pop("preview_download", None)
    if config and not (early and preview_library and not voices and not burst and idle_s is None):
        raise ValueError("Model setup requires a portable workspace")
    early = early and not voices and (bool(config) or args["device"] == "cuda")
    slots = args["sessions"] + args["max_queue"]
    with ExitStack() as stack:
        workspace = None
        if preview_library and not voices and not burst and idle_s is None:
            from ._workspace import Workspace
            if args["device"] == "cuda" and args["sessions"] == 1:
                args["elastic"] = True
            workspace = Workspace(args, stack, _open_pool,
                                  lambda p: _prepare_icl(p, _warmup_mode(p, icl, preload, None, cache_mib)))
        pool = None if early else stack.enter_context(_open_pool(args))
        if voices:
            print("Encoding registered voices...", file=sys.stderr, flush=True)
            pool.load_voices(voices)
        with Server(pool, port, queue_wait_ms=wait_ms, max_queue_wait_ms=max_wait_ms,
                    transcriber=transcriber, idle_control=idle_control, preview_library=preview_library,
                    startup_slots=slots) as server:
            if config:
                from . import _portable
                server.setup = _portable.Setup(Path(args["model"]).parent, config)
                server.warmup = dict(phase="missing_model", mode="off")
            server.workspace = workspace
            server.auto_asr = preferences.get("asr", True)
            port = server.server_port
            if owner is not None:
                server.watch_stdin(owner)
            with _listening(server) as listener:
                if early:
                    event = dict(port=port, ready=False, warmup=server.warmup)
                    if config:
                        event["setup"] = True
                    print(json.dumps(event), flush=True)
                    setup = server.setup
                    while True:
                        if setup:
                            path = setup.wait(listener)
                            if path is None:
                                return
                            server.warmup = dict(phase="warming", mode="calibration")
                            server.setup = None
                            args["model"] = str(path)
                        try:
                            pool = stack.enter_context(_open_pool(args.copy()))
                        except (OSError, ValueError, RuntimeError, MemoryError) as exc:
                            if setup:
                                print(f"Model load failed: {exc}", file=sys.stderr, flush=True)
                                setup.message = f"无法加载 {path.name}，请检查模型是否兼容 Drama 3 或显存是否充足。"
                                server.setup = setup
                                server.warmup = dict(phase="missing_model", mode="off")
                                continue
                            if not isinstance(exc, Error) or not workspace or not workspace.args.get("elastic"):
                                raise
                            print(f"CUDA setup failed ({exc}). Starting CPU workspace.", file=sys.stderr, flush=True)
                            pool = stack.enter_context(_open_pool(workspace.cpu_fallback()))
                            server.idle_control = False
                        if setup:
                            workspace.args["model"] = str(path)
                            workspace.initial = path
                            workspace.selection["model"] = path.name
                            workspace.scan()
                            _portable.remember(path)
                        break
                    server.pool = pool
                if release_warmup:
                    pool.suspend()
                if not listener.is_alive():
                    return
                mode = _warmup_mode(pool, icl, preload, idle_s, cache_mib)
                if mode != "off":
                    print("Warming up voice references...", file=sys.stderr, flush=True)
                    server.warmup = dict(phase="warming", mode=mode)
                    began = monotonic()
                    mode = _prepare_icl(pool, mode)
                    elapsed = round((monotonic() - began) * 1000, 1)
                else:
                    elapsed = 0
                if server.idle_control and preferences.get("resident") is False:
                    pool._set_idle_timeout(60)
                server.warmup = dict(phase="ready" if mode != "off" else "skipped", mode=mode,
                                     elapsed_ms=elapsed)
                if listener.is_alive():
                    print(json.dumps(dict(port=port, ready=True, warmup=server.warmup, **pool.state())), flush=True)
                    print(f"Preview: http://127.0.0.1:{port}/", file=sys.stderr, flush=True)
                while listener.is_alive():
                    listener.join(0.5)


def main():
    parser = _parser()
    args = vars(parser.parse_args())
    if args["device"] == "cuda":
        # Set before loading the native library, including on Windows.
        # Stream through idle lane memory without reserving a resident encoder.
        os.environ.setdefault("FD3_CUDA_REFERENCE", "stream")
    try:
        _run(args)
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()

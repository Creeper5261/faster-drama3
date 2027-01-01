"""Local speech service. Run python -m faster_drama3.server --help."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
import json
import os
import re
import select
import socket
import stat
import sys
from threading import BoundedSemaphore, Lock, Thread
from time import monotonic, sleep
from urllib.parse import unquote
from uuid import uuid4

from . import Finish
from ._audio import Audio, CodecUnavailable, EmptyAudio
from ._protocol import (MAX_BODY, MODEL, Problem, deadlines, decode_wav, legacy_speech,
                        parse_json, registration, speech, voice_name)
from .pool import Busy, _LIMIT_HINT, cpu_pool, cuda_pool
from .session import _int


_PAGES = {
    "/": ("index.html", "text/html"),
    "/desk.css": ("desk.css", "text/css"),
    "/preview.css": ("preview.css", "text/css"),
    **{f"/{name}.js": (f"{name}.js", "text/javascript")
       for name in ("desk", "cue-tags", "speech-engine", "history", "timing", "upload",
                    "preview", "studio", "recordings", "workbench", "pcm", "player", "wav", "waveform")},
    "/LICENSE-speech.txt": ("LICENSE-speech.txt", "text/plain"),
}
_VOICES = "/v1/audio/voices"
_TRANSCRIBE = "/preview/transcribe"
_RESIDENCY = "/preview/residency"
_REFERENCES = "/preview/references"
_MIME = {"pcm": "audio/pcm", "wav": "audio/wav", "mp3": "audio/mpeg"}


class Deadline(TimeoutError):
    """The utterance deadline expired, independently of the socket timeout."""


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 10
    disable_nagle_algorithm = True

    def log_request(self, code="-", size="-"):
        # Do not log voice IDs, arbitrary URLs, or request bodies.
        if self.command == "GET" and self.path == "/health" and code == 200:
            return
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
            headers = {"Retry-After": "1"} if code == "busy" else {}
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
        req = speech(body, default_wait_ms=self.server.queue_wait_ms)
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
        finish = self.server.pool.speak(req.text, output.write, wait_s=wait,
                                        cancelled=self._cancelled, **req.settings)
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
        self._prepare_write()
        self._json(200, {"text": text})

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
            state = pool.state()
            state["idle_control"] = self.server.idle_control
            if self.server.transcriber is not None:
                state["asr"] = dict(loaded=getattr(self.server.transcriber, "recognizer", True) is not None,
                                    busy=self.server.asr_lock.locked())
            ready = not state["closed"] and state["retired"] < pool.capacity
            with self.server.stats_lock:
                state["disconnects"] = self.server.disconnects
            state.update(service="faster-drama3", api_version=1, model=MODEL, ready=ready,
                         instance_id=self.server.instance_id, queue_wait_ms=self.server.queue_wait_ms,
                         max_queue_wait_ms=self.server.max_queue_wait_ms)
            return self._json(200 if ready else 503, state)
        if self.path == "/v1/models":
            model = dict(id=MODEL, object="model", owned_by="faster-drama3", created=0)
            return self._json(200, {"object": "list", "data": [model]})
        if self.path == "/v1/audio/models":
            return self._json(200, {"models": [dict(id=MODEL, name=MODEL)]})
        if self.path == _VOICES:
            names = ["default", *pool.voices()]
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
        if self.command == "POST" and self.path == _REFERENCES and self.server.preview_library:
            if origins != ["http://" + hosts[0].lower()]:
                raise Problem("Local preview only", status=403, code="forbidden")
            from ._references import references
            body = self._body()
            if body.get("action") in ("enqueue", "priority") and not self.server.transcriber:
                raise Problem("Start fd3-server with --asr", status=404, code="asr_disabled")
            result = references(self.server.preview_library, body)
            queue = self.server.import_queue
            if queue and (body["action"] in ("enqueue", "priority") or
                          body["action"] == "catalog" and any(not r["transcript"] and not r["failed"]
                                                              for r in result["items"])):
                queue.wake.set()
            self._prepare_write()
            return self._json(200, result)
        # Browser access is limited to the preview's own origin and endpoints.
        preview = (self.command == "GET" and (self.path in _PAGES or self.path in (_VOICES, "/health"))
                   or self.command == "POST" and self.path in ("/v1/audio/speech", _TRANSCRIBE, _RESIDENCY))
        if origins and (not preview or origins != ["http://" + hosts[0].lower()]):
            raise Problem("Local clients only", status=403, code="forbidden")
        if self.command == "GET":
            return self._get()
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
            self._dispatch()
        except Problem as exc:
            self._error(exc.status, str(exc), exc.code, exc.param)
            # Route/origin checks can reject before the body arrives. On
            # Windows closing with unread data can reset the reply. After
            # replying, allow one bounded read of an in-flight small body.
            if exc.status in (403, 404) and self.command != "GET":
                length = self.headers.get("Content-Length", "")
                if re.fullmatch(r"[0-9]{1,5}", length) and 0 < int(length) <= 65536:
                    self.connection.settimeout(0.1)
                    try:
                        self.rfile.read1(int(length))
                    except TimeoutError:
                        pass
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
                 transcriber=None, idle_control=False, preview_library=None):
        if type(queue_wait_ms) is not int or not 0 <= queue_wait_ms <= 60000:
            raise ValueError("Expected a queue wait between 0 and 60000 ms")
        self.max_queue_wait_ms = _int("max_queue_wait_ms", max_queue_wait_ms, 0, 60000)
        self.queue_wait_ms = min(queue_wait_ms, max_queue_wait_ms)
        # listen() runs inside the base constructor. A backlog smaller than
        # a burst of admitted clients can add a full TCP retry before accept().
        capacity = pool.capacity + pool.state()["max_queue"] + 4
        self.request_queue_size = max(self.request_queue_size, min(capacity, socket.SOMAXCONN))
        super().__init__(("127.0.0.1", port), Handler)
        self.hosts = {f"{name}:{self.server_port}" for name in ("localhost", "127.0.0.1")}
        self.pool = pool
        self.idle_control = idle_control
        self.preview_library = preview_library
        self.transcriber = transcriber
        self.asr_lock = Lock()
        self.instance_id = uuid4().hex
        self.stats_lock = Lock()
        self.disconnects = 0
        self._slots = BoundedSemaphore(capacity)
        self.import_queue = None
        if preview_library and transcriber is not None:
            from ._references import TranscriptionQueue
            self.import_queue = TranscriptionQueue(self)

    def server_close(self):
        if getattr(self, "import_queue", None):
            self.import_queue.close()
        super().server_close()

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


def _run(args):
    _validate_runtime(args)
    port = args.pop("port")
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
    with _open_pool(args) as pool:
        # The service can wait indefinitely for its first request. Treat
        # calibration as the first completed use in release-after-use mode.
        if release_warmup:
            pool.suspend()
        if voices:
            print("Encoding registered voices...", file=sys.stderr, flush=True)
            pool.load_voices(voices)
        # A successful TCP connection must not sit in the backlog while
        # the potentially lengthy reference encoding pass is in progress.
        with Server(pool, port, queue_wait_ms=wait_ms, max_queue_wait_ms=max_wait_ms,
                    transcriber=transcriber, idle_control=idle_control, preview_library=preview_library) as server:
            if owner is not None:
                server.watch_stdin(owner)
            print(json.dumps(dict(port=server.server_port, **pool.state())), flush=True)
            print(f"Preview: http://127.0.0.1:{server.server_port}/", file=sys.stderr, flush=True)
            server.serve_forever()


def main():
    parser = _parser()
    args = vars(parser.parse_args())
    try:
        _run(args)
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()

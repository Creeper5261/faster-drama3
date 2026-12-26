"""Local streaming PCM service. Run python -m faster_drama3.server --help."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import select
import socket
from threading import BoundedSemaphore, Lock

from . import Error, SAMPLE_RATE
from .pool import Busy, cuda_pool
from .session import _int


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 10
    disable_nagle_algorithm = True

    def _local(self):
        # One request per connection. Never accept cross-site browser requests.
        self.close_connection = True
        hosts = self.headers.get_all("Host", [])
        return (len(hosts) == 1 and hosts[0] in self.server.hosts
                and "Origin" not in self.headers)

    def _json(self, status, value):
        data = json.dumps(value, separators=(",", ":")).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if not self._local():
            return self._json(403, {"error": "Local clients only"})
        if self.path != "/health":
            return self._json(404, {"error": "Unexpected path"})
        state = self.server.pool.state()
        state["disconnects"] = self.server.disconnects
        ready = not state["closed"] and state["retired"] < self.server.pool.capacity
        self._json(200 if ready else 503, state)

    def _request(self):
        if self.headers.get_content_type() != "application/json":
            raise ValueError("Expected application/json")
        lengths = self.headers.get_all("Content-Length", [])
        if ("Transfer-Encoding" in self.headers or len(lengths) != 1
                or not lengths[0].isascii() or not lengths[0].isdigit()
                or not 1 <= int(lengths[0]) <= 32768):
            raise ValueError("Expected 1 to 32768 bytes")
        data = self.rfile.read(int(lengths[0]))
        if len(data) != int(lengths[0]):
            raise ValueError("Incomplete body")
        body = json.loads(data.decode("utf-8"))
        if not isinstance(body, dict) or set(body) - {"input", "seed", "max_frames", "wait_ms"}:
            raise ValueError("Expected input, seed, max_frames and wait_ms only")
        text = body.get("input")
        if not isinstance(text, str) or not text.strip() or "\0" in text:
            raise ValueError("Expected nonempty text")
        seed = _int("seed", body.get("seed", 17))
        wait = _int("wait_ms", body.get("wait_ms", 0), 0, 60000)
        limit = _int("max_frames", body["max_frames"], 1, 4096) if "max_frames" in body else None
        return text, seed, wait / 1000, limit

    def _begin(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("X-Audio-Format", f"pcm_s16le; rate={SAMPLE_RATE}; channels=1")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Trailer", "X-Finish")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()

    def do_POST(self):
        if not self._local():
            return self._json(403, {"error": "Local clients only"})
        if self.path != "/v1/audio/speech":
            return self._json(404, {"error": "Unexpected path"})
        started = False

        def gone():
            # This local protocol requires an open connection until the reply.
            readable, _, errors = select.select([self.connection], [], [self.connection], 0)
            return errors or (readable and not self.connection.recv(1, socket.MSG_PEEK))

        def send(data):
            nonlocal started
            if gone():
                raise ConnectionAbortedError("Client left before receiving audio")
            if not started:
                started = True
                self._begin()
            self.wfile.write(b"%x\r\n" % len(data) + data + b"\r\n")

        try:
            text, seed, timeout, limit = self._request()
            with self.server.pool.reserve(timeout, gone) as lane:
                try:
                    spare = lane.placement.positions - lane.prompt_rows(text)
                except Error as exc:
                    raise ValueError("Invalid prompt") from exc
                if limit is None:
                    limit = min(4096, spare)
                if not 1 <= limit <= spare:
                    raise ValueError("Requested length does not fit the reserved context")
                finish = lane.speak(text, send, max_frames=limit, seed=seed)
                if not started:
                    started = True
                    self._begin()
                self.wfile.write(b"0\r\nX-Finish: " + finish.name.lower().encode() + b"\r\n\r\n")
        except (ConnectionError, TimeoutError):
            with self.server.stats_lock:
                self.server.disconnects += 1
        except Busy as exc:
            self._json(503, {"error": str(exc)})
        except (ValueError, RecursionError):
            if not started:
                self._json(400, {"error": "Invalid prompt, settings or context length"})
        except Error:
            # Once audio starts, closing without a terminator signals truncated data.
            if not started:
                self._json(500, {"error": "Generation failed"})


class Server(ThreadingHTTPServer):
    """Bound network handlers independently of the model admission queue."""

    daemon_threads = False

    def __init__(self, pool, port=0):
        super().__init__(("127.0.0.1", port), Handler)
        self.hosts = {f"{name}:{self.server_port}" for name in ("localhost", "127.0.0.1")}
        self.pool = pool
        self.stats_lock = Lock()
        self.disconnects = 0
        self._slots = BoundedSemaphore(pool.capacity + pool.state()["max_queue"] + 4)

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--library")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--positions", type=int, default=384)
    parser.add_argument("--sessions", type=int, default=1)
    parser.add_argument("--max-queue", type=int, default=2)
    parser.add_argument("--vram-mib", type=int, default=0)
    parser.add_argument("--compact-tower", action="store_true")
    parser.add_argument("--preload", action="store_true")
    parser.add_argument("--warmup", help="Use this text for expert calibration")
    args = vars(parser.parse_args())
    port = args.pop("port")
    if args["warmup"] is None:
        del args["warmup"]
    with cuda_pool(**args) as pool, Server(pool, port) as server:
        print(json.dumps(dict(port=server.server_port, **pool.state())), flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()

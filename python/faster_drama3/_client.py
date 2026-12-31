"""Strict local client for the FD3 streaming API."""
from hashlib import sha256
from http.client import HTTPConnection
import json
import re
from time import perf_counter

from ._playback import playback


def receive(stream, start, deadline, sink=None):
    # HTTPResponse.read() discards trailers. Read the bounded FD3 chunk framing
    # directly so a partial utterance can never be reported as a completed run.
    packets = []
    samples = 0
    digest = sha256()
    sound = False
    while True:
        if perf_counter() > deadline:
            raise TimeoutError("speech deadline expired")
        line = stream.readline(32)
        if not re.fullmatch(rb"[0-9a-fA-F]{1,8}\r\n", line):
            raise ValueError("invalid PCM chunk header")
        size = int(line, 16)
        if not size:
            break
        samples += size // 2
        if size % 2 or samples > 4096 * 2048:
            raise ValueError("invalid PCM sample count")
        chunk = stream.read(size)
        if len(chunk) != size or stream.read(2) != b"\r\n":
            raise ValueError("incomplete PCM chunk")
        packets.append((size // 2, (perf_counter()-start)*1000))
        if sink is not None:
            sink(chunk)
        digest.update(chunk)
        sound = sound or any(chunk)
    finish = stream.readline(128).strip().lower()
    if finish != b"x-finish: eos" or stream.readline(2) != b"\r\n":
        raise ValueError("missing EOS or incomplete speech. Check the frame limit and context length")
    end = perf_counter()
    if end > deadline:
        raise TimeoutError("speech deadline expired")
    if not sound:
        raise ValueError("empty or all-zero PCM")
    metrics = playback(packets, (end-start)*1000)
    return dict(metrics, pcm_sha256=digest.hexdigest(), packets=packets)


def speak(port, text, seed, voice, timeout, *, sink=None, options=None, complete=False):
    params = dict(model="drama-3", voice=voice, input=text, seed=seed,
                  response_format="pcm", sample_rate=44100,
                  temperature=0.7, top_k=30, top_p=0.7,
                  timeout_ms=timeout*1000, wait_ms=min(timeout, 60)*1000)
    if options:
        params.update(options)
    body = json.dumps(params)
    connection = HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        start = perf_counter()
        headers = {"Content-Type": "application/json"}
        if complete:
            headers["X-FD3-Complete"] = "1"
        connection.request("POST", "/v1/audio/speech", body, headers)
        with connection.getresponse() as response:
            if response.status != 200:
                try:
                    detail = json.loads(response.read(8192))["error"]["message"]
                except (KeyError, TypeError, ValueError):
                    detail = response.reason
                raise ValueError(f"speech failed with HTTP {response.status}: {detail}")
            if (not response.chunked or response.headers.get_content_type() != "audio/pcm"
                    or response.getheader("X-Audio-Format") != "pcm_s16le; rate=44100; channels=1"):
                raise ValueError("expected 44100 Hz mono PCM from fd3-server")
            return receive(response.fp, start, start+timeout, sink)
    finally:
        connection.close()

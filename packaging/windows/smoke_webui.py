"""Check an extracted Windows WebUI with real CUDA inference and local ASR."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from http.client import HTTPConnection
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import time
import wave


def request(port, path, body=None):
    conn = HTTPConnection("127.0.0.1", port, timeout=120)
    try:
        headers = {"Origin": f"http://127.0.0.1:{port}", "Content-Type": "application/json"}
        conn.request("POST" if body else "GET", path, json.dumps(body) if body else None, headers)
        with conn.getresponse() as response:
            data = response.read()
            if response.status != 200 and not (path == "/health" and response.status == 503):
                raise RuntimeError(path, response.status, data[:512])
            return json.loads(data) if "json" in response.getheader("Content-Type") else data
    finally:
        conn.close()


def speak(port, text, **extra):
    body = dict(model="drama-3", voice="default", input=text, response_format="wav",
                sample_rate=44100, seed=17)
    body.update(extra)
    data = request(port, "/v1/audio/speech", body)
    if body["response_format"] == "pcm":
        return data
    with wave.open(io.BytesIO(data)) as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 44100)
        pcm = wav.readframes(wav.getnframes())
        assert len(pcm) > 1000 and any(pcm)
        print(text, len(pcm), sha256(pcm).hexdigest(), flush=True)
    return data


def exercise(port):
    for url in ("/", "/desk.css", "/desk.js", "/books.js", "/book-parser.js", "/production.js", "/cue-tags.js", "/speech-engine.js", "/voice-warmup.js", "/history.js", "/timing.js", "/upload.js",
                 "/preview.js", "/studio.js", "/recordings.js", "/workbench.js", "/preview.css", "/pcm.js", "/player.js", "/wav.js", "/waveform.js"):
        assert request(port, url)
    initial = request(port, "/health")
    assert initial["ready"] and initial["placement"]["device"] == "cuda"
    assert initial["placement"]["sessions"] == 1
    assert initial["warmup"]["mode"] in ("prefix", "prefault")
    assert not initial["asr"]["loaded"]
    speak(port, "你好，欢迎来试听。", max_frames=8)
    wav = speak(port, "周末一起去看电影吧！")
    assert not request(port, "/health")["asr"]["loaded"]
    ref = dict(audio=base64.b64encode(wav).decode())
    path = "/preview/references"
    clip = dict(ref, transcript="周末一起去看电影吧！")
    saved = request(port, path, dict(action="save", name="smoke-" + os.urandom(8).hex(), **clip))
    try:
        assert request(port, path, dict(action="read", id=saved["id"])) == clip
        assert not request(port, "/health")["asr"]["loaded"]
    finally:
        request(port, path, dict(action="remove", id=saved["id"]))
    ref["transcript"] = request(port, "/preview/transcribe", ref)["text"]
    print("ASR", ref["transcript"], flush=True)
    assert "电影" in ref["transcript"] and request(port, "/health")["asr"]["loaded"]
    text = "先订两张票吧。"
    result = speak(port, text, references=[ref])
    with wave.open(io.BytesIO(result)) as audio:
        assert audio.readframes(audio.getnframes()) == speak(port, text, references=[ref], response_format="pcm")
    assert wav == speak(port, "周末一起去看电影吧！")

    # Exercise the same HTTP path and seed order as the three-take selector.
    refs = [ref, dict(audio=base64.b64encode(result).decode(), transcript=text)]
    before = request(port, "/health")["voices"]
    assert initial["workspace"]["elastic"]
    plan = request(port, "/preview/engine", {"batch": 2})["placement"]
    assert plan["slots"] == initial["placement"]["slots"]
    lanes = plan["sessions"]

    def take(seed):
        return speak(port, "我们一起出发。", references=refs, seed=seed)

    with ThreadPoolExecutor(lanes) as pool:
        group = list(pool.map(take, range(17, 20)))
    trimmed = request(port, "/preview/engine", {"batch": 1})
    assert trimmed["placement"] == initial["placement"]
    after = trimmed["voices"]
    assert after["encodes"] - before["encodes"] == 1
    assert after["hits"] - before["hits"] == 5
    assert group == [take(seed) for seed in range(17, 20)]
    print(f"Verified three two-reference takes across {lanes} session(s)", flush=True)


def instrument(root, dest):
    # Exercise both embedded interpreters. Never edit the extracted runtime.
    shutil.copytree(root, dest, copy_function=os.link,
                    ignore=shutil.ignore_patterns("python314._pth", "data", "voices", "sitecustomize.py"))
    runtime = dest / "app/bin/runtime"
    paths = (root / "app/bin/runtime/python314._pth").read_bytes()
    (runtime / "python314._pth").write_bytes(paths + b"\nimport site\n")
    (runtime / "sitecustomize.py").write_text("""
import sys
print('OFFLINE AUDIT', sys.executable, file=sys.stderr, flush=True)
def deny(event, args):
    if event in ('socket.connect', 'socket.sendto', 'urllib.Request'):
        print('UNEXPECTED NETWORK ACCESS', event, file=sys.stderr, flush=True)
        raise PermissionError(event)
    if event == 'os.startfile':
        print('BROWSER', args[0], file=sys.stderr, flush=True)
        raise OSError('No browser in test')
sys.addaudithook(deny)
""", encoding="ascii")
    return dest


def smoke(root, audit, direct=False):
    model = root / "models/drama3-Q4_K.gguf"
    if direct:
        if audit or model.exists() or not (root / "app/download.json").is_file():
            raise ValueError("Direct download needs a download edition with no installed Q4")
    elif not model.is_file():
        raise ValueError("Provide a fully populated directory. This test never downloads weights.")
    system = Path(os.environ["SystemRoot"])
    command = [system / "System32/cmd.exe", "/d", "/c", "启动配音.cmd", "--no-update"]
    if not audit:
        command.append("--no-browser")
    with TemporaryDirectory(dir=root.parent) as tmp:
        home = Path(tmp)
        if audit:
            root = instrument(root, home / "offline")
        env = dict(SystemRoot=str(system), WINDIR=str(system), USERPROFILE=tmp, TEMP=tmp, TMP=tmp,
                   APPDATA=tmp, LOCALAPPDATA=tmp, PATH=f"{system}/System32;{system}",
                   HTTP_PROXY="http://127.0.0.1:1", HTTPS_PROXY="http://127.0.0.1:1")
        if direct:
            # Override environment and Windows proxy discovery in this process tree only.
            env.update(HTTP_PROXY="", HTTPS_PROXY="", NO_PROXY="*")
        options = dict(cwd=root, env=env, creationflags=subprocess.CREATE_NO_WINDOW)
        log = home / "run.log"
        address = root / "app/data/port"
        if address.exists():
            raise RuntimeError("Start from a fresh extraction with no server running")
        with log.open("wb") as output, subprocess.Popen(
                command + ["--exit-on-stdin-eof"], stdin=subprocess.PIPE, stdout=output,
                stderr=subprocess.STDOUT, **options) as child:
            try:
                # Keep the regular startup timeout separate from a progressing download.
                deadline = time.monotonic() + 120
                while child.poll() is None and time.monotonic() < deadline:
                    if address.is_file() and address.stat().st_size:
                        break
                    time.sleep(0.2)
                else:
                    raise RuntimeError("Server failed to start")
                port = int(address.read_text("ascii"))
                if direct:
                    assert request(port, "/health")["setup"]
                    request(port, "/preview/engine", {"action": "download"})
                    previous = 0
                    while child.poll() is None and time.monotonic() < deadline:
                        state = request(port, "/health")
                        if state["ready"]:
                            break
                        if state.get("setup", {}).get("message"):
                            raise RuntimeError(state["setup"]["message"])
                        if log.stat().st_size > previous:
                            previous = log.stat().st_size
                            deadline = time.monotonic() + 300
                        time.sleep(1)
                    else:
                        raise RuntimeError("Model did not become ready")
                repeat = subprocess.run(command + (["--no-browser"] if audit else []),
                                        input=b"", capture_output=True, timeout=10, **options)
                assert repeat.returncode == 0 and f"127.0.0.1:{port}/".encode() in repeat.stdout
                exercise(port)
            finally:
                child.stdin.close()
                try:
                    child.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    child.kill()
                    raise
                data = log.read_bytes()
                print(data.decode("utf-8", "replace")[-1400:])
            assert child.returncode == 0 and not address.exists()
            assert b"UNEXPECTED NETWORK ACCESS" not in data and b"Traceback" not in data
            if audit:
                assert data.count(b"OFFLINE AUDIT") == 2 and b"fd3-server.exe" in data
                assert f"BROWSER http://127.0.0.1:{port}/".encode() in data
            if direct:
                assert model.is_file() and b"Downloaded" in data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--audit", action="store_true")
    modes.add_argument("--download-direct", action="store_true",
                       help="Fetch Q4 without application proxies, then run the full smoke check")
    args = parser.parse_args()
    smoke(args.directory.resolve(), args.audit, args.download_direct)

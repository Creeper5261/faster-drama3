"""Run from outside the checkout in an isolated installation with an available CUDA device."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import wave
from urllib.request import urlopen, Request

from faster_drama3 import Session, Finish, _bundle, cuda_pool

TEXT = "末班车七点就开了，我们还有五分钟。"
TARGET = "快一点，别把车票落下了！"


def read(path):
    with wave.open(str(path)) as f:
        assert (f.getnchannels(), f.getframerate(), f.getsampwidth()) == (1, 44100, 2)
        pcm = f.readframes(f.getnframes())
    assert any(pcm)
    return pcm


def codes(path):
    rows = [line.split()[2:12] for line in path.read_text().splitlines() if line.startswith("frame ")]
    assert rows and all(len(row) == 10 for row in rows)
    return rows


def smoke(model, folder, reference):
    if not __debug__:
        raise RuntimeError("Smoke checks require assertions")
    assert "FD3_LIBRARY" not in os.environ
    folder.mkdir()
    out = folder / "cli.wav"
    ext = ".exe" if os.name == "nt" else ""
    subprocess.run([_bundle.BIN / ("fd3-inspect" + ext), model, "--summary"], check=True)
    subprocess.run([_bundle.BIN / ("fd3-convert" + ext), "--help"], check=True)
    subprocess.run(["fd3", "generate", "-m", model, "-t", TEXT, "-o", out, "--seed", "17",
                    "--auto", "--compact-tower", "--vram-mib", "4096", "--trace",
                    "--max-frames", "192"], check=True, timeout=240)
    pcm = read(out)
    print("CLI", hashlib.sha256(pcm).hexdigest(), flush=True)
    with Session(model, library=str(_bundle.library())) as session:
        session.cuda(positions=512, vram_mib=4096, compact_tower=True)
        with session.stream(TEXT, seed=17, max_frames=192, trace_path=folder / "sdk.trace") as stream:
            packets = list(stream)
        assert stream.finish == Finish.EOS
        assert len(packets) > 1 and b"".join(packets) == pcm
        assert codes(folder / "sdk.trace") == codes(folder / "cli.wav.trace")
        print("stream", len(packets), stream.finish, flush=True)
        ref = session.encode_wav(reference or out)
        session.set_references([(TEXT, ref)])
        for i in range(2):
            with session.stream(TARGET, seed=901, max_frames=192, trace_path=folder / f"ref{i}.trace") as stream:
                audio = b"".join(stream)
            assert stream.finish == Finish.EOS and any(audio)
            if i == 0:
                with wave.open(str(folder / "icl.wav"), "wb") as f:
                    f.setparams((1, 2, 44100, 0, "NONE", ""))
                    f.writeframes(audio)
            else:
                assert audio == read(folder / "icl.wav")
                assert codes(folder / "ref0.trace") == codes(folder / "ref1.trace")
        print("ICL", hashlib.sha256(audio).hexdigest(), flush=True)
    with cuda_pool(model, positions=512, vram_mib=4096, compact_tower=True) as pool:
        pool.register_voice("guide", (reference or out).read_bytes(), TEXT)
        options = dict(voice="guide", seed=901, max_frames=192)
        assert pool.save(TARGET, folder / "voice.wav", **options) == Finish.EOS
        assert read(folder / "voice.wav") == audio
        with pool.stream(TEXT, seed=17, max_frames=192) as packets:
            assert b"".join(packets) == pcm
        assert packets.finish == Finish.EOS
        print("pool voice and reset matched", flush=True)
    with subprocess.Popen(["fd3-server", "-m", model, "--port", "0", "--device", "cuda",
                           "--positions", "512", "--vram-mib", "4096", "--compact-tower"],
                          stdout=subprocess.PIPE) as server:
        try:
            port = json.loads(server.stdout.readline())["port"]
            origin = f"http://127.0.0.1:{port}"
            with urlopen(origin + "/", timeout=5) as page:
                assert b"/preview.js" in page.read()
            with urlopen(origin + "/voice-warmup.js", timeout=5) as warmup:
                assert b"export class VoiceWarmup" in warmup.read()
            with urlopen(origin + "/preview.js", timeout=5) as module:
                assert module.headers.get_content_type() == "text/javascript"
            data = dict(model="drama-3", input=TEXT, voice="default", response_format="wav", seed=17, max_frames=192)
            req = Request(origin + "/v1/audio/speech", json.dumps(data).encode(),
                          {"Content-Type": "application/json", "Origin": origin})
            with urlopen(req, timeout=180) as response:
                (folder / "server.wav").write_bytes(response.read())
            assert read(folder / "server.wav") == pcm
            print("server PCM matched", flush=True)
        finally:
            server.terminate()
            server.wait(timeout=15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    smoke(args.model, args.output, args.reference)

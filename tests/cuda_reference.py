"""Run with a real model and a fully resident CUDA build. Supply WAV paths optionally."""

import argparse
import io
import os
from pathlib import Path
import random
import struct
import time
import wave

from faster_drama3 import Session


def pcm(count, rate=44100, channels=1):
    rng = random.Random(17)
    data = struct.pack(f"<{count * channels}h", *(rng.randrange(-8192, 8192) for _ in range(count * channels)))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as f:
        f.setparams((channels, 2, rate, 0, "NONE", ""))
        f.writeframes(data)
    return buf.getvalue()


def run(args):
    inputs = [(p.name, p.read_bytes()) for p in args.wav]
    inputs.extend([
        ("partial", pcm(2048 + 1)),
        ("short", pcm(191)),
        ("stereo", pcm(16371, 16000, 2)),
        ("boundary", pcm(192 * 2048)),
        ("fallback", pcm(192 * 2048 + 1)),
    ])
    # Encode the same first WAV cold and after an unrelated, longer clip.
    inputs.append(inputs[0])
    with Session(args.model) as model:
        os.environ.pop("FD3_CUDA_REFERENCE", None)
        expected = [model.encode_wav_bytes(w) for _, w in inputs]
        plan = model.cuda(positions=1024, compact_tower=True, vram_mib=args.vram_mib)
        if plan.slots != 256:
            raise RuntimeError("reference test needs all experts on GPU")
        os.environ["FD3_CUDA_REFERENCE"] = "1"
        failures = []
        for (name, wav), cpu in zip(inputs, expected):
            start = time.monotonic()
            gpu = model.encode_wav_bytes(wav)
            elapsed = (time.monotonic() - start) * 1000
            print(name, "frames", len(cpu[0]), "ms", round(elapsed, 2), "match", gpu == cpu)
            if gpu != cpu:
                failures.append(name)
        if failures:
            raise AssertionError(f"reference codes differ for {failures}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("wav", type=Path, nargs="*")
    parser.add_argument("--vram-mib", type=int, default=22528)
    run(parser.parse_args())

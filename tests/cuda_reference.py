"""Run with a real model and a CUDA build. Supply WAV paths optionally."""

import argparse
import io
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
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
        ("tile-end", pcm(22 * 2048)),
        ("next-tile", pcm(22 * 2048 + 1)),
        ("boundary", pcm(192 * 2048)),
        ("fallback", pcm(192 * 2048 + 1)),
    ])
    # Encode the same first WAV cold and after an unrelated, longer clip.
    inputs.append(inputs[0])
    with Session(args.model) as model:
        expected = [model.encode_wav_bytes(w) for _, w in inputs]
        plan = model.cuda(positions=1024, compact_tower=True, vram_mib=args.vram_mib)
        print(plan)
        # First call precedes state creation. All remaining short references
        # must run on an actual, previously used lane.
        backends = []
        resident = plan.slots == 256
        failures = []
        for (name, wav), cpu in zip(inputs, expected):
            if len(backends) == 1:
                model.speak("测试。", lambda _: None, seed=17, max_frames=3)
            backend = "resident" if resident else "history" if backends else "temporary"
            backends.append("cpu" if len(cpu[0]) > 192 else backend)
            start = time.monotonic()
            gpu = model.encode_wav_bytes(wav)
            elapsed = (time.monotonic() - start) * 1000
            print(name, "frames", len(cpu[0]), "ms", round(elapsed, 2), "match", gpu == cpu)
            if gpu != cpu:
                failures.append(name)
        print("expected", *backends)
        if failures:
            raise AssertionError(f"reference codes differ for {failures}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("wav", type=Path, nargs="*")
    parser.add_argument("--vram-mib", type=int, default=22528)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        run(args)
    else:
        # Windows runtimes can take their own environment snapshot at load.
        # Check the native dispatch trace to catch silent CPU-vs-CPU tests.
        result = subprocess.run(
            [sys.executable, __file__, *sys.argv[1:], "--worker"],
            env=dict(os.environ, FD3_CUDA_REFERENCE="1", FD3_TRACE_REFERENCE="1"),
            capture_output=True, text=True,
        )
        print(result.stdout, end="")
        print(result.stderr, end="", file=sys.stderr)
        result.check_returncode()
        actual = [line.split()[1].split("=")[1] for line in result.stderr.splitlines()
                  if line.startswith("reference backend=")]
        expected = next(line.split()[1:] for line in result.stdout.splitlines()
                        if line.startswith("expected "))
        if not expected or actual != expected:
            raise AssertionError(f"unexpected reference dispatch: {actual}")

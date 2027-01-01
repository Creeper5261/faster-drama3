"""Run with a real model and a CUDA build. Supply WAV paths optionally."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile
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


def check_reuse(model, clips):
    # Compare with a cache-disabled run from CPU reference codes. Each
    # cached request overwrites idle history before restoring its prefix.
    with tempfile.TemporaryDirectory() as tmp:
        def speak(refs, step, *, cancel=False):
            path = Path(tmp) / f"{step}.trace"
            model.set_references(refs)
            pcm = []

            def emit(packet):
                pcm.append(packet)
                return not cancel

            finish = model.speak("A short test.", emit, seed=901, max_frames=8, trace_path=path)
            lines = path.read_text().splitlines()
            reused = next(int(s.split()[3]) for s in lines if s.startswith("schedule "))
            books = [s.split()[2:12] for s in lines if s.startswith("frame ")]
            if not books or not pcm or any(len(row) != 10 for row in books):
                raise AssertionError("empty or incomplete synthesis")
            header = any(line.startswith("icl_header reused=") for line in lines)
            return reused, (books, finish, pcm), header

        model.reset_cache(0)
        voices = [(clips[0][0], clips[0][2]), ("<|speaker:15|> " + clips[1][0], clips[1][2])]
        baseline = [speak([voice], i) for i, voice in enumerate(voices)]
        multi = speak(voices, "both")
        if any(rows or header for rows, _, header in baseline):
            raise AssertionError("unexpected cache hit in control")
        model.reset_cache(512)
        model.warmup_icl()
        model.warmup_icl()
        if model.cache_stats()["entries"] != 1:
            raise AssertionError("expected one reusable reference instruction")
        for step, i in enumerate((0, 1, 0)):
            name, wav, cpu = clips[i]
            codes = model.encode_wav_bytes(wav)
            reused, output, header = speak([(voices[i][0], codes)], f"switch-{step}")
            if header != (step != 2):
                raise AssertionError("expected instruction reuse only on voice misses")
            if codes != cpu or output != baseline[i][1] or bool(reused) != (step == 2):
                raise AssertionError(f"cache or output mismatch on {name}, reused {reused}")
            print("switch", name, "reused", reused, "frames", len(output[0]), "packets", len(output[2]))
        _, (_, finish, packets), header = speak(voices, "cancel", cancel=True)
        if not header or finish.name != "CANCELLED" or packets != multi[1][2][:1]:
            raise AssertionError("multi-reference cancellation did not stop at first packet")
        reused, output, header = speak(voices, "retry")
        if header or not reused or output != multi[1]:
            raise AssertionError("multi-reference replay changed after cancellation")
        model.reset_cache(512)
        if speak(voices, "cleared") != multi:
            raise AssertionError("reset did not clear the prepared instruction")
        # The larger voice snapshot fits but cannot coexist with the header.
        size = model.cache_stats()["bytes"]
        model.reset_cache((size + (1 << 20) - 1) >> 20)
        model.warmup_icl()
        if speak(voices, "evicted") != multi or not model.cache_stats()["evictions"]:
            raise AssertionError("evicting the instruction must revert to the uncached path")
        print("verified multi-reference, cancellation, retry, reset and eviction")


def check_siblings(model_path, budget, tiles, expected):
    # A fork shares weights and the prepared instruction, never the 77 MiB
    # borrowed from its own idle history. Race different recordings and
    # then swap lanes so each restores a prefix produced by its sibling.
    with Session(model_path) as first, tempfile.TemporaryDirectory() as tmp:
        plan = first.cuda(positions=512, compact_tower=True, vram_mib=budget, sessions=2)
        first.speak("Prepare the voices.", lambda _: None, max_frames=16, seed=17)
        with first.fork() as second, ThreadPoolExecutor(max_workers=2) as workers:
            def render(lane, i, stage):
                codes = expected[i] if stage == "control" else lane.encode_wav_bytes(tiles[i][1])
                assert codes == expected[i], "concurrent reference encoder changed codes"
                lane.set_references([(tiles[i][0], codes)])
                packets = []
                path = Path(tmp) / f"{stage}-{i}.trace"
                end = lane.speak("A short test.", packets.append, seed=901, max_frames=8, trace_path=path)
                lines = path.read_text().splitlines()
                books = [line.split()[2:12] for line in lines if line.startswith("frame ")]
                assert books and packets and all(len(row) == 10 for row in books)
                assert any(line.startswith("icl_header reused=") for line in lines) == (stage == "cold")
                reused = next(int(line.split()[3]) for line in lines if line.startswith("schedule "))
                assert bool(reused) == (stage == "swap")
                return books, end, packets

            first.reset_cache(0)
            control = [render(first, i, "control") for i in range(2)]
            first.reset_cache(512)
            second.warmup_icl()
            for label, lanes in (("cold", (first, second)), ("swap", (second, first))):
                futures = [workers.submit(render, lane, i, label) for i, lane in enumerate(lanes)]
                assert [f.result() for f in futures] == control, "cross-lane generation mismatch"
            print("verified concurrent encoding and cross-lane reuse", plan)
            return ["resident" if plan.slots == 256 else "history"] * 4


def run(args):
    inputs = [("short", pcm(191)), *((p.name, p.read_bytes()) for p in args.wav)]
    inputs.extend([
        ("partial", pcm(2048 + 1)),
        ("stereo", pcm(16371, 16000, 2)),
        ("boundary", pcm(192 * 2048)),
        ("fallback", pcm(192 * 2048 + 1)),
    ])
    # Exercise both sides of the waveform tile boundary in the switching test.
    tiles = [("tile-end", pcm(22 * 2048)), ("next-tile", pcm(22 * 2048 + 1))]
    tile_start = len(inputs)
    inputs.extend(tiles)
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
        if failures:
            raise AssertionError(f"reference codes differ for {failures}")
        if not resident:
            clips = [(name, wav, cpu) for (name, wav), cpu in zip(tiles, expected[tile_start:])]
            check_reuse(model, clips)
            backends.extend(["history"] * 3)
    if args.siblings:
        backends.extend(check_siblings(args.model, args.vram_mib, tiles, expected[tile_start:]))
    print("expected", *backends)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("wav", type=Path, nargs="*")
    parser.add_argument("--vram-mib", type=int, default=22528)
    parser.add_argument("--siblings", action="store_true", help="Also verify two concurrent CUDA lanes")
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
            raise AssertionError(
                f"unexpected reference dispatch: {actual}, expected {expected}. "
                "A full expert bank needs 1280 MiB extra for the resident encoder."
            )

"""Measure reference-prefix reuse in one process per condition, excluding model open.

Run with Python on the benchmark host. The measured process is the native CLI.
Use previously encoded references so neither condition pays for the WAV encoder.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
from statistics import median
import subprocess
import wave


def measure(args, seed, cached):
    dest = args.output / f"{seed}-{'reuse' if cached else 'rebuild'}"
    dest.mkdir()
    command = [str(args.exe.resolve()), "-m", str(args.model.resolve()),
               "--ref-codes", str(args.codes.resolve()), "--ref-text", args.transcript,
               "--seed", str(seed), "--max-frames", str(args.frames), "--cuda",
               "--cpu-layers", "40", "--slots", str(args.slots), "--vram-mib", str(args.budget),
               "--adaptive-slots", "--l2-prefetch", "--compact-tower", "--batch-prefill",
               "--pipeline", "--async-dac", "--short-packets", "-o", "out.wav"]
    if args.trace:
        command.append("--trace")
    if cached:
        command.append("--cache-prefix")
    for text in args.text:
        command.extend(("-t", text))
    (dest / "command.json").write_text(json.dumps(command, ensure_ascii=False), encoding="utf-8")
    with (dest / "run.log").open("wb") as log:
        subprocess.run(command, cwd=dest, check=True, stdout=log, stderr=subprocess.STDOUT)
    reports = []
    for line in (dest / "run.log").read_text(encoding="utf-8").splitlines():
        m = re.fullmatch(r"(out(?:-\d+)?\.wav) frames=(\d+) finish=(\w+) first_s=(\S+) total_s=(\S+)", line)
        if not m:
            continue
        name, n, reason, first, total = m.groups()
        with wave.open(str(dest / name), "rb") as wav:
            if (reason != "eos" or int(n) < 1 or wav.getnframes() != int(n)*2048
                    or wav.getnchannels() != 1 or wav.getsampwidth() != 2 or wav.getframerate() != 44100):
                raise ValueError(f"{name}: unexpected finish or PCM format")
            pcm = wav.readframes(wav.getnframes())
            if len(pcm) != 4096*int(n):
                raise ValueError("incomplete WAV")
        reports.append(dict(seed=seed, cached=cached, index=len(reports), frames=int(n),
                            first_ms=float(first)*1000, total_ms=float(total)*1000,
                            pcm=hashlib.sha256(pcm).hexdigest()))
    if len(reports) != len(args.text):
        raise ValueError("missing timing rows")
    return reports


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("exe", "model", "codes", "output"):
        p.add_argument("--"+field, type=Path, required=True)
    p.add_argument("--text", action="append", required=True)
    p.add_argument("--transcript", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[17, 901])
    p.add_argument("--trace", action="store_true", help="separate instrumented run with codebook checks")
    p.add_argument("--frames", type=int, default=256)
    p.add_argument("--slots", type=int, default=11)
    p.add_argument("--budget", type=int, default=4096)
    args = p.parse_args()
    if len(args.text) < 2 or len(set(args.text)) != len(args.text):
        p.error("supply at least two different target texts in the same context bucket")
    if len(set(args.seeds)) != len(args.seeds):
        p.error("seeds must be distinct")
    args.output.mkdir()
    rows = []
    for i, seed in enumerate(args.seeds):
        order = [False, True] if i % 2 == 0 else [True, False]
        pair = {v: measure(args, seed, v) for v in order}
        for off, on in zip(pair[False], pair[True]):
            if off["pcm"] != on["pcm"]:
                raise ValueError(f"seed {seed}, text {off['index']}: PCM mismatch")
            if args.trace:
                from codebook import compare, read
                name = "out" + (f"-{off['index']+1}" if off["index"] else "") + ".wav.trace"
                traces = []
                for policy in ("rebuild", "reuse"):
                    with (args.output / f"{seed}-{policy}" / name).open() as f:
                        traces.append(read(f))
                diff = compare(*traces)
                if not diff["equal"] or any(diff["first_"+k] for k in ("layers", "routes", "draws")):
                    raise ValueError(f"determinism failure: {diff}")
                if traces[0]["reused"] or bool(traces[1]["reused"]) != bool(on["index"]):
                    raise ValueError(f"unexpected cache result: {diff}")
                on["reused"] = traces[1]["reused"]
            rows.extend((off, on))
        (args.output / "records.json").write_text(json.dumps(rows, indent=2))
    for cached in (False, True):
        # The first request builds the device state and is never a cache hit.
        warm = [r for r in rows if r["cached"] == cached and r["index"] > 0]
        print("cache", cached, "n", len(warm), "median first_ms", median(r["first_ms"] for r in warm),
              "median total_ms", median(r["total_ms"] for r in warm))


if __name__ == "__main__":
    main()

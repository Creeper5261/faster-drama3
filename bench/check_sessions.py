"""Audit one or more session_sweep output directories, including repeated trials."""
import argparse
import json
from math import ceil
from pathlib import Path
from statistics import median


def audit(paths, buffer_ms):
    pcm = {}
    codes = {}
    for path in paths:
        data = json.loads((path / "results.json").read_text(encoding="utf-8"))
        rows = data["requests"]
        n = data["placement"]["sessions"]
        if len(data["warm"]) != n or len(rows) != data["summary"]["requests"]:
            raise ValueError(f"Incomplete run: {path}")
        for row in data["warm"] + rows:
            key = row["case"]
            if row["finish"] != "EOS" or pcm.setdefault(key, row["pcm"]) != row["pcm"]:
                raise ValueError(f"EOS or PCM mismatch: {path}, case {key}")
        traces = [(row, path / f"warm-{i}.trace") for i, row in enumerate(data["warm"])]
        if data.get("check_codes"):
            traces.extend((row, path / f"check-{i}.trace") for i, row in enumerate(rows))
        for row, trace in traces:
            lines = trace.read_text(encoding="utf-8").splitlines()
            if data.get("check_codes") and (
                    data["placement"]["slots"] != 256 or
                    any(line.startswith("timing phase=decode ") for line in lines)):
                raise ValueError(f"Trace bypasses the resident path, check FD3_BATCH_BENCH: {trace}")
            frames = []
            for line in lines:
                if line.startswith("frame "):
                    fields = line.split()
                    if len(fields) != 13 or int(fields[1]) != len(frames):
                        raise ValueError(f"Malformed frame: {trace}")
                    frames.append(tuple(map(int, fields[2:12])))
            if not lines or lines[-1] != "finish eos":
                raise ValueError(f"Missing EOS in {trace}")
            key = row["case"]
            if (not frames or any(len(frame) != 10 for frame in frames)
                    or len(frames) * 2048 != round(row["seconds"] * 44100)
                    or codes.setdefault(key, frames) != frames):
                raise ValueError(f"Code mismatch or incomplete trace: {path}, case {key}")
        peak = max(sum(q["start"] <= r["start"] < q["end"] for q in rows) for r in rows)
        if peak != n:
            raise ValueError(f"Observed {peak} simultaneous requests, expected {n}: {path}")
        span = max(r["end"] for r in rows) - min(r["start"] for r in rows)
        first = []
        underruns = 0
        for row in rows:
            packets = row["packets"]
            first.append(1000 * (packets[0][0] - row["start"]))
            # Start playback a fixed interval after first PCM. Check every later deadline.
            deadline = packets[0][0] + buffer_ms / 1000
            missed = False
            for arrival, samples in packets:
                missed |= arrival > deadline
                deadline += samples / 44100
            underruns += missed
        yield dict(sessions=n, count=len(rows), throughput=sum(r["seconds"] for r in rows) / span,
                   first_p50_ms=median(first), first_p95_ms=sorted(first)[ceil(.95 * len(rows)) - 1],
                   slowest=min(r["seconds"] / (r["end"] - r["start"]) for r in rows),
                   buffer_ms=buffer_ms, underrun_requests=underruns)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--buffer-ms", type=int, default=200)
    args = parser.parse_args()
    if args.buffer_ms < 0:
        parser.error("Playback buffer must be nonnegative")
    for result in audit(args.runs, args.buffer_ms):
        print(json.dumps(result))

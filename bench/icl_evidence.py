"""Validate a four-scenario run against its workload, reference and emitted PCM.

Each streaming adapter saves spec.json (seed, plan, engine and cfg), log
(REF then RESULT per request), refN.txt (book-major integer codes, empty
when unconditioned) and audioN.wav. The common input codes are frame-major.
"""
from dataclasses import asdict
from hashlib import sha256
import argparse
import csv
import json
import math
from pathlib import Path
import wave

if __package__:
    from .icl_matrix import schedule, score, summarize
    from .stream_metrics import FRAME, read_events
else:
    from icl_matrix import schedule, score, summarize
    from stream_metrics import FRAME, read_events


def read_reference(path):
    frames = [list(map(int, row.split())) for row in path.read_text().splitlines()]
    if not frames or any(len(frame) != 10 for frame in frames):
        raise ValueError("expected ten codebooks per reference frame")
    return [code for book in zip(*frames) for code in book]


def reference_diff(source, actual, expected):
    """Count mismatches by codebook. WAV encoders may disagree."""
    if source not in {"none", "wav", "codes"}:
        raise ValueError("unknown input")
    if not expected or len(expected) % 10:
        raise ValueError("invalid reference length")
    if len(actual) != (0 if source == "none" else len(expected)):
        raise ValueError("unexpected active reference length")
    n = len(expected) // 10
    for values in (actual, expected):
        if any(not 0 <= v < 4096 for v in values):
            raise ValueError("invalid reference code")
    if source == "none":
        return []
    if source == "codes" and actual != expected:
        raise ValueError("prepared reference changed")
    return [sum(a != b for a, b in zip(actual[j:j+n], expected[j:j+n]))
            for j in range(0, len(actual), n)]


def read_pcm(path, frames):
    with wave.open(str(path), "rb") as w:
        if (w.getnchannels(), w.getframerate(), w.getsampwidth(), w.getnframes()) != (
                1, 44100, 2, frames * FRAME):
            raise ValueError(f"{path}: PCM shape differs from trace")
        data = w.readframes(w.getnframes())
    if len(data) != frames * FRAME * 2 or not any(data):
        raise ValueError(f"{path}: incomplete or silent output")
    return data


def check_capacity(row, meta, context, limit):
    """Validate REF count ms prompt_rows finish max_frames for a manual FD3 plan.

    The first request reserves the prompt plus the requested frame limit.
    A short warmup can otherwise charge CUDA reallocation to the first WAV.
    """
    if len(meta) != 5:
        raise ValueError("missing FD3 capacity evidence")
    rows, frames = int(meta[2]), int(meta[4])
    if rows < 1 or frames < row["frames"] or rows + frames > context:
        raise ValueError("request exceeds context or frame budget")
    if row["phase"] == "warmup":
        if rows + frames != context or meta[3] != "EOS":
            raise ValueError("incomplete warmup reservation")
    elif frames != limit:
        raise ValueError("inconsistent scored frame limit")
    row.update(prompt_rows=rows, max_frames=frames, finish=meta[3])


def check_run(folder, workload, reference):
    spec = json.loads((folder / "spec.json").read_text(encoding="utf-8"))
    if json.loads((folder / "exit.json").read_text())["returncode"] != 0:
        raise ValueError("process failed")
    seeds = workload["seed"]
    seed = spec["seed"]
    if seed not in seeds or len(set(seeds)) != len(seeds):
        raise ValueError("invalid seed schedule")
    plan = schedule(workload["warmup"], workload["targets"], seeds.index(seed) % 2)
    if spec["plan"] != [asdict(r) for r in plan]:
        raise ValueError("request order differs from workload")
    log = folder / "log"
    rows = score(plan, read_events(log), workload["frames_limit"])
    refs = []
    pending = False
    for line in log.read_text(errors="replace").splitlines():
        if line.startswith("REF "):
            if pending or len(line.split()) < 3:
                raise ValueError("duplicate or incomplete reference record")
            refs.append(line.split()[1:])
            pending = True
        if line.startswith("RESULT "):
            if not pending:
                raise ValueError("missing reference record")
            pending = False
    for i, (row, meta) in enumerate(zip(rows, refs, strict=True), 1):
        actual = list(map(int, (folder / f"ref{i}.txt").read_text().split()))
        ms = float(meta[1])
        if (len(actual) != int(meta[0]) or not math.isfinite(ms) or
                not 0 <= ms < row["first_ms"] or (ms > 0) != (row["source"] == "wav")):
            raise ValueError("invalid reference timing or count")
        if spec["engine"] == "fd":
            check_capacity(row, meta, workload["context"], workload["frames_limit"])
        diff = reference_diff(row["source"], actual, reference)
        pcm = read_pcm(folder / f"audio{i}.wav", row["frames"])
        row.update(index=i, seed=seed, encode_ms=ms, differences=diff,
                   pcm_sha256=sha256(pcm).hexdigest())
    with (folder / "gpu.csv").open() as f:
        reader = csv.reader(f)
        next(reader)
        memory = [int(line[1].split()[0]) for line in reader]
    if len(memory) < 2 or min(memory) <= 0:
        raise ValueError("missing GPU telemetry")
    return dict(engine=spec["engine"], config=spec["cfg"], seed=seed,
                baseline_mib=memory[0], peak_mib=max(memory),
                delta_mib=max(memory)-memory[0], requests=rows)


def cohort(runs, seeds):
    if not runs or len(set(seeds)) != len(seeds) or sorted(r["seed"] for r in runs) != sorted(seeds):
        raise ValueError("missing or duplicated seed")
    if any(r["engine"] != runs[0]["engine"] or r["config"] != runs[0]["config"] for r in runs):
        raise ValueError("cannot pool different configurations")
    return dict(summary=summarize([row for run in runs for row in run["requests"]]),
                runs=runs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("workload", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("folders", nargs="+", type=Path)
    args = p.parse_args()
    job = json.loads(args.workload.read_text(encoding="utf-8"))
    books = read_reference(args.reference)
    result = cohort([check_run(path, job, books) for path in args.folders], job["seed"])
    print(json.dumps(result, ensure_ascii=False, indent=2))

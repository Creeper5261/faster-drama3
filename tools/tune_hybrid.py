"""Compare CPU expert schedules with the existing local CUDA benchmark."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

KEYS = ("DECODE_THREADS", "PREFILL_THREADS", "SPINS", "ADAPTIVE_SPIN", "PHYSICAL_CORES", "FUSE_PACK", "HIGH_QOS")


def candidate(spec):
    values = spec.split(",")
    if len(values) == len(KEYS)-1:
        values.append("0")
    if len(values) != len(KEYS) or any(not v.isascii() or not v.isdecimal() for v in values):
        raise argparse.ArgumentTypeError("expected decode,prefill,spins,adaptive,physical,fuse")
    decode, prefill, spins, *flags = map(int, values)
    if not (0 < min(decode, prefill) and max(decode, prefill, spins) < 2**32 and max(flags) <= 1):
        raise argparse.ArgumentTypeError("use positive thread counts, unsigned spins and 0/1 flags")
    return {"FD3_" + k: str(int(v)) for k, v in zip(KEYS, values)}


def trial(args, settings, path):
    env = os.environ.copy()
    for key in KEYS:
        env.pop("FD3_" + key, None)
    env.update(settings, FD3_SCHEDULE_TRACE="1")
    command = [sys.executable, "-m", "faster_drama3", "bench", "-m", args.model,
               "--library", args.library, "--compact-tower", "--vram", args.vram,
               "--sessions", str(args.sessions), "--clients", str(args.sessions),
               "--positions", "512", "--seed", "17", "--repeat", str(args.repeat),
               "--phases", "--brief", "--report", str(path)]
    result = subprocess.run(command, env=env, stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE, timeout=args.timeout)
    log = result.stderr.decode(errors="replace")
    if result.returncode or "fd3 schedule " not in log or "fd3 team participants=" not in log:
        raise RuntimeError("Check the model and scheduling-enabled CUDA library\n" + log[-1000:])
    if settings:
        expected = "fd3 schedule decode={} prefill={} spins={} adaptive={} physical={} fuse={} qos={}".format(
            *(settings["FD3_" + k] for k in KEYS))
        if expected not in log:
            raise RuntimeError("Native schedule did not match the candidate")
        if "fd3 worker " in log or (settings["FD3_HIGH_QOS"] == "1" and sys.platform != "win32"):
            raise RuntimeError("Worker scheduling hint unavailable")
        if settings["FD3_PHYSICAL_CORES"] == "1" and not any(
            line.startswith("fd3 team ") and not line.endswith("preferred=0")
            for line in log.splitlines()
        ):
            raise RuntimeError("No Windows physical-core hints available")
    report = json.loads(path.read_text(encoding="utf8"))
    summary = report["summary"]
    plan = summary["placement"]
    if not 0 < plan["slots"] < 256 or plan["sessions"] != args.sessions:
        raise RuntimeError("Expected partially resident CUDA experts and requested concurrency")
    if summary["pcm_verified_inputs"] != summary["input_count"]:
        raise RuntimeError("Incomplete benchmark")
    hot = summary["phases"]["hot"]
    result = dict(throughput=hot["throughput_x"], first_p95=hot["first_ms"]["p95"],
                  stalls=hot["stalled_requests"], slots=plan["slots"])
    digest = [(r["index"], r["pcm_sha256"]) for r in report["trials"]["hot"]]
    if not digest or len(digest) != summary["input_count"] * args.repeat:
        raise RuntimeError("Incomplete Hot phase")
    return result, sorted(digest)


def qualifies(control, test):
    return (test["throughput"] > control["throughput"] and
            test["first_p95"] <= control["first_p95"] and test["stalls"] <= control["stalls"])


def calibrate(args, folder):
    # Isolate each library load. Require the win to survive reversing the order.
    profiles = [{}] + args.candidate
    rounds = [[] for _ in profiles]
    reference = None
    for order in (range(len(profiles)), reversed(range(len(profiles)))):
        for i in order:
            row, digest = trial(args, profiles[i], folder / f"{i}-{len(rounds[i])}.json")
            identity = (row["slots"], digest)
            if reference is None:
                reference = identity
            if reference != identity:
                raise RuntimeError("PCM or GPU placement changed between trials")
            rounds[i].append(row)
            print(i, row, flush=True)
    winners = [i for i in range(1, len(profiles))
               if all(qualifies(a, b) for a, b in zip(rounds[0], rounds[i]))]
    best = max(winners, key=lambda i: min(r["throughput"] for r in rounds[i]), default=0)
    return dict(sessions=args.sessions, vram=args.vram, profiles=profiles, observations=rounds,
                recommended_environment=profiles[best])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--library", required=True)
    parser.add_argument("--vram", required=True)
    parser.add_argument("--sessions", type=int, choices=(1, 2), default=1)
    parser.add_argument("--repeat", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--candidate", action="append", type=candidate, required=True,
                        help="decode,prefill,spins,adaptive,physical,fuse[,qos]")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output filename")
    with TemporaryDirectory() as temp:
        report = calibrate(args, Path(temp))
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=2)
    print("Recommended environment", report["recommended_environment"])

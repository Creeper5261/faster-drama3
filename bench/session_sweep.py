"""Compare shared-weight CUDA session counts with identical work and no HTTP queue."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from threading import Barrier
from time import perf_counter

from faster_drama3 import cuda_pool

CASES = (
    ("明天早上八点十七分，我在车站等你。", 17),
    ("你听，外面下雨了。", 901),
    ("The last train leaves at seven. We have five minutes.", 17),
)


def trial(pool, case, barrier=None, trace=None):
    text, seed = CASES[case]
    packets = []
    audio = bytearray()

    def receive(chunk):
        packets.append((perf_counter(), len(chunk) // 2))
        audio.extend(chunk)

    if barrier:
        barrier.wait(timeout=60)
    start = perf_counter()
    finish = pool.speak(text, receive, seed=seed, max_frames=420, temperature=0.7,
                        top_p=0.7, top_k=30, trace_path=trace)
    end = perf_counter()
    if finish.name != "EOS" or not packets or not any(audio):
        raise RuntimeError(f"Invalid audio for case {case}: {finish.name}")
    return dict(case=case, start=start, end=end, packets=packets, pcm=sha256(audio).hexdigest(),
                seconds=len(audio) / 88200, finish=finish.name)


def run(args):
    n = args.sessions
    count = args.repeat * len(CASES)
    if not 1 <= n <= count:
        raise ValueError("Provide at least one request per session")
    args.output.mkdir(parents=True, exist_ok=False)
    with cuda_pool(args.model, library=args.library, positions=512, sessions=n,
                   compact_tower=True, vram_mib=args.vram) as pool, ThreadPoolExecutor(n) as workers:
        placement = pool.state()["placement"]
        print(json.dumps(placement), flush=True)
        # Exercise every worker and collect a separate trace outside the timed region.
        barrier = Barrier(n)
        warm = [workers.submit(trial, pool, i % len(CASES), barrier,
                               args.output / f"warm-{i}.trace") for i in range(n)]
        checks = [job.result() for job in warm]
        barrier = Barrier(n)
        jobs = [workers.submit(trial, pool, i % len(CASES), barrier if i < n else None)
                for i in range(count)]
        rows = [job.result() for job in jobs]
    span = max(r["end"] for r in rows) - min(r["start"] for r in rows)
    first = sorted((r["packets"][0][0] - r["start"]) * 1000 for r in rows)
    rates = [r["seconds"] / (r["end"] - r["start"]) for r in rows]
    result = dict(sessions=n, requests=count, elapsed_s=span,
                  throughput=sum(r["seconds"] for r in rows) / span,
                  min_rate=min(rates), p95_ms=first[ceil(.95 * count) - 1])
    (args.output / "results.json").write_text(json.dumps(dict(
        summary=result, placement=placement, warm=checks, requests=rows)), encoding="utf-8")
    print(json.dumps(result), flush=True)
    for case in range(len(CASES)):
        if len({r["pcm"] for r in rows + checks if r["case"] == case}) != 1:
            raise RuntimeError(f"PCM divergence for case {case}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("output", type=Path)
    parser.add_argument("--library")
    parser.add_argument("--sessions", type=int, required=True)
    parser.add_argument("--repeat", type=int, default=8)
    parser.add_argument("--vram", type=int, default=0, help="MiB, zero for full GPU residency")
    run(parser.parse_args())

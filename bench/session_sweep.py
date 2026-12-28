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


VARIED = CASES + (
    ("Are you sure? I thought the library was closed.", 38),
    ("先别开灯，让我看看窗外。", 105),
    ("等一下！你的钥匙还在这里。", 99),
    ("Maybe we can try again tomorrow morning.", 8),
    ("今天下午三点，会议室见。", 910),
    ("雨停了，我们走吧。", 22),
    ("There are two more boxes by the door.", 437),
    ("要不要给大家带点热咖啡？", 30),
    ("别着急，下一班车马上就到。", 44),
)


def trial(pool, case, barrier=None, trace=None, cases=CASES, *, voice="default", max_frames=420):
    text, seed = cases[case]
    packets = []
    audio = bytearray()

    def receive(chunk):
        packets.append((perf_counter(), len(chunk) // 2))
        audio.extend(chunk)

    if barrier:
        barrier.wait(timeout=60)
    start = perf_counter()
    finish = pool.speak(text, receive, seed=seed, voice=voice, max_frames=max_frames, temperature=0.7,
                        top_p=0.7, top_k=30, trace_path=trace)
    end = perf_counter()
    if finish.name != "EOS" or not packets or not any(audio):
        raise RuntimeError(f"Invalid audio for case {case}: {finish.name}")
    return dict(case=case, start=start, end=end, packets=packets, pcm=sha256(audio).hexdigest(),
                seconds=len(audio) / 88200, finish=finish.name)


def run(args):
    n = args.sessions
    cases = VARIED if args.varied else CASES
    count = args.repeat * len(cases)
    if not 1 <= n <= count:
        raise ValueError("Provide at least one request per session")
    args.output.mkdir(parents=True, exist_ok=False)
    with cuda_pool(args.model, library=args.library, positions=512, sessions=n,
                   compact_tower=True, vram_mib=args.vram) as pool, ThreadPoolExecutor(n) as workers:
        placement = pool.state()["placement"]
        print(json.dumps(placement), flush=True)
        # Exercise every worker and collect a separate trace outside the timed region.
        barrier = Barrier(n)
        warm = [workers.submit(trial, pool, i % len(cases), barrier,
                               args.output / f"warm-{i}.trace", cases) for i in range(n)]
        checks = [job.result() for job in warm]
        if args.check_codes:
            # Cancel amid other live requests, then reuse every session below.
            barrier = Barrier(n)

            def cancel():
                barrier.wait(timeout=60)
                return pool.speak(cases[0][0], lambda _: False, seed=17, max_frames=420)

            stopped = workers.submit(cancel)
            others = [workers.submit(trial, pool, i % len(cases), barrier, None, cases)
                      for i in range(1, n)]
            if stopped.result().name != "CANCELLED":
                raise RuntimeError("Expected cancellation at first PCM")
            for i, job in enumerate(others, 1):
                if job.result()["pcm"] != checks[i]["pcm"]:
                    raise RuntimeError("Concurrent cancellation changed another stream")
        barrier = Barrier(n)
        jobs = [workers.submit(trial, pool, i % len(cases), barrier if i < n else None,
                               args.output / f"check-{i}.trace" if args.check_codes else None, cases)
                for i in range(count)]
        rows = [job.result() for job in jobs]
    span = max(r["end"] for r in rows) - min(r["start"] for r in rows)
    first = sorted((r["packets"][0][0] - r["start"]) * 1000 for r in rows)
    rates = [r["seconds"] / (r["end"] - r["start"]) for r in rows]
    result = dict(sessions=n, requests=count, elapsed_s=span,
                  throughput=sum(r["seconds"] for r in rows) / span,
                  min_rate=min(rates), p95_ms=first[ceil(.95 * count) - 1])
    (args.output / "results.json").write_text(json.dumps(dict(
        summary=result, placement=placement, check_codes=args.check_codes, warm=checks, requests=rows)), encoding="utf-8")
    print(json.dumps(result), flush=True)
    for case in range(len(cases)):
        if len({r["pcm"] for r in rows + checks if r["case"] == case}) != 1:
            raise RuntimeError(f"PCM divergence for case {case}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--varied", action="store_true", help="Twelve different prompts and seeds")
    parser.add_argument("--check-codes", action="store_true",
                        help="Trace every request for correctness only. Build with FD3_BATCH_BENCH.")
    parser.add_argument("model")
    parser.add_argument("output", type=Path)
    parser.add_argument("--library")
    parser.add_argument("--sessions", type=int, required=True)
    parser.add_argument("--repeat", type=int, default=8)
    parser.add_argument("--vram", type=int, default=0, help="MiB, zero for full GPU residency")
    run(parser.parse_args())

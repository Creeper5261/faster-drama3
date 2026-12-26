"""Native streaming benchmark. Supply one utterance per UTF-8 line.

Example: PYTHONPATH=python FD3_LIBRARY=... python bench/long_context.py
    MODEL SCRIPT OUT --positions 5632 --limit 4096 --mode single

Use the same input at different reservations, then vary length within one
reservation. Capture a separate run with --trace to diagnose route costs.
"""
import argparse
from array import array
from bisect import bisect_left, bisect_right
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from hashlib import sha256
import json
import subprocess
import sys
from math import ceil
from pathlib import Path
from threading import Barrier
from time import perf_counter, sleep
import wave

from stream_metrics import FRAME, MS, measure, overlap, percentile


def summarize(packets, wall_ms, buffer_ms=200):
    samples = sum(n for n, _ in packets)
    if (len(packets) == 1 and samples > 0 and samples % FRAME == 0
            and 0 <= packets[0][1] <= wall_ms):
        return dict(frames=samples//FRAME, first_ms=packets[0][1], wall_ms=wall_ms,
                    audio_s=samples//FRAME*MS/1000, insufficient_packets=True)
    r = measure(samples, wall_ms, packets)
    r.update(whole_x=r["frames"]*MS/wall_ms, steady_x=r["span_frames"]*MS/r["span_ms"],
             audio_s=r["frames"]*MS/1000, stall_ms=max(0, r["extra_buffer_ms"]-buffer_ms),
             p95_gap_ms=percentile([b[1]-a[1] for a, b in zip(packets, packets[1:])], 95))
    # Compare intervals between real callbacks. Never interpolate through a stall.
    ends, times, end = [], [], 0
    for count, t in packets:
        end += count // FRAME
        ends.append(end)
        times.append(t)
    width = ceil(10000/MS)
    windows = []
    for i, start in enumerate(ends):
        j = bisect_left(ends, start+width)
        if j == len(ends):
            break
        elapsed = times[j]-times[i]
        windows.append(dict(begin=start, end=ends[j], wall_ms=elapsed,
                            ms_per_frame=elapsed/(ends[j]-start)))
    r["windows"] = windows
    if windows:
        r["first10"] = windows[0]
        i = bisect_right(ends, ends[-1]-width)-1
        if windows[-1]["end"] != ends[-1]:
            elapsed = times[-1]-times[i]
            windows.append(dict(begin=ends[i], end=ends[-1], wall_ms=elapsed,
                                ms_per_frame=elapsed/(ends[-1]-ends[i])))
        r["last10"] = windows[-1]
        r["worst10"] = max(windows, key=lambda w: w["ms_per_frame"])
    return r


def dump(path, value):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def board_stats(index, baseline, samples, budget):
    if len(samples) < 2:
        raise RuntimeError("no GPU samples")
    peak = max(samples)
    delta = peak - baseline
    # A zero request lets the runtime plan against available memory.
    return dict(index=index, samples=len(samples), baseline_mib=baseline,
                peak_mib=peak, delta_mib=delta,
                within_budget=delta <= budget if budget else None)


@contextmanager
def gpu_samples(index, directory, meta):
    """Optional whole-board sampling. Other applications can perturb this delta."""
    if index is None:
        yield
        return
    cmd = ["nvidia-smi", "-i", str(index), "--query-gpu=memory.used,temperature.gpu,clocks.sm",
           "--format=csv,noheader,nounits"]
    first = subprocess.check_output(cmd, text=True, timeout=10).strip()
    baseline = int(first.split(",")[0])
    path = directory/"gpu.csv"
    with path.open("w") as f:
        f.write(first+"\n")
        f.flush()
        with subprocess.Popen([*cmd, "-lms", "40"], stdout=f) as proc:
            try:
                sleep(.2)
                if proc.poll() is not None:
                    raise RuntimeError("GPU monitor failed to launch")
                yield
                if proc.poll() is not None:
                    raise RuntimeError("GPU monitor stopped before the workload")
            finally:
                if proc.poll() is None:
                    proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    samples = [int(s.split(",")[0]) for s in path.read_text().splitlines() if s.strip()]
    meta["board"] = board_stats(index, baseline, samples, meta["budget"])


def signal_check(pcm, finish, threshold_db=-50, max_quiet_s=2.):
    """Report the longest quiet interval, including gaps before EOS."""
    samples = array("h")
    samples.frombytes(pcm)
    if sys.byteorder != "little":
        samples.byteswap()
    if not samples or len(samples)%FRAME:
        raise ValueError("missing or partial frame")
    threshold = FRAME * 32768**2 * 10**(threshold_db/10)
    quiet = longest = begin = 0
    for offset in range(0, len(samples), FRAME):
        frame = samples[offset:offset+FRAME]
        quiet = quiet+1 if sum(x*x for x in frame) <= threshold else 0
        if quiet > longest:
            longest = quiet
            begin = offset//FRAME+1-longest
    seconds = longest*MS/1000
    return dict(quiet_tail_s=quiet*MS/1000, longest_quiet_s=seconds, quiet_begin_s=begin*MS/1000,
                threshold_db=threshold_db, max_quiet_s=max_quiet_s,
                eligible=finish == "EOS" and seconds <= max_quiet_s and longest*FRAME < len(samples))


def playable(row):
    return row["signal"]["eligible"] and row["metrics"].get("stall_ms") == 0


def synth(session, text, key, args, start_barrier=None):
    stem = args.out / key
    rows = session.prompt_rows(text)
    limit = args.limit
    if rows+limit > args.positions:
        raise ValueError(f"{key}: {rows} prompt rows + {limit} frames exceed requested positions")
    settings = dict(seed=args.seed, max_frames=limit)
    if args.trace:
        settings["trace_path"] = stem.with_suffix(".trace")
    data, packets = [], []

    def receive(chunk):
        packets.append((len(chunk)//2, perf_counter()))
        data.append(chunk)

    if start_barrier:
        start_barrier.wait(timeout=30)
    start = perf_counter()
    finish = session.speak(text, receive, **settings)
    wall = (perf_counter()-start)*1000
    pcm = b"".join(data)
    with wave.open(str(stem.with_suffix(".wav")), "wb") as wav:
        wav.setparams((1, 2, 44100, 0, "NONE", "NONE"))
        wav.writeframes(pcm)
    events = [(n, (t-start)*1000) for n, t in packets]
    row = dict(key=key, seed=args.seed, finish=finish.name, limit=limit, prompt=rows, text=text,
               sha256_pcm=sha256(pcm).hexdigest(), start_ms=start*1000, wall_ms=wall, packets=events)
    dump(stem.with_suffix(".json"), row)
    row["signal"] = signal_check(pcm, finish.name)
    r = summarize(events, wall)
    row["metrics"] = r
    dump(stem.with_suffix(".json"), row)
    print(key, finish.name, "max_quiet_s", round(row["signal"]["longest_quiet_s"], 3),
          "audio_s", round(r["audio_s"], 2), "first_ms", round(r["first_ms"]),
          "ms/frame", round(r.get("span_ms", 0)/max(1, r.get("span_frames", 0)), 3), flush=True)
    return row


def absolute(row):
    return [(n, t+row["start_ms"]) for n, t in row["packets"]]


def run(args):
    from faster_drama3 import Session
    texts = [s for s in args.script.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    if not texts or (args.mode == "dual" and len(texts) % 2):
        raise ValueError("expected nonempty lines, paired in dual mode")
    args.out.mkdir(parents=True, exist_ok=False)
    meta = dict(mode=args.mode, trace=args.trace, seed=args.seed, inputs=texts,
                requested_positions=args.positions, max_frames=args.limit, budget=args.budget)
    dump(args.out/"manifest.json", meta)
    with gpu_samples(args.gpu, args.out, meta), ExitStack() as stack:
        session = stack.enter_context(Session(args.model, preload=args.preload))
        plan = session.cuda(positions=args.positions, sessions=2 if args.mode == "dual" else 1,
                            vram_mib=args.budget, compact_tower=True, feedback=args.feedback)
        meta.update(plan=asdict(plan))
        dump(args.out/"manifest.json", meta)
        print(plan, flush=True)
        warm = synth(session, args.warmup, "warmup", args)
        if warm["finish"] != "EOS" or warm["metrics"]["frames"] < 2:
            raise RuntimeError("calibration did not complete")
        if args.mode == "dual":
            other = stack.enter_context(session.fork())
            pairs = []
            signals_ok = True
            with ThreadPoolExecutor(2) as pool:
                for i in range(0, len(texts), 2):
                    bar = Barrier(2)
                    tasks = [pool.submit(synth, s, texts[i+j], f"u{i+j:03}", args, bar)
                             for j, s in enumerate((session, other))]
                    pair = [f.result() for f in tasks]
                    signals_ok &= all(r["signal"]["eligible"] for r in pair)
                    valid = all(map(playable, pair))
                    try:
                        both = overlap(*(absolute(r) for r in pair))
                        valid = valid and min(both["rates"]) >= 1
                    except ValueError:
                        both, valid = None, False
                    pairs.append(dict(overlap=both, eligible=valid,
                                      finishes=[r["finish"] for r in pair]))
            dump(args.out/"pairs.json", pairs)
        else:
            utterances = [synth(session, t, f"u{i:03}", args) for i, t in enumerate(texts)]
            if args.mode == "segmented":
                t0 = utterances[0]["start_ms"]
                events = [(n, t-t0) for row in utterances for n, t in absolute(row)]
                last = utterances[-1]
                combined = summarize(events, last["start_ms"]+last["wall_ms"]-t0)
                continuous = (all(r["signal"]["eligible"] for r in utterances)
                              and combined.get("stall_ms") == 0)
                dump(args.out/"segments.json", dict(
                    eligible=continuous,
                    finishes=[r["finish"] for r in utterances], packets=events,
                    metrics=combined))
    try:
        import resource
        scale = 1 if sys.platform == "darwin" else 1024
        meta["max_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*scale
    except ImportError:
        pass
    meta["signal_ok"] = signals_ok if args.mode == "dual" else all(
        r["signal"]["eligible"] for r in utterances)
    if args.mode == "dual":
        meta["playback_ok"] = all(pair["eligible"] for pair in pairs)
    elif args.mode == "segmented":
        meta["playback_ok"] = continuous
    else:
        meta["playback_ok"] = all(map(playable, utterances))
    meta["completed"] = True
    dump(args.out/"manifest.json", meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "script", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--positions", type=int, default=5632)
    p.add_argument("--limit", type=int, default=4096)
    p.add_argument("--budget", type=int, default=4096)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--warmup", default="那时候考试也该结束了，正好是小长假。")
    p.add_argument("--mode", choices=["single", "dual", "segmented"], default="single")
    p.add_argument("--feedback", type=int, default=0, help="experimental fd3_cuda_auto_ex mask")
    p.add_argument("--gpu", type=int, help="physical nvidia-smi index to sample at 40 ms")
    p.add_argument("--preload", action="store_true")
    p.add_argument("--trace", action="store_true")
    run(p.parse_args())

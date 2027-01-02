"""Local CUDA calibration. Only idle, exclusively borrowed sessions are modified."""
import ctypes as c
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile

from . import _native
from .session import Session

DEFAULT = (12, 18, 14000, 0, 0, 0, 0)
OVERRIDES = ("DECODE_THREADS", "PREFILL_THREADS", "SPINS", "ADAPTIVE_SPIN",
             "PHYSICAL_CORES", "FUSE_PACK", "HIGH_QOS")
SHORT = "今天天气真好，我们一起出去走走吧。"
LONG = "今天傍晚我们沿着河边走了一段路，路过那家很久没有开门的书店时，我忽然想起你上次说的那本书，就进去问了问。"


def configure(lane, config, op=0):
    fn = getattr(lane._lib, "fd3_cuda_tune", None)
    if fn is None:
        raise ValueError("Update the native CUDA library to use autotuning")
    data = (c.c_uint32 * 8)(*config, lane.placement.sessions)
    value = c.c_double()
    with lane._operation() as handle:
        if fn(c.c_void_p(handle), op, data, len(data), c.byref(value)):
            raise _native.error(lane._lib)
    return value.value


def folder():
    return Path(os.getenv("FD3_TUNE_DIR") or Path.home() / ".cache/faster-drama3/tuning")


def identity(lane):
    p = lane.placement
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,uuid,driver_version", "--format=csv,noheader"],
        timeout=4, stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).decode().strip()
    lib = Path(lane._lib._name)
    with lib.open("rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(1024*1024), b""):
            digest.update(block)
    cpu = platform.processor()
    if os.name == "nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as processor:
            cpu = winreg.QueryValueEx(processor, "ProcessorNameString")[0].strip()
    if sys.platform.startswith("linux"):
        cpu = next((s for s in Path("/proc/cpuinfo").read_text().splitlines()
                    if s.startswith("model name")), cpu)
    key = dict(version=1, cpu=cpu, threads=os.cpu_count(), gpu=gpu, visible=os.getenv("CUDA_VISIBLE_DEVICES"),
               kernel=digest.hexdigest(), sessions=p.sessions, budget=p.vram_mib, slots=p.slots,
               positions=p.positions, compact=p.compact_tower, quant=p.expert_format)
    return key, profile_path(key)


def profile_path(key):
    return folder() / (hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()+".json")


def save(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    os.replace(f.name, path)


def profile(lane, sessions=None, signature=None):
    if not folder().is_dir() or any("FD3_"+k in os.environ for k in OVERRIDES):
        return
    try:
        key, path = signature or identity(lane)
        if sessions is not None:
            key = dict(key, sessions=sessions)
            path = profile_path(key)
        report = json.loads(path.read_text(encoding="utf8"))
        cfg = report["selected"]
        if (report["hardware"] != key or not isinstance(cfg, list) or len(cfg) != 7
                or any(type(x) != int for x in cfg) or min(cfg[:2]) < 1
                or max(cfg[:2]) > max(18, os.cpu_count() or 1)
                or not 0 <= cfg[2] <= max(DEFAULT[2], 2**DEFAULT[2].bit_length())
                or any(x not in (0, 1) for x in cfg[3:])):
            return
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError):
        return
    mode = report.get("policy", 0)
    return tuple(cfg), mode if type(mode) is int and mode in (0, 1024, 32768) else 0


def startup(lane, elastic):
    if not folder().is_dir() or any("FD3_"+k in os.environ for k in OVERRIDES):
        return DEFAULT, 0
    try:
        signature = identity(lane)
    except (OSError, ValueError, subprocess.SubprocessError):
        return DEFAULT, 0
    config, mode = profile(lane, signature=signature) or (DEFAULT, 0)
    if elastic:
        dual = profile(lane, sessions=2, signature=signature)
        if config != DEFAULT or (dual and dual[0] != DEFAULT):
            lane._schedules = {1: config, 2: dual[0] if dual else DEFAULT}
    return config, mode


def restore(lanes):
    cfg, _ = profile(lanes[0]) or (DEFAULT, 0)
    for lane in lanes:
        lane._schedules = {**getattr(lane, "_schedules", {}), len(lanes): cfg}
    if cfg != DEFAULT:
        for lane in lanes:
            configure(lane, cfg)


def change(cfg, i, value):
    return cfg[:i]+(value,)+cfg[i+1:]


def grid(n):
    step = max(1, n//5)
    return sorted({*range(step, n+1, step), n, min(n, DEFAULT[0])})


def shortlist(lanes, full, rows, workers):
    n = os.cpu_count() or 1
    scores = {}

    def score(cfg):
        if cfg not in scores:
            def replay(lane):
                return configure(lane, cfg, 2)
            scores[cfg] = median(max(workers.map(replay, lanes)) for _ in range(3))
            rows.append([cfg, scores[cfg]])
        return scores[cfg]

    points = grid(n)
    coarse = sorted((change(DEFAULT, 0, t) for t in points), key=score)
    radius = max(1, n//10)
    for center in coarse[:2]:
        step = radius
        while step:
            for t in (center[0]-step, center[0]+step):
                if 1 <= t <= n:
                    score(change(center, 0, t))
            step //= 2
    best = min(scores, key=score)
    for spins in [0, 256, 1024, 4096, 16384]:
        score(change(best, 2, spins))
    for i in (3, 4, 5, 6):
        if i in (4, 6) and os.name != "nt":
            continue
        score(change(min(scores, key=score), i, 1))
    return [x for x in sorted(scores, key=score) if x != DEFAULT][:4 if full else 2]


def measure(lanes, cfg, text, frames, workers, capture=False):
    for lane in lanes:
        configure(lane, cfg)
        if capture:
            configure(lane, cfg, 1)
    start = time.perf_counter()
    cpu = time.process_time()

    def generate(lane):
        times, pcm = [], []
        def receive(data):
            times.append(time.perf_counter()-start)
            pcm.append(data)
        finish = lane.speak(text, receive, seed=17, max_frames=frames)
        if not times:
            raise ValueError("No PCM received")
        elapsed = 0
        deficit = 0
        for t, data in zip(times, pcm):
            deficit = max(deficit, t-times[0]-elapsed)
            elapsed += len(data)/88200
        steady = (elapsed-len(pcm[0])/88200)/(times[-1]-times[0]) if len(times)>1 else None
        return times, elapsed, deficit, hashlib.sha256(b"".join(pcm)).hexdigest(), finish.name, steady

    results = list(workers.map(generate, lanes))
    duration = time.perf_counter()-start
    gaps = sorted(b-a for ts,*_ in results for a,b in zip(ts, ts[1:]))
    def percentile(q):
        return round(1000*gaps[math.ceil(q*len(gaps))-1], 3) if gaps else 0
    return dict(config=cfg, steady=[r[5] for r in results], throughput=sum(r[1] for r in results)/duration,
                first_ms=max(r[0][0] for r in results)*1000,
                cpu_cores=(time.process_time()-cpu)/duration, p95_ms=percentile(.95),
                p99_ms=percentile(.99), deficit_ms=max(r[2] for r in results)*1000,
                pcm=[r[3] for r in results], finish=[r[4] for r in results])


def wins(a, b):
    return (a["pcm"] == b["pcm"] and a["finish"] == b["finish"]
            and b["throughput"] > a["throughput"] and b["first_ms"] <= a["first_ms"]
            and b["deficit_ms"] <= a["deficit_ms"] and b["p99_ms"] <= a["p99_ms"])


def calibrate(lanes, full=False, reset=False, reference=None, transcript=None):
    start = time.perf_counter()
    lane = lanes[0]
    p = lane.placement
    if not 0 < p.slots < 256 or p.sessions != len(lanes) or p.sessions not in (1, 2):
        raise ValueError("Requires a partially resident CUDA expert bank")
    try:
        key, path = identity(lane)
    except subprocess.SubprocessError as exc:
        raise ValueError("Cannot identify the CUDA device") from exc
    report = dict(hardware=key, selected=DEFAULT, replay=[], measurements=[])
    if any("FD3_"+k in os.environ for k in OVERRIDES):
        raise ValueError("Clear manual FD3 scheduling overrides before calibration")
    if reset:
        save(path, report)
        for s in lanes:
            configure(s, DEFAULT)
            s._schedules = {**getattr(s, "_schedules", {}), len(lanes): DEFAULT}
        return report
    if p.positions < 256:
        raise ValueError("Tune with at least 256 context positions")
    try:
        with ThreadPoolExecutor(len(lanes)) as workers:
            measure(lanes, DEFAULT, SHORT, 16, workers, capture=True)
            report.update(host_ms=[configure(s, DEFAULT, 4) for s in lanes],
                          join_ms=[configure(s, DEFAULT, 5) for s in lanes])
            choices = shortlist(lanes, full, report["replay"], workers)
            report["replay_elapsed"] = time.perf_counter()-start
            def run(cfg, text=SHORT, frames=32):
                row = measure(lanes, cfg, text, frames, workers)
                report["measurements"].append(row)
                if sys.stderr:
                    print("tune", cfg, round(row["throughput"], 3), round(row["first_ms"]), file=sys.stderr, flush=True)
                return row
            measure(lanes, DEFAULT, SHORT, 16, workers)
            base = run(DEFAULT)
            candidates = [run(x) for x in choices]
            if full:
                candidates.extend(run(change(DEFAULT, 0, t)) for t in grid(os.cpu_count() or 1))
            valid = [x for x in candidates if x["pcm"] == base["pcm"]]
            if not valid:
                raise ValueError("No candidate reproduced the baseline PCM")
            best = max(valid, key=lambda x: x["throughput"])["config"]
            if len(lanes) == 1:
                if reference:
                    budget = lane.cache_stats()["budget_bytes"] // (1024*1024)
                    codes = lane.encode_wav(reference)
                    lane.set_references([(transcript, codes)])
                try:
                    prefill = []
                    for t in sorted(set(grid(os.cpu_count() or 1)+[DEFAULT[1]])):
                        if reference:
                            lane.reset_cache(0)
                        prefill.append(run(change(best, 1, t), SHORT if reference else LONG, 8))
                finally:
                    if reference:
                        lane.set_references()
                        lane.reset_cache(budget)
                best = min((r for r in prefill if r["pcm"] == prefill[0]["pcm"]),
                           key=lambda r: r["first_ms"])["config"]
            report["finalist"] = best
            for text in (SHORT, LONG if full else "夜色渐渐深了，远处的灯光也慢慢亮了起来。"):
                frames = min(p.positions-lane.prompt_rows(text), 400 if full else 160)
                a,b,c,d = [run(x,text,frames) for x in (DEFAULT,best,best,DEFAULT)]
                if not (wins(a,b) and wins(d,c) and a["pcm"] == d["pcm"]
                        and all(x == "EOS" for x in a["finish"])):
                    break
            else:
                report["selected"] = best
        report["seconds"] = time.perf_counter()-start
        if not full:
            save(path, report)
        return report
    finally:
        for s in lanes:
            configure(s, DEFAULT, 3)
            configure(s, DEFAULT)
        restore(lanes)


def compare_policies(args, report):
    # Placement is frozen before graph capture. Reuse a single mapped model,
    # but create clean CUDA lanes for each policy, including the controls.
    from .pool import _cuda_lanes
    start = time.perf_counter()
    trials = report["policies"] = []
    cfg = report["selected"]
    with Session(args.model, library=args.library) as host, ThreadPoolExecutor(args.sessions) as workers:
        for mode in (0, 1024, 32768, 32768, 1024, 0):
            with ExitStack() as stack:
                lanes = _cuda_lanes(host, args.positions, args.sessions, args.vram_mib,
                                    args.compact_tower, "Can we take a short break?", None, policy=mode)
                for lane in lanes:
                    stack.enter_context(lane)
                if identity(lanes[0])[0] != report["hardware"]:
                    raise ValueError("Placement changed during policy comparison")
                measure(lanes, cfg, SHORT, 16, workers)
                pair = [measure(lanes, cfg, text, min(400, args.positions-lanes[0].prompt_rows(text)), workers)
                        for text in (SHORT, LONG)]
                trials.append(pair)
                print("policy", mode, [round(x["throughput"],3) for x in pair], file=sys.stderr, flush=True)
    def better(i):
        return all(wins(a,b) and all(f=="EOS" for f in a["finish"])
                   for j in (0,-1) for a,b in zip(trials[j],trials[i if j==0 else -i-1]))
    eligible = [i for i in (1,2) if better(i)]
    if eligible:
        best = max(eligible, key=lambda i:min(x["throughput"] for x in trials[i]+trials[-i-1]))
        report["policy"] = (0,1024,32768)[best]
    report["seconds"] += time.perf_counter()-start


def command(args):
    if (args.port is not None or args.device != "cuda" or args.sessions not in (1, 2)
            or args.community or args.phases or (args.full and args.reset)):
        raise ValueError("Use --autotune with a local CUDA model and one or two sessions")
    from .pool import cuda_pool
    if (bool(args.tune_reference) != bool(args.tune_transcript)
            or args.tune_reference and args.sessions != 1):
        raise ValueError("Provide both --tune-reference and --tune-transcript in single-session mode")
    if args.report and args.report.exists():
        raise ValueError("Choose a new report filename")
    started = time.perf_counter()
    with cuda_pool(args.model, positions=args.positions, sessions=args.sessions,
                   vram_mib=args.vram_mib, compact_tower=args.compact_tower,
                   library=args.library, _policy=0) as pool, ExitStack() as stack:
        lanes = [stack.enter_context(pool.reserve()) for _ in range(args.sessions)]
        report = calibrate(lanes, args.full, args.reset, args.tune_reference, args.tune_transcript)
        _, path = identity(lanes[0])
    if args.full and not args.reset:
        compare_policies(args, report)
        save(path, report)
    report["wall_seconds"] = time.perf_counter()-started
    if args.report:
        with args.report.open("x", encoding="utf8") as stream:
            json.dump(report, stream, indent=2)
    print(json.dumps(dict(selected=report["selected"], policy=report.get("policy", 0),
                          seconds=report.get("seconds"), wall_seconds=report["wall_seconds"])))
    return 0

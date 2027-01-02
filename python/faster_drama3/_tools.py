"""Run the same local API against an existing server or a private session pool."""

import argparse
from contextlib import contextmanager
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import platform
import sys
from threading import Thread
from time import perf_counter

from . import _benchmark
from .models import resolve_model
from ._resources import Timeline, measure
from .server import Server, _vram, _open_pool, _validate_runtime, runtime_options


def _defaults():
    parser = argparse.ArgumentParser(add_help=False)
    runtime_options(parser)
    return vars(parser.parse_args([]))


def _capacity(state):
    placement = state.get("placement")
    sessions = placement.get("sessions") if isinstance(placement, dict) else None
    queue = state.get("max_queue")
    retired = state.get("retired", 0)
    burst = state.get("burst_after_ms", 0)
    if (type(sessions) is not int or sessions < 1 or type(queue) is not int or queue < 0
            or type(retired) is not int or not 0 <= retired < sessions):
        raise ValueError("Expected a ready fd3-server with valid queue and session counts")
    if type(burst) is not int or not 0 <= burst <= 60000 or (burst and sessions < 2):
        raise ValueError("Invalid server burst threshold")
    # Bound simultaneous arrivals before any lane has delivered PCM.
    return min(sessions - retired, sessions - int(burst > 0)) + queue


def _health(port):
    client = HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        client.request("GET", "/health")
        with client.getresponse() as response:
            state = json.loads(response.read(65536))
            if (response.status != 200 or not isinstance(state, dict) or state.get("ready") is not True
                    or state.get("service") != "faster-drama3" or state.get("api_version") != 1
                    or not isinstance(state.get("instance_id"), str) or not state["instance_id"]):
                raise ValueError("Expected a ready local fd3-server")
            _capacity(state)
            voices = state.get("voices", {})
            if (not isinstance(voices, dict) or ("voices" in state and
                    (type(voices.get("revision")) is not int or voices["revision"] < 0))):
                raise ValueError("Invalid voice registry revision")
            return state
    finally:
        client.close()


@contextmanager
def endpoint(args):
    defaults = _defaults()
    runtime = {key: getattr(args, key) for key in defaults}
    if args.port is not None:
        if runtime != defaults:
            raise ValueError("Configure the existing server directly or start a new one with -m")
        if not 1 <= args.port <= 65535:
            raise ValueError("Expected a local port between 1 and 65535")
        yield args.port, _health(args.port), None
        return

    if not Path(args.model).is_file():
        raise ValueError("Model file not found. Run 'fd3 model info' to locate compatible weights")
    runtime["model"] = args.model
    voices = runtime.pop("voices_dir")
    print("Preparing model and sessions...", file=sys.stderr, flush=True)
    start = perf_counter()
    with _open_pool(runtime) as pool:
        if args.idle_s == 0:
            pool.suspend()
        if voices:
            pool.load_voices(voices)
        with Server(pool) as server:
            thread = Thread(target=server.serve_forever, args=(0.05,))
            thread.start()
            try:
                port = server.server_port
                yield port, _health(port), perf_counter()-start
            finally:
                server.shutdown()
                thread.join()


def generation_id(state):
    return state["instance_id"], state.get("voices", {}).get("revision")


def options(parser):
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("-m", "--model", help="Start a private runtime for this command")
    target.add_argument("--port", type=int, help="Use an existing local fd3-server")
    runtime_options(parser)
    parser.add_argument("--clients", type=int, default=1, help="Concurrent requests (1 to 64)")
    parser.add_argument("--timeout", type=int, default=180, help="Per-request timeout in seconds")
    parser.add_argument("--voice", default="default")
    parser.add_argument("--seed", type=int, default=17)


def plan(args):
    """Exercise exactly the SDK allocation path, without generating audio."""
    from dataclasses import asdict
    from .session import Session

    try:
        with Session(args.model) as session:
            placement = session.cuda(positions=args.positions, sessions=args.sessions,
                                     compact_tower=args.compact_tower, vram_mib=args.vram)
            print(json.dumps(dict(ok=True, **asdict(placement))))
    except (OSError, ValueError, RuntimeError) as exc:
        print(json.dumps(dict(ok=False, error=str(exc))))
        return 1
    return 0


def configure(commands):
    probe = commands.add_parser("plan", help="Allocate a CUDA session, print its JSON plan and release it")
    probe.add_argument("-m", "--model", required=True)
    probe.add_argument("--vram", "--vram-mib", type=_vram, default=0)
    probe.add_argument("--positions", type=int, default=384)
    probe.add_argument("--sessions", type=int, default=1)
    probe.add_argument("--compact-tower", action="store_true")
    probe.set_defaults(handler=plan)

    parser = commands.add_parser("bench", help="Measure actual PCM delivery and check repeated output")
    options(parser)
    parser.add_argument("-t", "--text", dest="texts", action="append", help="Repeat to replace the test set")
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--phases", action="store_true",
                        help="With -m, time startup plus line 1 (Cold), then two identical batches "
                             "(Warm and Hot, each using --repeat). OS file cache is unchanged.")
    parser.add_argument("--community", type=Path, metavar="FILE.md",
                        help="Run --phases and write a local Markdown table for sharing. "
                             "No upload, paths, prompts, voice names or PCM hashes.")
    parser.add_argument("--observe-gpu", type=int, metavar="INDEX",
                        help="Sample the physical board with nvidia-smi every 200 ms (does not select a device)")
    parser.add_argument("--report", type=Path, help="New JSON file with per-packet timings and PCM hashes")
    parser.add_argument("--brief", action="store_true", help="Show a short reading instead of JSON on stdout")
    parser.add_argument("--tune-reference", help="Local reference WAV for uncached prefill trials")
    parser.add_argument("--tune-transcript", help="Transcript of the calibration WAV")
    parser.add_argument("--autotune", action="store_true", help="Calibrate local CUDA CPU expert workers")
    parser.add_argument("--full", action="store_true", help="Include longer calibration trials")
    parser.add_argument("--reset", action="store_true", help="Reset the matching tuning profile")
    parser.set_defaults(handler=benchmark)


def check(args):
    # A verified local batch may return before opening a pool.
    if args.port is None:
        _validate_runtime(vars(args))
        args.model = resolve_model(args.model)
    if not 1 <= args.clients <= 64 or not 1 <= args.timeout <= 3600:
        raise ValueError("Expected 1 to 64 clients and a timeout between 1 and 3600 seconds")
    if not 0 <= args.seed < 2**32:
        raise ValueError("Expected an unsigned 32-bit seed")


def benchmark(args):
    if getattr(args, "autotune", False):
        check(args)
        from ._autotune import command
        return command(args)
    if any(getattr(args, k, None) for k in ("full", "reset", "tune_reference", "tune_transcript")):
        raise ValueError("--full and --reset require --autotune")
    args.phases = args.phases or args.community is not None
    check(args)
    if not 1 <= args.repeat <= 100:
        raise ValueError("Expected between 1 and 100 repetitions")
    if args.phases and (args.port is not None or args.idle_s is not None):
        raise ValueError("Phase benchmarks require a private -m runtime without --idle-seconds")
    for label, path in (("--report", args.report), ("--community", args.community)):
        if path and os.name == "nt":
            reserved = os.path.isreserved(path.name) if hasattr(os.path, "isreserved") else path.is_reserved()
            if reserved or ":" in path.name or path.name.endswith((".", " ")):
                raise ValueError(f"Choose an unambiguous Windows filename for {label}")
        if path and not path.parent.is_dir():
            raise ValueError(f"Create the parent directory for {label} first")
        if path and (path.exists() or path.is_symlink()):
            raise FileExistsError(f"Report already exists at {path}")
    if (args.report and args.community and args.report.name.casefold() == args.community.name.casefold()
            and args.report.parent.samefile(args.community.parent)):
        raise ValueError("Choose separate files for --report and --community")
    if args.port is None and args.clients > args.sessions + args.max_queue:
        raise ValueError("Reduce --clients or increase --sessions or --max-queue")
    timeline = Timeline() if args.phases else None
    with measure(args.port is None, args.observe_gpu, timeline, cuda=args.device == "cuda") as metrics:
        start = timeline.mark("cold") if timeline else perf_counter()
        with endpoint(args) as (port, state, setup):
            if args.clients > _capacity(state):
                raise ValueError("Too many clients for this server's session and queue capacity")
            if args.phases:
                result = _benchmark.phases(port, args, start, setup, timeline)
            else:
                result = _benchmark.run(port, args.texts or _benchmark.TEXTS, clients=args.clients,
                                        repeat=args.repeat, seed=args.seed, voice=args.voice, timeout=args.timeout)
                result["summary"]["warmup_ms"] = result["warmup"]["wall_ms"]
            final = _health(port)
            result["summary"].update(platform=platform.system(), machine=platform.machine(),
                                     placement=final["placement"], startup_s=setup)
            if final["placement"] != state["placement"]:
                if args.phases:
                    raise ValueError("CUDA placement changed during measurement")
                result["summary"]["initial_placement"] = state["placement"]
            if generation_id(final) != generation_id(state):
                raise ValueError("Server or voice registry changed during measurement")
            if args.phases and (final.get("retired") or final.get("residency") != state.get("residency")):
                raise ValueError("Session residency changed during measurement")
            for key in ("prefix_cache", "residency"):
                result["summary"][key] = final.get(key)
    result["summary"]["resources"] = metrics
    if timeline or args.brief:
        from . import _community
    if timeline:
        result["summary"]["configuration"] = _community.describe(args)
    # Claim the public name before opening any private output, even on filesystems
    # where distinct path spellings can alias the same file.
    if args.community:
        table = _community.markdown(result["summary"])
        with args.community.open("x", encoding="utf-8") as file:
            file.write(table)
        print(f"Community report saved to {args.community}", file=sys.stderr)
    if args.report:
        if timeline:
            result["telemetry"] = timeline.trace()
        with args.report.open("x", encoding="utf-8") as file:
            json.dump(result, file, allow_nan=False)
    if args.brief:
        if "initial_placement" in result["summary"]:
            print("Placement changed during measurement. Showing the final plan.")
        requested = args.vram_mib if args.port is None and args.device == "cuda" else None
        for line in _community.placement_lines(result["summary"]["placement"], requested):
            print(line)
        if args.phases:
            for line in _community.hardware_lines(metrics):
                print(line)
            _print_phases(result["summary"])
        else:
            _print_summary(result["summary"])
    else:
        print(json.dumps(result["summary"], indent=2, allow_nan=False))


def _print_summary(s):
    print(f"{s['requests']} warm requests, {s['clients']} client(s), {s['placement']['sessions']} session(s), "
          f"peak {s['peak_outstanding']} outstanding. PCM matches on {s['repeated_inputs']} repeated input(s).")
    if s["startup_s"] is not None:
        print(f"Startup {s['startup_s']:.2f} s, warmup request {s['warmup_ms']:.0f} ms")
    first = s["first_ms"]
    print(f"First PCM median {first['median']:.0f} ms, p95 {first['p95']:.0f} ms. "
          f"Playback stalls with 200 ms buffer on {s['stalled_requests']} request(s).")
    steady = "unavailable" if s["steady_x"] is None else f"{s['steady_x']:.2f}x"
    print(f"Realtime per request {s['whole_x']:.2f}x, streaming after first packet {steady}, "
          f"aggregate {s['throughput_x']:.2f}x")
    resources = s["resources"]
    if resources.get("process_peak_mib") is not None:
        print(f"Process peak RSS {resources['process_peak_mib']:.0f} MiB, "
              f"average CPU {resources['average_cpu_cores']:.1f} cores")
    if board := resources.get("board"):
        print(f"Board {board['index']} ({board['device']}) sampled peak {board['peak_mib']} MiB, "
              f"change from baseline {board['increase_mib']:+d} MiB")


def _print_phases(s):
    cold = s["phases"]["cold"]
    print(f"Cold (runtime start, OS cache unchanged)  first PCM {cold['to_first_ms']:.0f} ms, "
          f"ready {cold['to_ready_ms']:.0f} ms, complete {cold['elapsed_s']:.2f} s")
    for name in ("warm", "hot"):
        row = s["phases"][name]
        steady = "n/a" if row["steady_x"] is None else f"{row['steady_x']:.2f}x"
        print(f"{name.title()}  {row['requests']} requests, peak {row['peak_outstanding']} outstanding, "
              f"first PCM {row['first_ms']['median']:.0f} ms, whole {row['whole_x']:.2f}x, "
              f"steady {steady}, aggregate {row['throughput_x']:.2f}x, stalls {row['stalled_requests']}")
    print(f"All phases {s['total_audio_s']:.2f} s audio in {s['total_elapsed_s']:.2f} s "
          f"({s['total_throughput_x']:.2f}x), PCM verified for {s['pcm_verified_inputs']} inputs")
    for name, resource in s["resources"]["phases"].items():
        details = []
        for label, key, unit in (("CPU", "average_cpu_cores", "cores"), ("peak RSS", "sampled_peak_rss_mib", "MiB"),
                                 ("system reads", "system_read_mib_s", "MiB/s"),
                                 ("board peak", "board_peak_mib", "MiB"), ("delta", "board_increase_mib", "MiB")):
            if resource[key] is not None:
                details.append(f"{label} {resource[key]:.2f} {unit}")
        print(name.title(), ", ".join(details))

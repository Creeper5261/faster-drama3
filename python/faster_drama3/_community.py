"""A small shareable projection of the local phased benchmark."""
from hashlib import sha256
from importlib import metadata
import os
from pathlib import Path
import re

from . import _bundle


def _signature(file):
    # Sample after all measurements, without walking the whole model or exposing its path.
    if file:
        try:
            with Path(file).open("rb") as stream:
                size = stream.seek(0, 2)
                digest = sha256(size.to_bytes(8, "little"))
                last = max(0, size - 65536)
                for offset in sorted({0, last // 2, last}):
                    stream.seek(offset)
                    digest.update(stream.read(65536))
                return digest.hexdigest()[:16]
        except OSError:
            pass
    return None


def describe(args):
    try:
        version = metadata.version("faster-drama3")
    except metadata.PackageNotFoundError:
        version = None
    lib = args.library or os.environ.get("FD3_LIBRARY") or _bundle.library()
    batch = os.environ.get("FD3_DECODE_BATCH", "")
    return dict(package_version=version, model_sample=_signature(args.model), library_sample=_signature(lib),
                voice="default" if args.voice == "default" else "custom",
                calibration="custom" if args.warmup else "default", device=args.device,
                preload=args.preload, compact_tower=args.compact_tower, vram_mib=args.vram_mib,
                decode_limit=int(batch) if re.fullmatch("[2-8]", batch) else 1,
                positions=args.positions, sessions=args.sessions, max_queue=args.max_queue,
                cache_mib=args.cache_mib, timeout_s=args.timeout)


def _label(value):
    if isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9_(). +@-]{1,120}", value):
        return value.replace("@", " at ")
    return "n/a"


def _num(value, places=0):
    # A remote /health response can contain integers too large for float().
    if type(value) in (int, float) and abs(value) < 2**64:
        return f"{value:.{places}f}"
    return "n/a"


def _budget(mib):
    if type(mib) is not int or not 0 <= mib < 2**32:
        return "n/a"
    return f"{mib} MiB" if mib else "auto"


def placement_lines(plan, requested=None):
    """Use only fixed reasons and numeric plan fields, including on legacy servers."""
    experts = plan.get("expert_format")
    lines = [f"Routed expert weights {experts}"] if experts in ("Q4_K", "Q8_0", "other") else []
    if plan.get("device") == "cpu" or ("vram_mib" not in plan and requested is None):
        return lines
    requested = plan.get("requested_vram_mib", requested)
    lines.append(f"VRAM requested {_budget(requested)}, effective cap {_budget(plan.get('vram_mib'))}, "
                 f"plan estimate {_num(plan.get('estimated_mib'))} MiB, {_num(plan.get('slots'))} slots, "
                 f"{_num(plan.get('positions'))} positions")
    retries = plan.get("fallbacks")
    if isinstance(retries, (list, tuple)):
        for step, event in enumerate(retries, 1):
            if not isinstance(event, dict) or event.get("reason") != "post_calibration_headroom":
                continue
            detail = "live headroom unavailable"
            if type(event.get("required_mib")) is int and type(event.get("free_mib")) is int:
                detail = (f"{_num(event['free_mib'])} MiB free, "
                          f"{_num(event['required_mib'])} MiB needed including reserve")
            lines.append(f"Fallback {step} on lane {_num(event.get('lane'))}, insufficient VRAM "
                         f"after calibration ({detail}). Previous slots {_num(event.get('slots'))}, "
                         f"retry cap {_budget(event.get('retry_mib'))}")
    return lines


def hardware_lines(resources):
    h = resources["hardware"]
    b = resources.get("board", {})
    os_name = "WSL" if h.get("wsl") else _label(h.get("os"))
    modules = ", ".join(f"{_num(d.get('capacity_mib'))} MiB {_label(d.get('type'))} "
                        f"{_num(d.get('configured_mt_s'))} MT/s" for d in h.get("modules", []))
    probe = _label(resources.get("gpu_probe"))
    if resources.get("gpu_probe") == "multiple GPUs, specify --observe-gpu INDEX":
        probe = "multiple GPUs, specify --observe-gpu INDEX"
    return [
        f"{os_name} {_label(h.get('release'))} {_label(h.get('arch'))}, Python {_label(h.get('python'))}",
        f"{_label(h.get('cpu'))}, {_num(h.get('logical_cpus'))} logical CPUs",
        f"System RAM {_num(h.get('total_mib'))} MiB, {_num(h.get('available_mib'))} MiB available before start. "
        f"Configured modules {modules or 'n/a'}",
        f"{_label(b.get('device'))}, driver {_label(b.get('driver'))}, {_num(b.get('total_mib'))} MiB, "
        f"{_num(b.get('baseline_mib'))} MiB used before loading (probe {probe})",
    ]


def markdown(summary):
    """Only emit fixed labels, numbers and validated device information."""
    cfg = summary["configuration"]
    phases = summary["phases"]
    cold = phases["cold"]
    r = summary["resources"]
    workload = "bilingual-v1" if summary["workload"] == "bilingual-v1" else "custom"
    gpu = cfg["device"] == "cuda"
    lines = [
        "### faster-drama3 bench · phases v1", "",
        *(f"- {line}" for line in hardware_lines(r)),
        f"- Installed distribution {_label(cfg['package_version'])}, GGUF {_label(cfg['model_sample'])}, "
        f"native library {_label(cfg['library_sample'])} (sample fingerprints)",
        f"- {'CUDA' if gpu else 'CPU'}, sessions {_num(cfg['sessions'])}, clients {_num(phases['hot']['clients'])}, "
        f"queue {_num(cfg['max_queue'])}, preload {'on' if cfg['preload'] else 'off'}",
    ]
    if gpu:
        lines.extend(f"- {line}" for line in placement_lines(summary["placement"], cfg["vram_mib"]))
        cache = _num(cfg['cache_mib']) + " MiB" if cfg['cache_mib'] is not None else "default"
        lines.append(f"- {'Compact' if cfg['compact_tower'] else 'Standard'} Tower, "
                     f"decode limit {_num(cfg['decode_limit'])}, reference cache {cache}, "
                     f"{_label(cfg['calibration'])} calibration")
    lines.extend([
        f"- {workload}, inputs {_num(summary['input_count'])}, "
        f"passes per Warm and Hot phase {_num(summary['repeat_per_phase'])}, "
        f"seed {_num(summary['seed'])}, {_label(cfg['voice'])} voice",
        "", f"Runtime startup took {_num(cold['startup_s'], 2)} s. From start, first PCM arrived at "
        f"{_num(cold['to_first_ms'])} ms and playback was ready at {_num(cold['to_ready_ms'])} ms.",
        "", "| Phase | Requests | Peak in flight | Wall s | First PCM p50/p95 ms | Ready p50 ms | "
        "Whole x | Steady x | Aggregate x | Stalled |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for key in ("cold", "warm", "hot"):
        s = phases[key]
        lines.append(f"| {key.title()} | {_num(s['requests'])} | {_num(s['peak_outstanding'])} | "
                     f"{_num(s['elapsed_s'], 2)} | {_num(s['first_ms']['median'])}/{_num(s['first_ms']['p95'])} | "
                     f"{_num(s['ready_ms']['median'])} | {_num(s['whole_x'], 2)} | {_num(s['steady_x'], 2)} | "
                     f"{_num(s['throughput_x'], 2)} | {_num(s['stalled_requests'])} |")
    lines.extend([
        "", f"Total {_num(summary['total_audio_s'], 2)} s of audio in {_num(summary['total_elapsed_s'], 2)} s "
        f"({_num(summary['total_throughput_x'], 2)}x). EOS verified and repeat PCM matched for "
        f"{_num(summary['pcm_verified_inputs'])} inputs.",
        "", "| Phase | CPU cores avg | Peak RSS MiB | Min available MiB | Disk read MiB/s | "
        "GPU p50 % | Board peak MiB | Board delta MiB | Host/GPU samples |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for key in ("cold", "warm", "hot"):
        s = r["phases"][key]
        lines.append(f"| {key.title()} | {_num(s['average_cpu_cores'], 2)} | {_num(s['sampled_peak_rss_mib'])} | "
                     f"{_num(s['min_available_mib'])} | {_num(s['system_read_mib_s'], 2)} | "
                     f"{_num(s['gpu_util_median_pct'], 1)} | {_num(s['board_peak_mib'])} | "
                     f"{_num(s['board_increase_mib'])} | {_num(s['host_samples'])}/{_num(s['board_samples'])} |")
    lines.extend([
        "", "Cold wall time and aggregate include startup and any CUDA calibration. OS file cache is unchanged. "
        "Warm and Hot repeat the same workload on one resident pool.",
        "", "First PCM, playback readiness (200 ms buffer) and whole speed use request clocks. "
        "Steady excludes the first packet. Aggregate uses elapsed wall time including overlapping requests.",
        "", "Counters sampled about every 200 ms. CPU and RSS cover this process. RAM and reads are system-wide. "
        "GPU readings cover the observed board. Delta uses the pre-load baseline. Missing data is n/a.",
    ])
    if r["hardware"].get("wsl"):
        lines.extend(["", "WSL reports guest RAM and guest disk counters. Reads on Windows mounts may be invisible."])
    return "\n".join(lines) + "\n"

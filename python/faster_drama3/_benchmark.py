"""Time actual PCM delivery from a running local fd3-server using the standard library."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from ._client import speak
from ._playback import playback_summary


TEXTS = ("明天早上八点十七分，我在车站等你。", "你听，外面下雨了。",
         "The last train leaves at seven. We have five minutes.")
PHASE_TEXTS = (TEXTS[0], "雨停了，我们走吧。", "I saved you a seat.")


def run(port, texts, *, repeat=2, clients=1, seed=17, voice="default", timeout=180):
    if not texts or not 1 <= port <= 65535 or not 1 <= timeout <= 3600:
        raise ValueError("expected text, a valid local port and timeout between 1 and 3600 seconds")
    if not 1 <= clients <= 64 or not 1 <= repeat <= 100:
        raise ValueError("expected 1 to 64 clients and 1 to 100 repetitions")
    cold = speak(port, texts[0], seed, voice, timeout)
    data = _batch(port, texts, repeat, clients, seed, voice, timeout, {0: cold["pcm_sha256"]})
    return dict(warmup=cold, **data)


def _batch(port, texts, repeat, clients, seed, voice, timeout, checks):
    """Drain all workers before another measurement window can start."""

    def trial(i):
        begin = perf_counter()
        row = speak(port, texts[i], seed, voice, timeout)
        return dict(row, index=i, begin_ms=(begin - start) * 1000, end_ms=(perf_counter() - start) * 1000)

    known = len(checks)
    with ThreadPoolExecutor(max_workers=clients) as executor:
        start = perf_counter()
        rows = list(executor.map(trial, list(range(len(texts))) * repeat))
        span = perf_counter() - start
    for row in rows:
        current = row["pcm_sha256"]
        if checks.setdefault(row["index"], current) != current:
            raise ValueError(f"PCM changed on repeat for input {row['index']}")
    # Time inside a client call includes queueing. This measures overlap at the
    # caller, independent of the number of active model sessions.
    events = [(r["begin_ms"], 1) for r in rows] + [(r["end_ms"], -1) for r in rows]
    outstanding = peak = 0
    for _, change in sorted(events):
        outstanding += change
        peak = max(peak, outstanding)
    metrics = playback_summary(rows)
    return dict(trials=rows, summary=dict(
        **metrics, clients=clients, peak_outstanding=peak, seed=seed, elapsed_s=span,
        throughput_x=metrics["audio_s"]/span,
        repeated_inputs=len(texts) if repeat > 1 else known))


def phases(port, args, start, setup, timeline):
    """One cold request, then two equal workloads on the same runtime."""
    texts = args.texts or PHASE_TEXTS
    begin = perf_counter()
    row = speak(port, texts[0], args.seed, args.voice, args.timeout)
    end = perf_counter()
    offset = (begin - start) * 1000
    row.update(index=0, begin_ms=offset, end_ms=(end - start) * 1000)
    cold = playback_summary([row])
    # Packet clocks remain relative to the HTTP request, as in the classic report.
    cold.update(startup_s=setup, to_first_ms=offset + row["first_ms"],
                to_ready_ms=offset + row["ready_ms"], elapsed_s=end - start,
                throughput_x=row["audio_s"] / (end - start), clients=1, peak_outstanding=1)
    data = {"cold": dict(summary=cold, trials=[row])}
    checks = {0: row["pcm_sha256"]}
    for name in ("warm", "hot"):
        timeline.mark(name)
        data[name] = _batch(port, texts, args.repeat, args.clients, args.seed,
                            args.voice, args.timeout, checks)
    elapsed = timeline.mark("end") - start
    audio = sum(item["summary"]["audio_s"] for item in data.values())
    summary = dict(schema="fd3.phases.v1", input_count=len(texts), seed=args.seed,
                   workload="custom" if args.texts else "bilingual-v1",
                   repeat_per_phase=args.repeat, total_elapsed_s=elapsed, total_audio_s=audio,
                   total_throughput_x=audio / elapsed, pcm_verified_inputs=len(checks),
                   phases={key: value["summary"] for key, value in data.items()})
    return dict(summary=summary, trials={key: value["trials"] for key, value in data.items()})

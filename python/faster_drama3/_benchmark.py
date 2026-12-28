"""Time actual PCM delivery from a running local fd3-server using the standard library."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from ._client import speak
from ._playback import playback_summary


TEXTS = ("明天早上八点十七分，我在车站等你。", "你听，外面下雨了。",
         "The last train leaves at seven. We have five minutes.")


def run(port, texts, *, repeat=2, clients=1, seed=17, voice="default", timeout=180):
    if not texts or not 1 <= port <= 65535 or not 1 <= timeout <= 3600:
        raise ValueError("expected text, a valid local port and timeout between 1 and 3600 seconds")
    if not 1 <= clients <= 64 or not 1 <= repeat <= 100:
        raise ValueError("expected 1 to 64 clients and 1 to 100 repetitions")
    cold = speak(port, texts[0], seed, voice, timeout)
    checks = {0: cold["pcm_sha256"]}

    def trial(i):
        begin = perf_counter()
        row = speak(port, texts[i], seed, voice, timeout)
        return dict(row, index=i, begin_ms=(begin - start) * 1000, end_ms=(perf_counter() - start) * 1000)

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
    return dict(warmup=cold, trials=rows, summary=dict(
        **metrics, clients=clients, peak_outstanding=peak, seed=seed, elapsed_s=span,
        throughput_x=metrics["audio_s"]/span,
        repeated_inputs=len(texts) if repeat > 1 else 1))

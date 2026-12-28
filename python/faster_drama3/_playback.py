"""Playback metrics for native-rate mono PCM streams."""
from math import ceil, isfinite
from statistics import median


def playback(packets, wall_ms, buffer_ms=200, sample_rate=44100):
    """Start when enough actual PCM is available. Count all subsequent stalls.

    Callbacks can contain arbitrary numbers of mono samples. For short clips
    that never reach the threshold, start when completion is known. A single
    packet has no observable streaming rate.
    """
    if (not packets or not isfinite(buffer_ms) or buffer_ms < 0
            or type(sample_rate) is not int or sample_rate <= 0
            or not isfinite(wall_ms) or wall_ms <= 0):
        raise ValueError("invalid playback parameters")
    threshold = ceil(sample_rate * buffer_ms / 1000)
    delivered = 0
    previous = 0
    ready = None
    stall = 0
    for count, arrival in packets:
        if (type(count) is not int or count <= 0 or not isfinite(arrival)
                or not previous <= arrival <= wall_ms):
            raise ValueError("invalid PCM or clock")
        if ready is not None:
            # Playback pauses during a stall, so only accumulate new deficits.
            stall = max(stall, arrival - ready - delivered * 1000 / sample_rate)
        delivered += count
        if ready is None and delivered >= threshold:
            ready = arrival
        previous = arrival
    initial, first = packets[0]
    span = previous - first
    return dict(samples=delivered, first_ms=first, wall_ms=wall_ms,
                span_ms=span, post_first_audio_s=(delivered-initial)/sample_rate,
                ready_ms=wall_ms if ready is None else ready, stall_ms=stall,
                reached_buffer=ready is not None, audio_s=delivered/sample_rate,
                steady_x=(delivered-initial)*1000/sample_rate/span if span else None,
                whole_x=delivered*1000/sample_rate/wall_ms)


def playback_summary(rows):
    """Pool per-request audio and time. A single callback hides steady speed."""
    if not rows:
        raise ValueError("no warm requests")
    duration = sum(r["audio_s"] for r in rows)
    steady = None
    if all(r["span_ms"] > 0 for r in rows):
        steady = 1000*sum(r["post_first_audio_s"] for r in rows) / sum(r["span_ms"] for r in rows)
    times = {}
    for k in ("first_ms", "ready_ms", "wall_ms"):
        values = [r[k] for r in rows]
        times[k] = dict(median=median(values), p95=percentile(values, 95))
    return dict(requests=len(rows), audio_s=duration, steady_x=steady, **times,
                whole_x=1000*duration/sum(r["wall_ms"] for r in rows),
                short_clips=sum(not r["reached_buffer"] for r in rows),
                stalled_requests=sum(r["stall_ms"] > 0 for r in rows),
                worst_stall_ms=max(r["stall_ms"] for r in rows))


def percentile(values, p):
    """Nearest rank, including the observed worst case for small sets."""
    samples = sorted(values)
    if not samples or not 0 < p <= 100:
        raise ValueError("Invalid quantile or empty sample")
    return samples[ceil(len(samples) * p / 100)-1]

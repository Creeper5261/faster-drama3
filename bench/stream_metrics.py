"""Score a calibration request followed by two rounds of three utterances."""

import argparse
import csv
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import median

FRAME = 2048
MS = 1000 * FRAME / 44100


def read_events(path):
    """Read PCM callbacks from JSON (frame counts) or text (sample counts)."""
    if path.suffix == ".json":
        for row in json.loads(path.read_text(encoding="utf-8")):
            yield row["n"] * FRAME, row["wall"], [(n * FRAME, t) for n, t in row["marks"]]
        return
    packets = []
    index = 1
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("PACKET "):
            _, count, time = line.split()
            packets.append((int(count), float(time)))
        elif line.startswith("RESULT "):
            _, number, samples, wall, *pairs = line.split()
            if int(number) != index or len(pairs) % 2 or (pairs and packets):
                raise ValueError("invalid request or packet sequence")
            packets.extend((int(n), float(t)) for n, t in zip(pairs[::2], pairs[1::2]))
            yield int(samples), float(wall), packets
            packets = []
            index += 1
    if packets:
        raise ValueError("incomplete request")


def measure(samples, wall, packets):
    if len(packets) < 2 or sum(n for n, _ in packets) != samples:
        raise ValueError("missing PCM")
    previous = 0
    delivered = 0
    delay = 0
    first = packets[0][1]
    for n, t in packets:
        if n <= 0 or n % FRAME or not isfinite(t) or t < previous:
            raise ValueError("invalid PCM or clock")
        delay = max(delay, t - first - delivered * MS)
        previous = t
        delivered += n // FRAME
    if not isfinite(wall) or wall < previous or previous <= first:
        raise ValueError("invalid wall time")
    return dict(frames=delivered, first_ms=first, wall_ms=wall,
                extra_buffer_ms=delay, span_ms=previous - first,
                span_frames=delivered - packets[0][0] // FRAME)


def overlap(left, right):
    """Compare only between the later first and earlier last callback.

    Each list contains (PCM samples, absolute ms) on a common clock.
    Delivery is discrete, so report the span along with both rates.
    """
    begin = max(left[0][1], right[0][1])
    end = min(left[-1][1], right[-1][1])
    if end <= begin:
        raise ValueError("No overlap between audio deliveries")
    rates = [sum(n for n, t in lane if begin < t <= end) * MS / FRAME / (end-begin)
             for lane in (left, right)]
    return dict(begin_ms=begin, end_ms=end, overlap_ms=end-begin, rates=rates)


def percentile(values, p):
    """Nearest rank, including the observed worst case for small sets."""
    samples = sorted(values)
    if not samples or not 0 < p <= 100:
        raise ValueError("Invalid quantile or empty sample")
    return samples[ceil(len(samples) * p / 100)-1]


def rollup(rows):
    """Pool the time and audio delivered during non-calibration requests."""
    if not rows:
        raise ValueError("No warm requests")
    ms = sum(r["span_ms"] for r in rows) / sum(r["span_frames"] for r in rows)
    return dict(first_ms=median(r["first_ms"] for r in rows),
                worst_first_ms=max(r["first_ms"] for r in rows),
                ms_per_frame=ms, steady_x=MS / ms,
                whole_x=MS * sum(r["frames"] for r in rows) / sum(r["wall_ms"] for r in rows),
                buffer_ms=max(r["extra_buffer_ms"] for r in rows))


def summarize(rows):
    if len(rows) != 7:
        raise ValueError("expected calibration and six warm requests")
    return rollup(rows[1:])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path)
    parser.add_argument("gpu_csv", type=Path, help="timestamp,memory.used [MiB],...")
    args = parser.parse_args()
    requests = [measure(*item) for item in read_events(args.events)]
    result = summarize(requests)
    with args.gpu_csv.open() as stream:
        reader = csv.reader(stream)
        next(reader)
        memory = [int(row[1].split()[0]) for row in reader]
    result.update(peak_mib=max(memory), delta_mib=max(memory) - memory[0])
    print(json.dumps(dict(summary=result, requests=requests), indent=2))

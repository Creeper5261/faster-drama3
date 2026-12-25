"""Score a calibration request followed by two rounds of three utterances."""

import argparse
import csv
import json
from math import isfinite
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


def summarize(rows):
    if len(rows) != 7:
        raise ValueError("expected calibration and six warm requests")
    warm = rows[1:]
    ms = sum(r["span_ms"] for r in warm) / sum(r["span_frames"] for r in warm)
    return dict(first_ms=median(r["first_ms"] for r in warm),
                worst_first_ms=max(r["first_ms"] for r in warm),
                ms_per_frame=ms, steady_x=MS / ms,
                whole_x=MS * sum(r["frames"] for r in warm) / sum(r["wall_ms"] for r in warm),
                buffer_ms=max(r["extra_buffer_ms"] for r in warm))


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

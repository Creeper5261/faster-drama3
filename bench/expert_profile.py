"""Count routed experts on committed decode positions, in layer-major order.

Use separate calibration and evaluation requests from the same model. A budget
selects a deterministic, temporally stratified sample across input utterances.
Optionally include the target prefill once per request at a specified weight.
The reusable header and reference audio never contribute to the profile.
"""
import argparse
from pathlib import Path

from codebook import read, target_start


def positions(lengths, budget=None):
    total = sum(lengths)
    if not lengths or min(lengths) < 1 or not 1 <= (total if budget is None else budget) <= total:
        raise ValueError("empty input or invalid observation budget")
    if budget is None:
        budget = total
    # Distribute the remainder by largest fractional part, breaking ties by input order.
    counts = [n * budget // total for n in lengths]
    order = sorted(range(len(lengths)), key=lambda i: -(lengths[i] * budget % total))
    for i in order[:budget - sum(counts)]:
        counts[i] += 1
    return [[(2*j+1) * n // (2*k) for j in range(k)] for n, k in zip(lengths, counts)]


def histogram(paths, budget=None, *, prefill_weight=0):
    if type(prefill_weight) is not int or not 0 <= prefill_weight < 2**32:
        raise ValueError("invalid target prefill weight")
    if len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("duplicate calibration trace")
    lengths = []
    for path in paths:
        with path.open() as f:
            lengths.append(sum(line.startswith("frame ") for line in f))
    counts = [[0]*256 for _ in range(40)]
    for path, selected, length in zip(paths, positions(lengths, budget), lengths):
        with path.open() as f:
            trace = read(f)
        if len(trace["frames"]) != length:
            raise ValueError("frame count changed")
        settings = trace["settings"]
        prompt = len(settings[0])

        def add(position, weight):
            for layer, row in enumerate(counts):
                for expert in trace["routes"][position, layer][::2]:
                    row[int(expert)] += weight

        if prefill_weight:
            refs = dict(settings[4]) if len(settings) > 4 else {}
            start = target_start(list(map(int, settings[0])), refs)
            for position in range(start, prompt):
                add(position, prefill_weight)
        for step in selected:
            add(prompt + step, 1)
    if any(max(row) >= 2**32 for row in counts):
        raise ValueError("expert count exceeds uint32")
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--frames", type=int)
    parser.add_argument("--prefill-weight", type=int, default=0,
                        help="count per target prompt row, independent of --frames (default 0)")
    args = parser.parse_args()
    for bank in histogram(args.paths, args.frames, prefill_weight=args.prefill_weight):
        print(*bank)

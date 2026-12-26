"""Verify real sampling and wall-clock delivery in the two-position timing lab."""
import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import codebook
from stream_metrics import measure, rollup


def fixed(path):
    data = list(map(int, path.read_text().split()))
    seed, limit, length = data[:3]
    if not 0 < length <= 8192 or not 0 < limit <= 4096:
        raise ValueError("invalid generation bounds")
    prompt = data[3:3+length]
    n = data[3+length]
    codes = data[4+length:]
    if (len(codes) != 10*n or not 0 < n <= limit or
            any(not 0 <= x < 4096 for x in codes) or any(not 0 <= x < 252288 for x in prompt)):
        raise ValueError("invalid code or prompt")
    return seed, limit, prompt, [tuple(codes[i:i+10]) for i in range(0, len(codes), 10)]


def verify_attempts(frames, limit, rate, phase, attempts):
    """The tentative row predicts the input *after* the frame being checked."""
    if rate not in (-3, -2, -1, 0, 25, 50, 75, 100) or not 0 <= phase < 4:
        raise ValueError("invalid policy")
    # Online policies cannot know the end in advance. They can leave one
    # speculative hidden row beyond the true EOS, which must be discarded.
    stop = min(len(frames) + int(rate < -1), limit-1)
    pos = 4
    misses = []
    for j, (frame, c0, c1, hit) in enumerate(attempts):
        if frame != pos or frame >= stop or rate == -1:
            raise ValueError("non-causal or duplicate attempt")
        if rate == -2 and frames[frame-1][:2] != (c0, c1):
            raise ValueError("proposal did not repeat the previous pair")
        expected = frames[frame][:2] if frame < len(frames) else None
        same = expected == (c0, c1)
        if (not 0 <= c0 < 4096 or not 0 <= c1 < 4096 or hit != int(same)
                or (rate >= 0 and same != ((j+phase) % 4 * 25 < rate))):
            raise ValueError("reported hit or requested rate disagrees with real codes")
        if not hit:
            misses.append(frame)
        pos += 1 + hit
    if rate != -1 and pos < stop:
        raise ValueError("missing attempt")
    return misses


def committed(path, miss_positions, end):
    # Remove exactly one tentative computation per miss, including a possible
    # last one beyond EOS. The remaining trace must match the serial control.
    skip = Counter((tag, pos, layer) for pos in miss_positions
                   for tag in ("route", "layer_bits") for layer in range(40))
    for line in path.read_text().splitlines():
        if line.startswith(("route ", "layer_bits ")):
            tag, pos, layer, *_ = line.split()
            key = tag, int(pos), int(layer)
            if skip[key]:
                skip[key] -= 1
                continue
        yield line
    if any(skip.values()):
        raise ValueError("missing rejected computation")
    yield "finish "+end


def inspect(path, prompt_id, rate, phase, diagnostics):
    seed, limit, prompt, frames = fixed(path/"frames.fixed")
    lines = (path/"events.tsv").read_text().splitlines()
    tag, slots, actual_rate, offset, finish, wall = lines[0].split()
    if (tag != "run" or int(actual_rate) != rate or int(offset) != phase or
            not 1 <= int(slots) <= 256 or not math.isfinite(float(wall))):
        raise ValueError("inconsistent run metadata")
    packets, attempts = [], []
    for line in lines[1:]:
        kind, *values = line.split()
        if kind == "pcm" and len(values) == 2:
            packets.append((int(values[0]), float(values[1])))
        elif kind == "try" and len(values) == 4:
            attempts.append(tuple(map(int, values)))
        else:
            raise ValueError("invalid event")
    misses = verify_attempts(frames, limit, rate, phase, attempts)
    pcm = (path/"audio.pcm").read_bytes()
    if len(pcm) != len(frames)*4096 or int(finish) != int(len(frames) == limit):
        raise ValueError("PCM length or stop reason")
    timings = measure(len(pcm)//2, float(wall), packets)
    end = "length" if int(finish) else "eos"
    trace = None
    if diagnostics:
        rows = committed(path/"decode.trace", (len(prompt)+m for m in misses), end)
        trace = codebook.read(rows, allow_limit=True)
        if trace["frames"] != frames or trace["settings"][0] != list(map(str, prompt)):
            raise ValueError("codes or prompt differ from trace")
    return dict(name=path.name, question=prompt_id, slots=int(slots), rate=rate, end=end,
                attempts=len(attempts), hits=len(attempts)-len(misses), **timings,
                pcm_sha256=hashlib.sha256(pcm).hexdigest()), (seed, limit, prompt, frames, pcm), trace


def score(root, inputs, rates, rounds):
    if (root/"done").read_text().strip() != "ok" or -1 not in rates or len(set(rates)) != len(rates):
        raise ValueError("incomplete run or no single-position control")
    runs = []
    checked = Counter()
    expected = set()
    for i, source in enumerate(inputs):
        truth = fixed(source)
        baseline = None
        for r in range(max(1, rounds)):
            for rate in sorted(rates, key=lambda x: (x != -1, x)):
                path = root/f"r{r}-q{i}-p{rate}"
                expected.add(path.name)
                sample, data, trace = inspect(path, i, rate, (r+i) % 4, rounds == 0)
                if data[:-1] != truth:
                    raise ValueError(f"{path.name} differs from input trajectory")
                if baseline is None:
                    baseline, serial_trace = data, trace
                if data != baseline:
                    raise ValueError(f"{path.name} differs from single-step PCM or codes")
                if trace:
                    for key in ("layers", "routes", "draws", "settings"):
                        if serial_trace[key] != trace[key]:
                            raise ValueError(f"{path.name} differs at {key}")
                    if rate != -1:
                        checked.update({k: len(trace[k]) for k in ("layers", "routes", "draws")})
                runs.append(sample)
    if {x.name for x in root.glob("r*-q*-p*")} != expected or len({x["slots"] for x in runs}) != 1:
        raise ValueError("unexpected records or mixed plans")
    groups = defaultdict(list)
    for row in runs:
        groups[row["rate"]].append(row)
    summary = {}
    for rate, rows in groups.items():
        n, h = sum(x["attempts"] for x in rows), sum(x["hits"] for x in rows)
        summary[rate] = dict(requests=len(rows), attempts=n, hits=h, fraction=h/n if n else None,
                             total_frames=sum(x["frames"] for x in rows), **rollup(rows))
    return dict(diagnostic=rounds == 0, checked=checked, summary=summary, runs=runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("rounds", type=int)
    parser.add_argument("rates", help="comma separated percentages, serial (-1), repeat (-2), stale (-3)")
    parser.add_argument("inputs", nargs="+", type=Path)
    a = parser.parse_args()
    print(json.dumps(score(a.root, a.inputs, list(map(int, a.rates.split(","))), a.rounds), indent=2))

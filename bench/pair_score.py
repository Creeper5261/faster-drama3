"""Verify real sampling and wall-clock delivery in the variable-width timing lab."""
import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import codebook
from stream_metrics import measure, rollup


def fixed(path, *, request=False, conditioning=None):
    fields = path.read_text().split()
    trailer = []
    if "prefix" in fields:
        i = fields.index("prefix")
        fields, trailer = fields[:i], fields[i:]
    data = list(map(int, fields))
    if len(data) < 4:
        raise ValueError("short request")
    seed, limit, length = data[:3]
    if not 0 < length <= 8192 or not 0 < limit <= 4096:
        raise ValueError("invalid generation bounds")
    if len(data) < 4 + length:
        raise ValueError("short prompt")
    prompt = data[3:3+length]
    n = data[3+length]
    codes = data[4+length:]
    if (len(codes) != 10*n or not 0 <= n <= limit or (not request and n == 0) or
            any(not 0 <= x < 4096 for x in codes) or any(not 0 <= x < 252288 for x in prompt)):
        raise ValueError("invalid code or prompt")
    if trailer:
        if len(trailer) < 3:
            raise ValueError("short prefix descriptor")
        end, count = map(int, trailer[1:3])
        if (not 5 <= end < length or prompt[end-5:end] != [248046, 198, 248045, 846, 198]
                or len(trailer) != 3 + 12*count):
            raise ValueError("invalid prefix descriptor")
        refs = {}
        for i in range(3, len(trailer), 12):
            pos = int(trailer[i+1])
            row = tuple(map(int, trailer[i+2:i+12]))
            if (trailer[i] != "ref" or not 0 <= pos < end or pos in refs
                    or prompt[pos] != 248099+row[0] or any(not 0 <= c < 4096 for c in row)):
                raise ValueError("invalid reference")
            refs[pos] = row
        if set(refs) != {i for i, t in enumerate(prompt) if 248099 <= t < 252195}:
            raise ValueError("incomplete prompt conditioning")
        if conditioning is not None:
            conditioning.update(refs)
    return seed, limit, prompt, [tuple(codes[i:i+10]) for i in range(0, len(codes), 10)]


def verify_windows(frames, limit, rate, phase, attempts, depth):
    """Rebuild the legal sequence of windows without trusting reported hits."""
    if (rate not in (-4, -3, -2, -1, 0, 25, 50, 75, 100) or not 0 <= phase < 4
            or not 1 <= depth <= 3 or (rate == -1 and depth != 1)):
        raise ValueError("invalid policy")
    # The last sampled pair can still be the input that produces EOS.
    # Live proposals know only the limit, even on the final window.
    missed, windows = [], []
    pos, used = 3, 0
    while rate != -1 and pos < min(len(frames), limit-2):
        pair = frames[pos][:2]
        if rate == -4 and any(f[:2] != pair for f in frames[pos-2:pos]):
            pos += 1
            continue
        size = min(depth, limit-pos-2)
        if rate >= 0:
            size = min(size, len(frames)-pos-1)
        if not size:
            break
        hits = 0
        for j in range(size):
            if used >= len(attempts):
                raise ValueError("missing attempt")
            frame, c0, c1, hit = attempts[used]
            used += 1
            if frame != pos+j+1 or not 0 <= c0 < 4096 or not 0 <= c1 < 4096:
                raise ValueError("non-causal position or invalid pair")
            if rate in (-4, -2) and pair != (c0, c1):
                raise ValueError("repeat proposal disagrees with anchor")
            same = frame < len(frames) and frames[frame][:2] == (c0, c1)
            if (hit != int(same) or
                    (rate >= 0 and same != ((len(windows)+phase+j) % 4 * 25 < rate))):
                raise ValueError("reported hit or control disagrees with real codes")
            if not hit:
                break
            hits += 1
        windows.append((pos, size, hits))
        missed.extend(range(pos+hits+1, pos+size+1))
        pos += 1 + hits
    if used != len(attempts):
        raise ValueError("extra attempt")
    return missed, windows


def verify_attempts(frames, limit, rate, phase, attempts):
    return verify_windows(frames, limit, rate, phase, attempts, 1)[0]


def committed(path, miss_positions, end):
    # Several windows can reject the same position. Drop each occurrence
    # in execution order, including the speculative suffix beyond EOS.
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


def inspect(path, prompt_id, rate, phase, diagnostics, depth=1, *, expected_refs=None):
    recorded_refs = {}
    seed, limit, prompt, frames = fixed(path/"frames.fixed", conditioning=recorded_refs)
    # Older recordings stored reference rows only in the original request and diagnostic trace.
    if recorded_refs and expected_refs is not None and recorded_refs != expected_refs:
        raise ValueError("archived reference differs from input")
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
    misses, windows = verify_windows(frames, limit, rate, phase, attempts, depth)
    block_log = path/"windows.tsv"
    if block_log.exists() or depth > 1 or rate == -4:
        observed = [tuple(map(int, row.split())) for row in block_log.read_text().splitlines()]
        if observed != windows:
            raise ValueError("window boundaries or accepted prefix disagree")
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
                archived_refs=len(recorded_refs), depth=depth, attempts=len(attempts),
                hits=sum(w[2] for w in windows),
                windows=len(windows), rejected_rows=len(misses),
                prefixes=Counter(w[2] for w in windows), **timings,
                pcm_sha256=hashlib.sha256(pcm).hexdigest()), (seed, limit, prompt, frames, pcm), trace


def score(root, inputs, rates, rounds):
    if (not inputs or rounds < 0 or (root/"done").read_text().strip() != "ok"
            or -1 not in rates or len(set(rates)) != len(rates)):
        raise ValueError("incomplete run or no single-position control")
    runs = []
    checked = Counter()
    expected = set()
    for i, source in enumerate(inputs):
        refs = {}
        truth = fixed(source, request=True, conditioning=refs)
        baseline = None
        for r in range(max(1, rounds)):
            for policy in sorted(rates, key=lambda x: x != -1):
                rate, _, width = str(policy).partition(":")
                rate, depth = int(rate), int(width or 1)
                if rate >= 0 and not truth[-1]:
                    raise ValueError("missing oracle trajectory")
                suffix = f"-d{depth}" if depth > 1 else ""
                path = root/f"r{r}-q{i}-p{rate}{suffix}"
                if path.name in expected:
                    raise ValueError("duplicate policy")
                expected.add(path.name)
                sample, data, trace = inspect(path, i, rate, (r+i) % 4, rounds == 0, depth,
                                              expected_refs=refs)
                if data[:3] != truth[:3] or (truth[-1] and data[3] != truth[-1]):
                    raise ValueError(f"{path.name} differs from input trajectory")
                if baseline is None:
                    baseline, serial_trace = data, trace
                if data != baseline:
                    raise ValueError(f"{path.name} differs from single-step PCM or codes")
                if trace:
                    recorded = dict(trace["settings"][4]) if len(trace["settings"]) > 4 else {}
                    if recorded != refs:
                        raise ValueError("different reference conditioning")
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
        label = row["rate"] if row["depth"] == 1 else f'{row["rate"]}:{row["depth"]}'
        groups[label].append(row)
    summary = {}
    for rate, rows in groups.items():
        n, h = sum(x["attempts"] for x in rows), sum(x["hits"] for x in rows)
        summary[rate] = dict(requests=len(rows), attempts=n, hits=h, fraction=h/n if n else None,
                             total_frames=sum(x["frames"] for x in rows),
                             windows=sum(x["windows"] for x in rows),
                             rejected_rows=sum(x["rejected_rows"] for x in rows),
                             prefixes=sum((x["prefixes"] for x in rows), Counter()), **rollup(rows))
    return dict(diagnostic=rounds == 0, checked=checked, summary=summary, runs=runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("rounds", type=int)
    parser.add_argument("rates", help="RATE[:K], comma separated, includes serial (-1)")
    parser.add_argument("inputs", nargs="+", type=Path)
    a = parser.parse_args()
    print(json.dumps(score(a.root, a.inputs, [int(r) if ":" not in r else r for r in a.rates.split(",")], a.rounds), indent=2))

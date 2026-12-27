"""Compare two independently generated, instrumented CUDA traces from one GGUF.

Model identity must be checked by the caller. Packet sizes and wall times are
not part of the codebook. Natural termination is required by default.
"""
import argparse
import json
import math
from pathlib import Path


def target_start(tokens, refs):
    """First target position after the tokenizer's system and user header."""
    header = [248046, 198, 248045, 846, 198]
    start = max(refs)+1 if refs else next((i for i, t in enumerate(tokens) if t == header[0]), -1)
    boundary = start + len(header)
    if start < 0 or tokens[start:boundary] != header or boundary >= len(tokens):
        raise ValueError("invalid reference boundary" if refs else "invalid plain user header")
    return boundary


def read(lines, allow_limit=False):
    meta, frames, steps = {}, [], []
    layers, routes, draws = {}, {}, {}
    refs = {}
    samples = 0
    for line in lines:
        row = line.split()
        if not row:
            continue
        kind = row[0]
        if "finish" in meta:
            raise ValueError("data after finish")
        if kind in ("cuda", "request", "prompt", "schedule", "host_q3_percent=0", "finish"):
            if kind in meta:
                raise ValueError(f"duplicate {kind}")
            meta[kind] = row[1:]
        elif kind == "ref":
            if len(row) != 12 or int(row[1]) in refs:
                raise ValueError("duplicate or malformed reference")
            codes = tuple(map(int, row[2:]))
            if any(not 0 <= c < 4096 for c in codes):
                raise ValueError("invalid reference code")
            refs[int(row[1])] = codes
        elif kind == "frame":
            if len(row) != 13 or int(row[1]) != len(frames):
                raise ValueError("frame order or width")
            codes = tuple(map(int, row[2:12]))
            if any(not 0 <= c < 4096 for c in codes):
                raise ValueError("invalid code")
            frames.append(codes)
        elif kind == "pcm":
            if int(row[1]) <= 0:
                raise ValueError("empty PCM packet")
            samples += int(row[1])
        elif kind == "step_s":
            steps.append(int(row[1]))
        elif kind in ("layer_bits", "route", "draw"):
            key = int(row[1]), int(row[2])
            table, width = {"layer_bits": (layers, 5), "route": (routes, 19),
                            "draw": (draws, 8)}[kind]
            if key in table or len(row) != width:
                raise ValueError(f"duplicate or malformed {kind}")
            if kind == "route":
                ids = set(map(int, row[3::2]))
                weights = list(map(float, row[4::2]))
                if (len(ids) != 8 or min(ids) < 0 or max(ids) >= 256
                        or any(not 0 <= w <= 1 for w in weights)
                        or not math.isclose(sum(weights), 1, abs_tol=1e-6)):
                    raise ValueError("invalid top-8 route")
            table[key] = tuple(row[3:])

    if set(meta) != {"cuda", "request", "prompt", "schedule", "host_q3_percent=0", "finish"}:
        raise ValueError("incomplete trace or unsupported weight format")
    n = len(frames)
    request = meta["request"]
    if len(request) != 7 or not n or samples != n*2048 or not meta["prompt"]:
        raise ValueError("invalid request, empty output or incomplete PCM")
    end = meta["finish"]
    limit = int(request[1])
    if end == ["eos"] and n < limit:
        count = n+1
    elif allow_limit and end == ["length"] and n == limit:
        count = n
    else:
        raise ValueError(f"unexpected termination {end}")
    if steps != list(range(count)):
        raise ValueError("missing decode step")
    schedule = meta["schedule"]
    if len(schedule) != 5:
        raise ValueError("malformed schedule")
    reused = int(schedule[2])
    prompt = len(meta["prompt"])
    tokens = list(map(int, meta["prompt"]))
    if {i: row[0] for i, row in refs.items()} != {
            i: t-248099 for i, t in enumerate(tokens) if 248099 <= t < 252195}:
        raise ValueError("reference rows disagree with semantic tokens")
    # The cached envelope ends after the user header, before the first
    # target token. Reject a trace that skips even one extra position.
    boundary = target_start(tokens, refs) if refs or reused else 0
    if (schedule[1] != "reused" or reused not in (0, boundary) or reused >= prompt
            or (reused and not int(schedule[0]) & 1)):
        raise ValueError("invalid prefix")
    positions = range(reused, prompt+count-1)
    if (len(routes) != 40*len(positions) or layers.keys() != routes.keys()
            or any(p not in positions or not 0 <= i < 40 for p, i in routes)):
        raise ValueError("incomplete layer coverage")
    mode = int(request[2])
    if mode not in (0, 1, 2):
        raise ValueError("unsupported sampler")
    semantic = 2
    if (len(draws) != n*9+count*semantic or any(
            not 0 <= f < count or not 0 <= i < semantic+(9 if f < n else 0) for f, i in draws)):
        raise ValueError("incomplete sampling coverage")
    for (_, j), entry in draws.items():
        vocabulary = 4097 if j < semantic else (4096 if mode == 0 else 1024)
        if not (0 < int(entry[-2]) <= vocabulary and 0 <= int(entry[-1]) < vocabulary):
            raise ValueError("invalid sampler decision")
    # C0 retry entries are present even for deterministic argmax fallback.
    recent = [0 if t == 248046 else t-248098 if 248099 <= t < 252195 else -1
              for t in tokens[-16:]]
    for i in range(count):
        first, retry = draws[i, 0], draws[i, 1]
        if first[0] != retry[0] or (mode == 1 and (retry[1] != retry[2] or retry[3] != "1")):
            raise ValueError("invalid semantic retry")
        picked = int(first[-1])
        if picked in recent and (picked != 0 or mode != 0):
            picked = int(retry[-1])
        if picked != (frames[i][0]+1 if i < n else 0):
            raise ValueError("semantic decision disagrees with frame or EOS")
        recent = (recent + [picked])[-16:]
    for i, codes in enumerate(frames):
        if any(int(draws[i, semantic+j][-1]) != c for j, c in enumerate(codes[1:])):
            raise ValueError("residual decision disagrees with frame")
    settings = (meta["prompt"], request, dict(x.split("=") for x in meta["cuda"])["compact"],
                meta["host_q3_percent=0"])
    if refs:
        settings += (tuple(sorted(refs.items())),)
    return dict(settings=settings, frames=frames, finish=end[0], reused=reused,
                layers=layers, routes=routes, draws=draws)


def compare(a, b):
    if a["settings"] != b["settings"]:
        raise ValueError("prompt, sampler, seed, limit or precision differs")
    left, right = a["frames"], b["frames"]
    first = next(([i, j, u, v] for i, (x, y) in enumerate(zip(left, right))
                  for j, (u, v) in enumerate(zip(x, y)) if u != v), None)
    result = dict(equal=left == right and a["finish"] == b["finish"],
                  frames=[len(left), len(right)], first_code=first,
                  finish=[a["finish"], b["finish"]], reused=[a["reused"], b["reused"]])
    # Prefill can be layer-major. Report the first shared mismatch in the
    # left trace's execution order, ignoring restored prefix coordinates.
    for name in ("layers", "routes", "draws"):
        x, y = a[name], b[name]
        result["first_"+name] = next((key for key in x if key in y and x[key] != y[key]), None)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("a", type=Path)
    cli.add_argument("b", type=Path)
    cli.add_argument("--allow-limit", action="store_true")
    args = cli.parse_args()
    with args.a.open() as first, args.b.open() as second:
        diff = compare(read(first, args.allow_limit), read(second, args.allow_limit))
    print(json.dumps(diff))
    raise SystemExit(0 if diff["equal"] else 1)

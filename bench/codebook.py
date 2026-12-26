"""Compare two independently generated, instrumented CUDA traces from one GGUF.

Model identity must be checked by the caller. Packet sizes and wall times are
not part of the codebook. Natural termination is required by default.
"""
import argparse
import json
from pathlib import Path


def read(lines, allow_limit=False):
    meta, frames, steps = {}, [], []
    layers, routes, draws = {}, {}, {}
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
    if schedule[1] != "reused" or reused not in (0, 16) or reused >= prompt:
        raise ValueError("invalid prefix")
    positions = range(reused, prompt+count-1)
    if (len(routes) != 40*len(positions) or layers.keys() != routes.keys()
            or any(p not in positions or not 0 <= i < 40 for p, i in routes)):
        raise ValueError("incomplete layer coverage")
    semantic = 1 if int(request[2]) == 1 else 2
    if (len(draws) != n*9+count*semantic or any(
            not 0 <= f < count or not 0 <= i < semantic+(9 if f < n else 0) for f, i in draws)):
        raise ValueError("incomplete sampling coverage")
    # Standard and RAS store the retry draw. The argmax fallback is
    # selected directly from logits, so it has no second draw record.
    if semantic == 2:
        recent = [0 if token == "248046" else -1 for token in meta["prompt"][-16:]]
        for i in range(count):
            picked = int(draws[i, 0][-1])
            if picked in recent and (picked != 0 or int(request[2]) != 0):
                picked = int(draws[i, 1][-1])
            if picked != (frames[i][0]+1 if i < n else 0):
                raise ValueError("semantic decision disagrees with frame or EOS")
            recent = (recent + [picked])[-16:]
    for i, codes in enumerate(frames):
        if any(int(draws[i, semantic+j][-1]) != c for j, c in enumerate(codes[1:])):
            raise ValueError("residual decision disagrees with frame")
    settings = (meta["prompt"], request, dict(x.split("=") for x in meta["cuda"])["compact"],
                meta["host_q3_percent=0"])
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
    # A restored prefix has no layer records. Only compare shared coordinates.
    for name in ("layers", "routes", "draws"):
        x, y = a[name], b[name]
        result["first_"+name] = min((key for key in x.keys() & y.keys() if x[key] != y[key]),
                                    default=None)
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

"""Validate an FD3_NUMERIC_TRACE capture against its uninstrumented CUDA run."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from codebook import compare, read


def signatures(x):
    # Vectorize across rows, in the same word order as decision_trace.hpp.
    result = np.full(x.shape[:-1], 14695981039346656037, dtype=np.uint64)
    for word in np.moveaxis(x.view(np.uint32), -1, 0):
        result ^= word
        result *= np.uint64(1099511628211)
    return result


def unpack(plain, instrumented, out):
    with (plain / "native.trace").open() as f:
        ref = read(f)
    with (instrumented / "native.trace").open() as f:
        run = read(f)
    equality = compare(ref, run)
    if ref != run or run["reused"]:
        raise ValueError(f"tracing altered results or omitted context: {equality}")
    meta, other = [json.loads((p / "record.json").read_bytes()) for p in (plain, instrumented)]
    n = len(run["frames"])
    prompt, request, compact, _ = run["settings"]
    if (any(meta[k] != other[k] for k in ("seed", "text", "frames", "finish"))
            or meta["frames"] != n or meta["seed"] != int(request[0])
            or int(request[2]) != 0 or compact != "1"):
        raise ValueError("need paired standard sampling with compact Tower")
    count = len(prompt) + n
    bb = np.empty((count, 40, 2048), np.float32)
    routers = np.empty((count, 40, 256), np.float32)
    final = np.empty((n+1, 1, 2048), np.float32)
    tw = np.empty((n, 13, 2048), np.float32)
    c0 = np.empty((n+1, 1, 4097), np.float32)
    codes = np.empty((n, 9, 4096), np.float32)
    groups = dict(bb=bb, router=routers, final=final, tw=tw, head=c0, residual=codes)
    seen = set()
    with (instrumented / "native.trace").open("rb") as f:
        for line in f:
            if not line.startswith(b"numeric "):
                continue
            _, name, i, j, raw = line.split()
            key, i, j = name.decode(), int(i), int(j)
            if key == "head" and j > 0:
                key, j = "residual", j-1
            elif key == "residual":
                raise ValueError("invalid head")
            array = groups[key]
            if (i, j, key) in seen or min(i, j) < 0 or len(raw) != 8 * array.shape[-1]:
                raise ValueError("duplicate or invalid numeric coordinate")
            seen.add((i, j, key))
            array[i, j] = np.frombuffer(bytes.fromhex(raw.decode()), dtype=">f4")
    if (len(seen) != sum(a.shape[0]*a.shape[1] for a in groups.values())
            or not all(np.isfinite(a).all() for a in groups.values())):
        raise ValueError("missing or non-finite values")
    inputs = np.array([[int(run["layers"][i, j][1]) for j in range(40)]
                       for i in range(count)], dtype=np.uint64)
    if not np.array_equal(signatures(bb), inputs):
        raise ValueError("Backbone residual bits disagree with stock")
    for a, skip in [(c0, 0), (codes, 2)]:
        expected = np.array([[int(run["draws"][i, j+skip][0]) for j in range(a.shape[1])]
                             for i in range(len(a))], dtype=np.uint64)
        if not np.array_equal(signatures(a), expected):
            raise ValueError("head bits disagree with stock")
    out.mkdir(parents=True, exist_ok=False)
    for j in range(40):
        routes = np.array([run["routes"][i, j] for i in range(count)])
        ids = routes[:, ::2].astype(np.int32)
        prob = routes[:, 1::2].astype(np.float32)
        np.savez(out / f"bb{j:02}.npz", hidden=bb[:, j], router=routers[:, j], ids=ids, prob=prob)
    np.savez(out / "final.npz", hidden=final[:, 0], logits=c0[:, 0])
    np.savez(out / "tower.npz", hidden=tw, logits=codes)
    equality.update(positions=count, numeric_rows=len(seen), prompt=len(prompt),
                    pcm_equal=meta["pcm_sha256"] == other["pcm_sha256"],
                    codes_sha256=hashlib.sha256(np.array(ref["frames"], "<i4").tobytes()).hexdigest())
    print(out.name, equality, flush=True)
    (out / "verified.json").write_text(json.dumps(equality, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plain", type=Path)
    parser.add_argument("probe", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    unpack(args.plain, args.probe, args.output)

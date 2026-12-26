"""Run the production C++ sampler against the upstream sampler on the SAME scores."""
import argparse
from collections import Counter
from pathlib import Path
import struct
import subprocess

import numpy as np
import torch

from codebook import read
from sampling_check import draw, options
from weights import tower, write_json


def cross(binary, out, window, x, y, seed, main):
    n = len(y)
    if (x.shape != (n+1, 4097) or y.shape != (n, 9, 4096) or len(window) != n+1
            or x.dtype != np.float32 or y.dtype != np.float32):
        raise ValueError("logit/history shape")
    payload = bytearray(struct.pack("=Ififi", seed, *main, n))
    for i in range(n+1):
        payload.extend(struct.pack("=16i", *window[i]))
        payload.extend(x[i].tobytes())
        if i < n:
            payload.extend(y[i].tobytes())
    result = subprocess.run([binary], input=payload, check=True, stdout=subprocess.PIPE, timeout=60)
    (out / "native.txt").write_bytes(result.stdout)
    actual, chosen = {}, {}
    for row in result.stdout.decode().splitlines():
        kind, t, *fields = row.split()
        if kind == "draw":
            actual[int(t), int(fields[0])] = tuple(map(int, fields[2:]))
        elif kind == "main":
            chosen[int(t)] = int(fields[0])
    torch.manual_seed(seed)
    retry = (tower.RAS_TEMPERATURE, tower.RAS_TOP_K, tower.RAS_TOP_P)
    counts, diffs = Counter(), []
    for i in range(n+1):
        calls = [(x[i], main), (x[i], retry)]
        if i < n:
            calls.extend((head, main) for head in y[i])
        ids = []
        for j, (head, opt) in enumerate(calls):
            ref = draw(torch.from_numpy(head), opt)
            ids.append(ref[-1])
            counts["draws"] += 1
            got = actual[i, j]
            for k, a, b in zip(("order", "eligible", "count", "winner"), ref, got):
                counts[k + "_diff"] += int(a != b)
            if ref != got:
                diffs.append([i, j, ref, got])
        expected = ids[int(ids[0] != 0 and ids[0] in window[i])]
        counts["semantic_diff"] += int(chosen[i] != expected)
    write_json(out / "result.json", dict(counts, differing_draws=diffs))
    print(out.name, dict(counts), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("binary", "stock", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("sources", nargs="+", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    for case in sorted(d for d in args.stock.iterdir() if d.is_dir()):
        with (case / "native.trace").open() as f:
            run = read(f)
        seed, opt = options(run["settings"][1])
        ids = [-1]*16 + [row[0]+1 for row in run["frames"]]
        window = [ids[i:i+16] for i in range(len(ids)-15)]
        for src in args.sources:
            out = args.output / (src.name + "-" + case.name)
            out.mkdir()
            x, y = [np.load(src / case.name / name)["logits"] for name in ("final.npz", "tower.npz")]
            cross(args.binary, out, window, x, y, seed, opt)
    # Stress order-dependent tie breaking independently of the model.
    tied = args.output / "ties"
    tied.mkdir()
    x = np.arange(9*4097, dtype=np.float32).reshape(9, 4097) % 11
    y = np.arange(8*9*4096, dtype=np.float32).reshape(8, 9, 4096) % 11
    cross(args.binary, tied, [[-1]*16]*9, x, y, 17, (.7, 30, .7))


if __name__ == "__main__":
    main()

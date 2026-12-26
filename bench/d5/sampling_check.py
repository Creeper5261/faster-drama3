"""Cross-replay stock logits with the upstream standard CPU sampler and matched MT seed."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from codebook import read
from weights import tower, write_json


def signature(ids):
    h = 14695981039346656037
    for i in ids:
        h = ((h ^ i) * 1099511628211) & ((1 << 64) - 1)
    return h


def options(request):
    seed, _, mode, temp, k, p, eps = request
    if int(mode) != 0 or float(eps) not in (-1, 0):
        raise ValueError("only standard sampling is supported")
    return int(seed), (float(temp), int(k), float(p))


def draw(row, opt):
    temp, k, p = opt
    values, order = torch.sort(row.float()/max(temp, tower.MIN_TEMPERATURE), descending=True)
    live = values.softmax(-1).cumsum(-1)[:k] <= p
    live[0] = True
    order = order[:k]
    kept = order[live]
    winner = tower.sample_top_k_top_p(row[None], *opt).item()
    if winner not in kept.tolist():
        raise ValueError("official winner outside reconstructed support")
    return (signature(order.tolist()), signature(kept.tolist()), len(kept), winner)


def replay(history, src, out, semantic=None):
    with (history / "native.trace").open() as f:
        run = read(f)
    seed, main = options(run["settings"][1])
    retry = (tower.RAS_TEMPERATURE, tower.RAS_TOP_K, tower.RAS_TOP_P)
    heads = torch.from_numpy(np.load(src / "tower.npz")["logits"])
    c0 = torch.from_numpy(np.load((semantic or src) / "final.npz")["logits"])
    n = len(run["frames"])
    if c0.shape != (n+1, 4097) or heads.shape != (n, 9, 4096):
        raise ValueError("unaligned logits")
    torch.manual_seed(seed)
    counts = Counter()
    recent = []
    first, failures = None, []
    out.mkdir(parents=True, exist_ok=False)
    with (out / "draws.jsonl").open("w", encoding="utf-8") as log:
        for i in range(n+1):
            calls = [(c0[i], main), (c0[i], retry)]
            if i < n:
                calls.extend((h, main) for h in heads[i])
            ids = []
            for j, (row, opt) in enumerate(calls):
                ref = draw(row, opt)
                native = tuple(map(int, run["draws"][i, j][1:]))
                ids.append(ref[-1])
                counts["draws"] += 1
                for field, left, right in zip(("order", "eligible", "count", "winner"), ref, native):
                    counts[field + "_diff"] += int(left != right)
                if ref != native:
                    failures.append([i, j])
                print(json.dumps([i, j, ref, native]), file=log)
            repeated = ids[0] > 0 and ids[0] in recent
            counts["repeated"] += int(repeated)
            actual = run["frames"][i] if i < n else (-1,)
            proposed = [ids[int(repeated)] - 1, *ids[2:]]
            for j, (a, b) in enumerate(zip(actual, proposed)):
                counts["codes_including_stop"] += 1
                counts["final_diff"] += int(a != b)
                if a != b and first is None:
                    first = [i, j, b, a]  # proposed, stock (same order as free.py)
            # Every frame is a separate conditional comparison. Use observed history.
            recent = (recent + [actual[0]+1])[-tower.RAS_WINDOW_FRAMES:]
    result = dict(counts, first_code=first, differing_draws=failures,
                  columns=["frame", "head", "proposed", "stock"])
    print(out.name, {k: v for k, v in result.items() if k != "differing_draws"}, flush=True)
    write_json(out / "summary.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    parser.add_argument("logits", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--semantic", type=Path, help="C0 source for a Tower-only replay")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for src in sorted(args.stock.iterdir()):
        if src.is_dir():
            semantic = args.semantic / src.name if args.semantic else None
            replay(src, args.logits / src.name, args.output / src.name, semantic)

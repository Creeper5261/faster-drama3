"""Replay a frozen placement and causal refresh policies on identical decode routes."""

import argparse
from collections import Counter
import json
from pathlib import Path


def load(path):
    lines = path.read_text().splitlines()
    start = int(next(s.split()[1] for s in lines if s.startswith("prefill ")))
    banks = {}
    steps = {}
    for line in lines:
        if line.startswith("expert layer="):
            layer = int(line.split()[1].split("=")[1])
            banks[layer] = set(map(int, filter(None, line.split("hot_ids=")[1].split(","))))
        elif line.startswith("route "):
            parts = line.split()
            pos, layer = map(int, parts[1:3])
            if pos < start:
                continue
            ids = set(map(int, parts[3::2]))
            if len(ids) != 8 or not ids <= range_ids or layer in steps.setdefault(pos, {}):
                raise ValueError(f"invalid route at {path}:{pos}:{layer}")
            steps[pos][layer] = ids
    if banks.keys() != layers or not steps or any(s.keys() != layers for s in steps.values()):
        raise ValueError(f"incomplete trace: {path}")
    return banks, [steps[pos] for pos in sorted(steps)]


layers = set(range(40))
range_ids = set(range(256))


def replay(initial, requests, interval, limit):
    banks = {i: ids.copy() for i, ids in initial.items()}
    scores = [Counter() for _ in layers]
    hits = transfers = total = 0
    for request in requests:
        for step, routes in enumerate(request, 1):
            for i, ids in routes.items():
                hits += len(banks[i] & ids)
                total += len(ids)
                scores[i].update(ids)
            if interval == 0 or step % interval:
                continue
            for i, bank in banks.items():
                score = scores[i]
                cold = sorted(bank, key=lambda e: (score[e], e))
                hot = sorted(score.keys() - bank, key=lambda e: (-score[e], e))
                for old, new in zip(cold[:limit], hot):
                    if score[new] <= score[old] * 1.05:
                        break
                    bank.remove(old)
                    bank.add(new)
                    transfers += 1
                for e in score:
                    score[e] *= 0.5
    return dict(interval=interval, per_layer_limit=limit, hits=hits, total=total,
                swaps=transfers, upload_mib=transfers * 1.6875)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, nargs="+", help="warm traces in request order")
    runs = [load(path) for path in parser.parse_args().traces]
    initial = runs[0][0]
    if any(banks != initial for banks, _ in runs):
        raise ValueError("expected a common frozen layout")
    print(json.dumps([replay(initial, [r for _, r in runs], interval, limit)
                      for interval, limit in [(0, 0), (32, 8), (32, 1), (64, 1)]], indent=2))

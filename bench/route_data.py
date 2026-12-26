"""Pack warm, verified serial traces into a causal replay corpus."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import oracle_trace
from pair_score import fixed, inspect


def calibration(rows, mean):
    """Mirror hot_offsets, then stage one layer each step starting at 32."""
    if len(rows) < 71 or not 1 <= mean <= 256:
        raise ValueError("need a complete 40-layer warm-up")
    counts = [np.bincount(ids.reshape(-1), minlength=256)
              for ids in rows[:32].transpose(1, 0, 2)]
    order = sorted((-int(n), rank, layer) for layer, row in enumerate(counts)
                   for rank, n in enumerate(sorted(row, reverse=True)))
    quota = np.bincount([i for _, _, i in order[:40*mean]], minlength=40)
    out = np.zeros((40, 256), dtype=np.uint8)
    for i, k in enumerate(quota):
        cnt = np.bincount(rows[:32+i, i].ravel(), minlength=256)
        out[i, np.argsort(-cnt, kind="stable")[:k]] = 1
    return out


def unpack(folder, index):
    root = folder/f"r0-q{index}-p-1"
    if (folder/"done").read_text().strip() != "ok":
        raise ValueError(f"unfinished: {folder}")
    summary, data, trace = inspect(root, index, -1, index % 4, True)
    seed, limit = data[:2]
    if (summary["end"] != "eos" or trace["settings"][1][:2] != list(map(str, (seed, limit)))):
        raise ValueError(f"not a completed decode: {root}")
    path = root/"decode.trace"
    raw = path.read_bytes()
    if b"host_q3_percent=0 activation_bits=15\n" not in raw:
        raise ValueError("unsupported arithmetic")
    r = oracle_trace.parse(path, raw.rstrip()+b"\nfinish eos\n")
    if r.resident.sum() != 40*summary["slots"]:
        raise ValueError("cache mismatch")
    ids = (r.routes % 256).astype(np.uint8)
    meta = dict(name=f"{folder.name}-{index}", seed=seed, frames=r.rows, prompt=r.prompt,
                digest=hashlib.sha256(raw).hexdigest(), pcm=summary["pcm_sha256"],
                ms=r.steady_ms, first=summary["first_ms"], slots=summary["slots"])
    return ids, r, meta


def build(source, out):
    out.mkdir(exist_ok=False, parents=True)
    splits = [("corpus", i, "train" if i < 16 else "dev" if i < 20 else "held")
              for i in range(23)]
    splits += [("pilot", i, "held") for i in range(3)]
    splits += [("reseed36", i, "reseed") for i in range(16)]
    groups, records, known = {}, [], set()
    for f, i, part in splits:
        ids, r, meta = unpack(source/f, i)
        if not i:
            if fixed(source/f/"warm"/"frames.fixed") != fixed(source/f/"r0-q0-p-1"/"frames.fixed"):
                raise ValueError("warm-up changed")
            layout = calibration(ids, meta["slots"])
        if not np.array_equal(layout.ravel(), r.resident):
            raise ValueError(f"calibration mismatch: {meta['name']}")
        group = groups.setdefault(part, set())
        if (meta["prompt"], meta["seed"]) in known:
            raise ValueError("duplicate decode")
        known.add((meta["prompt"], meta["seed"]))
        group.add(meta["prompt"])
        name = meta["name"]
        np.savez(out/(name+".npz"), ids=ids, resident=layout, c01=r.c01, dac=r.dac,
                 serial=r.serial, waits=r.waits, **r.timing)
        ids.tofile(out/(name+".bin"))
        records.append(dict(**meta, split=part, warm_prompt=records[-i]["prompt"] if i else r.prompt))
        print(name, part, r.rows, round(r.steady_ms, 3), flush=True)
    if (groups["train"] != groups["reseed"] or groups["train"] & groups["dev"]
            or groups["held"] & (groups["train"] | groups["dev"])):
        raise ValueError("overlap between prompt folds")
    for slots in (11, 36):
        calibration(np.load(out/"corpus-0.npz")["ids"], slots).tofile(out/f"corpus{slots}.hot")
    (out/"manifest.json").write_text(json.dumps(records, indent=2))
    (out/"requests.txt").write_text("".join(f"{r['split']} {r['name']} {r['frames']}\n" for r in records))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    build(a.source, a.output)

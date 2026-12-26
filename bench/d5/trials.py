"""Prepare isolated inputs and count pre-feedback decisions in fd3-route-lab."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from codebook import read


def reference(src):
    meta = json.loads((src / "complete.json").read_bytes())
    p, n = meta["prompt"], meta["frames"]
    if (meta["finish"] != "eos" or not 0 < n < meta["limit"] or
            (meta["temperature"], meta["top_k"], meta["top_p"]) != (.7, 30, .7)):
        raise ValueError("expected complete standard-sampler reference")
    frames = np.load(src / "sequence.npz")["frames"]
    if (frames.shape != (p+n, 11) or frames[:p, 1:].any() or
            not np.array_equal(frames[p:, 0], frames[p:, 1]+248099)):
        raise ValueError("inconsistent reference")
    return meta, frames[:p, 0], frames[p:, 1:]


def prepare(src, dest):
    meta, prompt, codes = reference(src)
    stem = f"{meta['seed']} {meta['limit']} {len(prompt)}\n" + " ".join(map(str, prompt)) + "\n"
    dest.with_suffix(".prompt").write_text(stem)
    fixed = stem + str(len(codes)) + "\n" + "".join(" ".join(map(str, row))+"\n" for row in codes)
    dest.with_suffix(".fixed").write_text(fixed)
    layers = [np.load(src / f"bb{i:02d}.npz") for i in range(40)]
    ids, prob = (np.stack([a[key] for a in layers], axis=1) for key in ("ids", "prob"))
    if ids.shape != prob.shape or ids.shape != (len(prompt)+len(codes), 40, 8):
        raise ValueError("invalid routing geometry")
    with dest.with_suffix(".oracle").open("w") as f:
        f.write(fixed)
        np.savetxt(f, np.concatenate((ids, prob), -1).reshape(-1, 16), fmt=["%d"]*8 + ["%.9g"]*8)


def first_difference(ref, run):
    for i, (a, b) in enumerate(zip(ref, run)):
        if a != b:
            return [i//10, i%10, int(a), int(b)]
    if len(ref) != len(run):
        raise ValueError("missing EOS")
    return None


def validate_run(result, free, meta, prompt):
    # Read provenance even without tracing. Correct codes alone cannot
    # distinguish an independent decode from an oracle-fed replay.
    kind, route, policy, slots, seed, limit, *ids = result.with_suffix(".mode").read_text().split()
    route, policy, slots = int(route), int(policy), int(slots)
    routes = ("free", "locked", "point", "ids", "full")
    policies = ("native", "both", "input", "middle", "fp", "tree", "fold",
                "both-tree", "both-fold", "native-fold")
    if (kind != ("free" if free else "forced") or (route == 0) != free or
            route not in range(len(routes)) or policy not in range(len(policies)) or
            slots not in (0, 11) or (slots and (route > 1 or policy))):
        raise ValueError("inconsistent experiment mode")
    if (int(seed) != meta["seed"] or int(limit) != meta["limit"] or
            list(map(int, ids)) != prompt.tolist()):
        raise ValueError("mismatched sampling inputs")
    trace = result.with_suffix(".trace")
    if trace.exists():
        with trace.open() as f:
            expected = "native" if route < 2 else "oracle"
            if f.readline().split() != ["lab", f"feedback={kind}", f"route={expected}"]:
                raise ValueError("inconsistent trace mode")
    return dict(intervention=routes[route], arithmetic=policies[policy], slots=slots)


def score(src, result, free):
    meta, prompt, codes = reference(src)
    run = validate_run(result, free, meta, prompt)
    ref = [*codes.reshape(-1).tolist(), -1]
    chosen = list(map(int, result.with_suffix(".choices").read_text().split()))
    pcm = result.with_suffix(".pcm").read_bytes()
    n = len(chosen)//10
    if (not 0 < n < meta["limit"] or len(chosen) != n*10+1 or
            len(pcm) != n*4096 or (not free and n != len(codes))):
        raise ValueError("wrong output length")
    raw = result.with_suffix(".f32")
    if raw.exists() and raw.stat().st_size != 4 * (n * (10*4096+1) + 4097):
        raise ValueError("truncated or misaligned raw logits")
    out = dict(**run, reference_frames=len(codes), frames=n, free=free,
               first=first_difference(ref, chosen), pcm=hashlib.sha256(pcm).hexdigest())
    if free:
        if chosen[-1] != -1 or min(chosen[:-1]) < 0 or max(chosen[:-1]) > 4095:
            raise ValueError("invalid natural termination")
        trace = result.with_suffix(".trace")
        if trace.exists():
            with trace.open() as f:
                data = read(f)
            if (chosen[:-1] != np.asarray(data["frames"]).flatten().tolist()
                    or list(map(int, data["settings"][0])) != prompt.tolist()
                    or int(data["settings"][1][0]) != meta["seed"]):
                raise ValueError("inconsistent independent decode")
        out["exact"] = out["first"] is None
    else:
        out["different"] = [sum(a != b for a, b in zip(ref[j::10], chosen[j::10])) for j in range(10)]
        out["terminal_choice"] = chosen[-1]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "free", "fixed"])
    parser.add_argument("reference", type=Path)
    parser.add_argument("path", type=Path)
    parser.add_argument("--round", type=int, default=0)
    args = parser.parse_args()
    cases = sorted(p for p in args.reference.iterdir() if p.is_dir())
    if not cases:
        raise ValueError("no cases")
    if args.mode == "prepare":
        args.path.mkdir(parents=True, exist_ok=False)
        for i, src in enumerate(cases, 1):
            prepare(src, args.path / str(i))
    else:
        print(json.dumps([score(src, args.path / f"{args.round}-{i}", args.mode == "free")
                          for i, src in enumerate(cases, 1)], indent=2))


if __name__ == "__main__":
    main()

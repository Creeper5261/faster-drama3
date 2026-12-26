"""Summarize paired raw logits, router sets and residuals on the same trajectory.

TV and KL are per-position on raw softmax distributions before filtering.
They are neither additive error terms nor perceptual quality scores.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def load(src, name):
    with np.load(src / (name + ".npz")) as data:
        values = dict(data)
    if not all(np.isfinite(v).all() for v in values.values()):
        raise ValueError(src / name)
    return values


def aligned(a, b):
    if a.shape != b.shape or a.ndim != 2 or not len(a):
        raise ValueError((a.shape, b.shape))
    return a.astype(np.float64), b.astype(np.float64)


def residuals(a, b):
    a, b = aligned(a, b)
    d = a-b
    norm = np.linalg.norm(a, axis=1)
    if np.any(norm == 0):
        raise ValueError("zero reference activation")
    return dict(rel_l2=np.linalg.norm(d, axis=1)/norm, max_abs=np.abs(d).max(1))


def distribution(x):
    shift = x - x.max(1, keepdims=True)
    logp = shift - np.log(np.exp(shift).sum(1, keepdims=True))
    p = np.exp(logp)
    return p, logp, -(p*logp).sum(1)


def logits(a, b):
    a, b = aligned(a, b)
    p, lp, hp = distribution(a)
    q, lq, hq = distribution(b)
    return dict(tv=.5*np.abs(p-q).sum(1), kl_nats=(p*(lp-lq)).sum(1),
                top1_changed=a.argmax(1) != b.argmax(1),
                entropy_left=hp, entropy_right=hq, delta_entropy=hq-hp,
                peak_left=p.max(1), peak_right=q.max(1), delta_peak=q.max(1)-p.max(1),
                centered_rms=(a-b).std(1), max_abs=np.abs(a-b).max(1))


def routes(left, right):
    x, y = aligned(left["router"], right["router"])
    a, b = left["ids"], right["ids"]
    if a.shape != b.shape or a.shape != (len(x), 8) or x.shape[1] != 256:
        raise ValueError("invalid route geometry")
    common = (a[:, :, None] == b[:, None, :]).any(2).mean(1)
    values = np.partition(x, (-9, -8), axis=-1)
    gap = values[:, -8] - values[:, -9]
    return dict(overlap=common, set_changed=common < 1, top1_changed=a[:, 0] != b[:, 0],
                gap_8_9=gap, router_rms=(x-y).std(1), **residuals(left["hidden"], right["hidden"]))


def summarize(columns):
    result = dict(count=len(next(iter(columns.values()))))
    for key, values in columns.items():
        if values.ndim != 1 or len(values) != result["count"] or not np.isfinite(values).all():
            raise ValueError(key)
        result[key] = dict(mean=float(values.mean()), max=float(values.max()))
        if values.dtype == bool:
            result[key]["events"] = int(values.sum())
        else:
            result[key].update(zip(("p50", "p95", "p99"), np.percentile(values, [50, 95, 99]).tolist()))
    return result


def stack(items):
    return {key: np.concatenate([d[key] for d in items]) for key in items[0]}


def check_case(a, b, c):
    info = json.loads((c / "verified.json").read_bytes())
    frames = load(a, "input")["frames"]
    if (not np.array_equal(frames, load(b, "input")["frames"]) or not info["equal"]
            or len(frames) != info["positions"] or len(frames)-info["prompt"] != info["frames"][0]
            or hashlib.sha256(frames[info["prompt"]:, 1:].astype("<i4").tobytes()).hexdigest()
            != info["codes_sha256"]):
        raise ValueError("fixed histories do not match")
    return info["prompt"], info["frames"][0]


def measure(roots, dest):
    cases = [{d.name for d in path.iterdir() if d.is_dir()} for path in roots.values()]
    if not all(names == cases[0] for names in cases):
        raise ValueError("missing or extra cases")
    pooled = defaultdict(list)
    per_case = {}
    for case in sorted(cases[0]):
        paths = {k: v / case for k, v in roots.items()}
        prompt, n = check_case(paths["A"], paths["B"], paths["C"])
        per_case[case] = {}
        raw = {}

        def store(pair, key, cols):
            name = pair + "/" + key
            pooled[name].append(cols)
            per_case[case][name] = summarize(cols)
            raw.update({name + "/" + k: v for k, v in cols.items()})

        main = ("A-B", "B-C", "A-C")
        for j in range(40):
            layers = {k: load(paths[k], f"bb{j:02}") for k in "ABC"}
            for pair in main:
                l, r = pair.split("-")
                rows = routes(layers[l], layers[r])
                if len(rows["overlap"]) != n+prompt:
                    raise ValueError("bad layer length")
                store(pair, f"bb{j:02}", rows)
                for phase, window in [("prefill", slice(None, prompt)), ("feedback", slice(prompt, None))]:
                    pooled[pair + "/routes_" + phase].append({k: v[window] for k, v in rows.items()})

        finals = {k: load(paths[k], "final") for k in "ABC"}
        for pair in main:
            l, r = pair.split("-")
            a, b = finals[l], finals[r]
            ha, hb = [d["hidden"][-(n+1):] for d in (a, b)]
            if ha.shape != (n+1, 2048) or a["logits"].shape != (n+1, 4097):
                raise ValueError("missing semantic rows")
            store(pair, "final", residuals(ha, hb))
            store(pair, "C0", logits(a["logits"], b["logits"]))

        towers = {k: load(path, "tower") for k, path in paths.items()}
        for pair in (*main, "B-BC", "BC-QC", "QC-C", "BC-C"):
            l, r = pair.split("-")
            a, b = towers[l], towers[r]
            if any(d["hidden"].shape != (n, 13, 2048) or d["logits"].shape != (n, 9, 4096)
                   for d in (a, b)):
                raise ValueError("missing tower layers or heads")
            for j in range(13):
                store(pair, f"tw{j:02}", residuals(a["hidden"][:, j], b["hidden"][:, j]))
            heads = []
            for j in range(9):
                rows = logits(a["logits"][:, j], b["logits"][:, j])
                store(pair, f"C{j+1}", rows)
                heads.append(rows)
            store(pair, "C1-9", stack(heads))
        # The swap touches only fields of the previous frame. Frame 0 is untouched.
        swapped = load(paths["BC"], "swap")
        y = swapped["logits"]
        x = towers["BC"]["logits"][:len(y)]
        if not np.array_equal(x[0], y[0]) or np.any(swapped["max_error"][1:] <= 0):
            raise ValueError("inactive or noncausal swap")
        store("swap", "C1-9", logits(x[1:].reshape(-1, 4096), y[1:].reshape(-1, 4096)))
        np.savez(dest / (case + ".npz"), **raw)
    if not per_case:
        raise ValueError("no cases")
    result = {key: summarize(stack(cols)) for key, cols in pooled.items()}
    for pair in main:
        for key in ("all", "routes"):
            keys = ["C0", "C1-9"] if key == "all" else [f"bb{i:02}" for i in range(40)]
            result[pair + "/" + key] = summarize(stack(
                [d for group in keys for d in pooled[pair + "/" + group]]))
    return dict(pooled=result, cases=per_case)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "gguf", "cuda", "controls", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    for path in (args.original, args.gguf, args.controls):
        if not (path / "complete.json").exists():
            raise ValueError(f"incomplete run {path}")
    controls = json.loads((args.controls / "complete.json").read_bytes())
    if len(set(controls["packed"])) != 78:
        raise ValueError("missing compact projections")
    checks = [json.loads((path / "inventory.json").read_bytes()) for path in (args.original, args.gguf)]
    if [d.pop("variant") for d in checks] != ["A", "B"] or checks[0] != checks[1]:
        raise ValueError("reference configurations do not match")
    args.output.mkdir(parents=True, exist_ok=False)
    result = measure(dict(A=args.original, B=args.gguf, C=args.cuda,
                          BC=args.controls / "BC", QC=args.controls / "QC"), args.output)
    with (args.output / "means.csv").open("w", newline="", encoding="utf-8") as stream:
        out = csv.writer(stream)
        out.writerow(["group", "stat", "mean", "count"])
        for name, row in result["pooled"].items():
            for field, stats in row.items():
                if field != "count":
                    out.writerow([name, field, stats["mean"], row["count"]])
    (args.output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False),
                                               encoding="utf-8")


if __name__ == "__main__":
    main()

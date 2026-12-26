"""Price causal CPU cache reads. Estimated critical paths, not decoder timings."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import oracle_trace

METHODS = ("fixed", "frequency", "recent", "tage", "markov", "mix")
LAYERS = np.arange(40)
MIB = 1.125  # gate + up in Q4_K, per requested expert


def calibrate(path, k):
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    if not np.isfinite(data).all():
        raise ValueError("nonfinite microbenchmark")

    def samples(mode):
        part = data[data[:, 1] == mode]
        part = part[np.lexsort((part[:, 2], part[:, 0]))]
        if len(np.unique(part[:, [0, 2]], axis=0)) != len(part):
            raise ValueError("duplicate microbenchmark row")
        return part

    base, wrong, right = map(samples, (0, k, k+10 if k == 1 else k+20))
    for part in (wrong, right):
        if not np.array_equal(part[:, [0, 2, 3]], base[:, [0, 2, 3]]):
            raise ValueError("unpaired baseline")
    if wrong[:, 5].any() or not np.array_equal(right[:, 5], np.minimum(base[:, 3], k)):
        raise ValueError("wrong microbenchmark intervention")
    # A busy worker pool can benefit even from *wrong* reads. Never credit
    # that common-mode difference to a successful prediction.
    gain = (wrong[:, 7] - right[:, 7])[right[:, 5] == k] / k
    return dict(read=np.median(wrong[:, 6]), hit=np.median(gain),
                wrong=np.median(wrong[:, 7]-base[:, 7]))


def overhead(path):
    with path.open() as f:
        table = list(csv.DictReader(f))
    return np.array([[np.median([float(r[col]) for r in table if r["method"] == m])/1000
                      for m in METHODS] for col in ("predict_ns", "observe_ns")])


def baseline(root, data, hot, manifest):
    """Calibrate a frozen layout only on unassisted development requests."""
    if (root/"done").read_text().strip() != "ok":
        raise ValueError("missing diagnostic sentinel")
    source = [m for m in manifest if m["split"] == "dev"]
    traces = []
    for i, row in enumerate(source):
        run = root/f"r0-q{i}-off"
        path = run/"decode.trace"
        if (run/"policy.tsv").read_text().split()[:3] != ["off", "0", "0"]:
            raise ValueError("assisted diagnostic")
        trace = oracle_trace.parse(path, path.read_bytes().rstrip()+b"\nfinish eos\n")
        ids = np.fromfile(data/(row["name"]+".bin"), np.uint8).reshape(-1, 40, 8)
        if (trace.prompt != row["prompt"] or not np.array_equal(trace.routes % 256, ids)
                or not np.array_equal(trace.resident, hot.ravel())):
            raise ValueError("timing layout or development prompt changed")
        traces.append(trace)
    timing = {key: sum(t.timing[key] for t in traces) for key in traces[0].timing}
    return fit(timing, np.concatenate([t.routes % 256 for t in traces]), hot)


def fit(timing, ids, hot):
    """Fit CPU us/cold and a layer GPU tail floor to observed overlap.

    Match mean exposed join, not total GPU time. The latter is unobserved.
    """
    cold = 8-hot[LAYERS[:, None], ids].sum(-1, dtype=int)
    if not np.allclose(8-cold.mean(0), timing["hot_hits"]/timing["rows"]):
        raise ValueError("timing layout mismatch")
    dense, cpu, join = [1000*timing[key]/timing["rows"]
                        for key in ("router_ready_ms", "host_ms", "join_ms")]
    per = cpu / np.maximum(0.1, cold.mean(0))
    host = cold * per
    lo, hi = np.zeros(40), host.max(0)+join
    for _ in range(28):
        mid = (lo+hi)/2
        low = np.maximum(0, mid-host).mean(0) < join
        lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
    return dense, per, hi


def delta(cold, hits, k, model, micro, cost, pressure):
    """Added us/layer. Pressure is a sensitivity parameter, not fitted.

    A fraction of speculative read time displaces concurrent work. Charge
    its spill before CPU experts, overlap the rest with the router, retain
    the GPU join floor, and charge observation after both branches.
    """
    if not 0 <= pressure <= 1 or (hits < 0).any() or (hits > k).any():
        raise ValueError("invalid pressure or hit count")
    dense, per, gpu = (x[:, None] for x in model)
    cpu = cold[..., None]*per
    pred, update = cost
    extra = np.maximum(0, pred + micro["read"]*(1-pressure) - dense)
    warmed = np.maximum(0, cpu+max(0, micro["wrong"])-micro["hit"]*hits)
    return (np.maximum(gpu, extra+warmed)-np.maximum(cpu, gpu)
            + update + pressure*micro["read"])


def score(folder, row, hot, k, original):
    name = row["name"]
    n = row["frames"]
    x = np.fromfile(folder/(name+".ids"), np.uint8).reshape(n, 40, 8)
    if not np.array_equal(x, original):
        raise ValueError("wrong route trace")
    raw = np.fromfile(folder/(name+".picks"), np.uint8).reshape(n, 40, 30)
    p = raw[:, :, :24].reshape(n, 40, 6, 4)[..., :k]
    if hot[LAYERS[:, None, None], p].any() or (np.diff(np.sort(p), axis=-1) == 0).any():
        raise ValueError("resident or duplicate guess")
    if (raw[:, :, -1] >= 5).any() or not np.array_equal(
            p[:, :, 5], p[np.arange(n)[:, None], LAYERS, raw[:, :, -1]]):
        raise ValueError("selector mismatch")
    hits = (x[:, :, None, None, :] == p[..., None]).any(-1).sum(-1)
    return hits, p


def evaluate(data, runs, micro_dir, out):
    out.mkdir(exist_ok=False)
    manifest = json.loads((data/"manifest.json").read_text())
    output = []
    for slots in (11, 36):
        hot = np.fromfile(data/f"corpus{slots}.hot", np.uint8).reshape(40, 256)
        model = baseline(micro_dir/f"diagnostic{slots}", data, hot, manifest)
        np.savez(out/f"model{slots}.npz", ready=model[0], per_cold=model[1], floor=model[2])
        for k in (1, 2, 4):
            micro = calibrate(micro_dir/f"warm{slots}.csv", k)
            path = runs/f"p{slots}-k{k}-0"
            cost = overhead(path/"time.csv")
            print(slots, k, micro, "us", cost.round(2).tolist(), flush=True)
            for row in manifest:
                if row["split"] == "train":
                    continue
                name = row["name"]
                x = np.fromfile(data/(name+".bin"), np.uint8).reshape(-1, 40, 8)
                cold = 8-hot[LAYERS[:, None], x].sum(-1, dtype=int)
                random = cold/(256-hot.sum(1))
                upper = np.minimum(k, cold)
                hist = np.array([np.bincount(layer.ravel(), minlength=256)
                                 for layer in x.transpose(1, 0, 2)])
                hist[hot != 0] = 0
                best_static = np.sort(hist)[:, -k:].sum()/(40*k*len(x))
                totals = {}
                for seed in (0, 1, 2, 3, 4, 1001, 1002, 1003, 1004):
                    folder = runs/f"p{slots}-k{k}-{seed}"
                    if (folder/"done").read_text().strip() != "ok":
                        raise ValueError("unfinished replay")
                    shuffled = np.fromfile(folder/(name+".ids"), np.uint8).reshape(x.shape)
                    if seed:
                        width = 320 if seed < 1000 else 8
                        for a, b in zip(x.reshape(len(x), -1, width).transpose(1, 0, 2),
                                        shuffled.reshape(len(x), -1, width).transpose(1, 0, 2)):
                            if sorted(map(bytes, a)) != sorted(map(bytes, b)):
                                raise ValueError("permutation changed Top-8 groups")
                    h, picks = score(folder, row, hot, k, shuffled if seed else x)
                    totals[seed] = h.sum((0, 1))
                    if seed == 0:
                        hits = h
                        # Expected P@k under a uniform permutation of the
                        # exact predicted sets within this request and layer.
                        # Preserves even test-specific selection frequencies.
                        matched = hist[LAYERS[:, None, None], picks].mean((0, 1, 3))/len(x)
                    elif totals[seed][0] != totals[0][0]:
                        raise ValueError("static changed on shuffle")
                if (hits > cold[..., None]).any():
                    raise ValueError("overcounted nonresident candidates")
                traces = dict(cold=cold, hits=hits)
                for pressure in (0, 10, 25):
                    traces[f"delta{pressure}"] = delta(cold, hits, k, model, micro,
                                                       cost, pressure/100).astype(np.float32)
                np.savez_compressed(out/f"{name}-{slots}-{k}.npz", **traces)
                for j, method in enumerate(METHODS):
                    guesses = 40*k*len(x)
                    record = dict(name=name, split=row["split"], slots=slots, k=k, method=method,
                                  frames=len(x), guesses=guesses, hits=int(totals[0][j]),
                                  precision=totals[0][j]/guesses, cold=int(cold.sum()),
                                  random=random.mean(), best_static=best_static, matched=matched[j],
                                  oracle=upper.sum()/guesses, predict_us=cost[0, j],
                                  update_us=cost[1, j], read_us=micro["read"],
                                  wrong_us=micro["wrong"], hit_us=micro["hit"],
                                  requested_mib_frame=40*k*MIB,
                                  missed_mib_frame=(guesses-totals[0][j])*MIB/len(x))
                    for key, offset in (("time_shuffle", 0), ("layer_shuffle", 1000)):
                        record[key] = np.mean([totals[i+offset][j] for i in range(1, 5)])/guesses
                    for pressure in (0, 10, 25):
                        a = traces[f"delta{pressure}"][:, :, j]
                        record[f"save{pressure}_ms"] = float(-a.sum(1).mean()/1000)
                    output.append(record)
    with (out/"summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "runs", "micro_dir", "out"):
        p.add_argument(key, type=Path)
    evaluate(**vars(p.parse_args()))

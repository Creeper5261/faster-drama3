"""Reconcile free-running lab requests with independent before-run artifacts."""
import argparse
import json
import re
from pathlib import Path
from statistics import median

import numpy as np

from pair_score import fixed, inspect
from route_cost import METHODS
from stream_metrics import rollup


def opportunity(path, spec, picks, golden, offline, tracing):
    """Rebuild predictions and bound touched cache lines by claimed work."""
    if not re.fullmatch(r"(?:(?:clip|static|empty|half|drain)[1248]|(?:race|bound)[1248][0-3]|scan[0-3])", spec):
        raise ValueError("invalid interruptible policy")
    n = len(golden)
    if offline.shape != (n, 30):
        raise ValueError("invalid offline length")
    shifted = spec.startswith(("scan", "race", "bound"))
    frame = np.arange(n)//40
    arm = (frame*(frame+1)//2+int(spec[-1])) % 4
    race = spec.startswith("race")
    bound = spec.startswith("bound")
    lanes = 1 << arm if spec.startswith("scan") else np.full(n, int(spec[-2 if shifted else -1]))
    if bound:
        lanes[arm == 0] = 0
    if race:
        lanes[arm < 2] = 0
    expected = offline[:, 16:20].copy()
    if spec.startswith("static"):
        expected = offline[:, :4]
    elif race:
        expected[arm == 2] = offline[arm == 2, :4]
    if not np.array_equal(picks, expected):
        raise ValueError("unexpected candidate order")
    tx = np.fromfile(path/"traffic.u16", "<u2").reshape(-1, 6).astype(int)
    if tx.shape != (n, 6) or not np.array_equal(tx[:, 4], lanes):
        raise ValueError("invalid lane count")
    touched, dropped = tx[:, :4], tx[:, 5]
    # 2 x 512 x 8 Q4_K blocks of 144 bytes, one stripe covers 4096 bytes.
    full = 288
    # Each lane has to finish its share of rank i before it may
    # touch rank i+1. A global nonincreasing count is insufficient.
    share = full//np.maximum(1, lanes)
    cap = share*(lanes-dropped)
    if race:
        cap[arm == 1] = full
        if not (touched[arm == 1] == full).all():
            raise ValueError("incomplete unbounded control")
    if spec.startswith("empty"):
        cap[:] = 0
    drain = (bound & (arm == 1)) | spec.startswith("drain")
    half = (bound & (arm == 2)) | spec.startswith("half")
    if np.any(touched[drain] != full) or np.any(touched[half, 2:] != 0):
        raise ValueError("drain or half budget violated")
    if (np.any(dropped > lanes) or np.any(touched > cap[:, None])
            or np.any(touched[:, 1:] > (touched[:, :-1]//share[:, None])*share[:, None])):
        raise ValueError("impossible stripe counts")
    if shifted and not tracing:
        raise ValueError("missing arm diagnostics")
    if tracing:
        windows = np.fromfile(path/"windows.f64", "<f8").reshape(-1, 2)
        if windows.shape != (n, 2) or not np.isfinite(windows).all() or np.any(windows < 0):
            raise ValueError("invalid cancellation timing")
        if shifted:
            detail = np.fromfile(path/"counters.f64", "<f8").reshape(-1, 8)
            if (not np.isfinite(detail).all() or not np.array_equal(detail[:, 0], arm)
                    or not np.array_equal(detail[:, 1], windows[:, 1])
                    or not np.array_equal(detail[:, 7], offline[:, 28])):
                raise ValueError("treatment, support or timer changed")
    correct = (picks[:, :, None] == golden[:, None, :]).any(2)
    active = touched > 0
    extra = dict(stripes=int(touched.sum()), hit_stripes=int(touched[correct].sum()),
                 withdrawn=int(dropped.sum()), lanes=int(lanes.sum()))
    return int(correct.sum()), int(active.sum()), int(correct[active].sum()), extra


def verify(path, row, data, runs, reference, tracing):
    spec, budget, enabled, setup = (path/"policy.tsv").read_text().split()
    k = int(budget)
    should_read = spec != "off" and not spec.startswith(("dry-", "empty"))
    if enabled not in ("0", "1") or bool(int(enabled)) != should_read:
        raise ValueError("incorrect read switch")
    group, index = row["name"].rsplit("-", 1)
    original = reference/group/f"r0-q{index}-p-1"
    timing, result, _ = inspect(path, int(index), -1, 0, tracing)
    if (fixed(original/"frames.fixed") != result[:4] or result[-1] != (original/"audio.pcm").read_bytes()
            or timing["end"] != "eos" or row["pcm"] != timing["pcm_sha256"]):
        raise ValueError(f"request, codes, EOS or PCM changed: {path}")
    actual = np.fromfile(path/"rows.bin", np.uint8).reshape(-1, 12)
    golden = np.fromfile(data/(row["name"]+".bin"), np.uint8).reshape(-1, 8)
    if not np.array_equal(golden, actual[:, :8]) or len(actual) != 40*row["frames"]:
        raise ValueError("actual router changed")
    hits, read_count, read_hits = 0, 0, 0
    extra = {}
    if spec.startswith(("clip", "static", "empty", "scan", "race", "drain", "half", "bound")):
        if k != 4:
            raise ValueError("invalid read budget")
        head = runs/f"p{timing['slots']}-k4-0"
        offline = np.fromfile(head/(row["name"]+".picks"), np.uint8).reshape(-1, 30)
        hits, read_count, read_hits, extra = opportunity(
            path, spec, actual[:, 8:], golden, offline, tracing)
    elif spec.startswith("cross"):
        if not tracing or k != 4 or spec not in ("cross0", "cross1", "cross2", "cross3"):
            raise ValueError("invalid crossover")
        head = runs/f"p{timing['slots']}-k4-0"
        offline = np.fromfile(head/(row["name"]+".picks"), np.uint8).reshape(-1, 30)
        expected = offline[:, 16:20].copy()
        detail = np.fromfile(path/"counters.f64", "<f8").reshape(-1, 8)
        f = np.arange(len(golden))//40
        arm = (f*(f+1)//2+int(spec[-1])) % 4
        if not np.array_equal(arm, detail[:, 0]) or not np.isfinite(detail).all():
            raise ValueError("wrong frame treatment")
        static = (arm == 1) | ((arm == 2) & (f < 17))
        late = (arm == 2) & (f >= 17)
        expected[static] = offline[static, :4]
        expected[late] = offline[np.flatnonzero(late)-17*40, 16:20]
        if not np.array_equal(actual[:, 8:], expected) or not np.array_equal(detail[:, 7], offline[:, 28]):
            raise ValueError("counterfactual guesses or support changed")
        correct = (expected[:, :, None] == golden[:, None, :]).any(2)
        hits = int(correct.sum())
        read_count = k*int((arm != 0).sum())
        read_hits = int(correct[arm != 0].sum())
    elif k:
        method = spec.removeprefix("dry-")
        if method[-1] != str(k) or k not in (1, 2, 4):
            raise ValueError("bad budget")
        col = METHODS.index(method[:-1])*4
        head = runs/f"p{timing['slots']}-k{k}-0"
        expected = np.fromfile(head/(row["name"]+".picks"), np.uint8).reshape(-1, 30)
        picks = actual[:, 8:8+k]
        if not np.array_equal(picks, expected[:, col:col+k]):
            raise ValueError(f"runtime picks changed: {path}")
        hits = int((picks[:, :, None] == golden[:, None, :]).any(2).sum())
        if int(enabled):
            read_count, read_hits = k*len(actual), hits
    elif spec != "off" or actual[:, 8:].any():
        raise ValueError("invalid negative control")
    return dict(**timing, source=row["name"], policy=spec, setup_ms=float(setup),
                read=bool(int(enabled)), route_hits=hits, predictions=k*len(actual),
                reads=read_count, read_hits=read_hits, **extra)


def score(root, data, runs, reference, inputs, policies, rounds):
    if (root/"done").read_text().strip() != "ok":
        raise ValueError("missing completion sentinel")
    records = {x["name"]: x for x in json.loads((data/"manifest.json").read_text())}
    if rounds < 0 or not inputs or not policies:
        raise ValueError("invalid experiment")
    if any(records[i]["split"] == "train" for i in inputs):
        raise ValueError("training prompt in measured set")
    if len(set(inputs)) != len(inputs) or len(set(policies)) != len(policies):
        raise ValueError("duplicate request or policy")
    warm = verify(root/"warm", records["corpus-0"], data, runs, reference, False)
    if warm["policy"] != "off":
        raise ValueError("incorrect warm-up")
    results = []
    for r in range(max(1, rounds)):
        for q, name in enumerate(inputs):
            for m in policies:
                trial = root/f"r{r}-q{q}-{m}"
                v = verify(trial, records[name], data, runs, reference, not rounds)
                if v["policy"] != m or v["slots"] != warm["slots"]:
                    raise ValueError("wrong policy or slot count")
                results.append(dict(**v, repeat=r))
    if {x["name"] for x in results} != {p.name for p in root.glob("r*-q*-*")}:
        raise ValueError("unexpected measurements")
    summary = {}
    for m in policies:
        rows = [r for r in results if r["policy"] == m]
        summary[m] = dict(**rollup(rows), frames=sum(r["frames"] for r in rows),
                          setup_ms=median(r["setup_ms"] for r in rows),
                          reads=sum(r["reads"] for r in rows),
                          read_hits=sum(r["read_hits"] for r in rows),
                          hits=sum(r["route_hits"] for r in rows),
                          predictions=sum(r["predictions"] for r in rows))
    return dict(timed=bool(rounds), warm=warm, requests=results, summary=summary)


def crossover(root, source, q, prefix="cross"):
    """Compare the same decode position under all four treatments.

    Time counters are cumulative per layer. Difference across frames before
    grouping. Only the lagged experiment needs a 17-frame lead-in.
    """
    # ready includes graph launch, lookup, reads and uncovered event wait.
    # moe includes host, exposed join, merge and predictor update.
    shape = (-1, 40)
    start = 17 if prefix == "cross" else 0
    timer = "read" if prefix == "cross" else "retire"
    columns = ("precision", timer, "ready", "top8", "moe", "host", "join", "layer")
    names = ("dry", "static", "lagged", "markov")
    if prefix == "scan":
        names = ("one", "two", "four", "eight")
    elif prefix.startswith("race"):
        names = ("dry", "full", "static", "clip")
    elif prefix.startswith("bound"):
        names = ("dry", "drain", "half", "clip")
    stack, assigned = [], []
    for j in range(4):
        folder = root/f"r0-q{q}-{prefix}{j}"
        x = np.fromfile(folder/"counters.f64", "<f8").reshape(*shape, 8)
        p = np.fromfile(folder/"rows.bin", np.uint8).reshape(*shape, 12)
        matched = (p[:, :, 8:, None] == p[:, :, None, :8]).any(-1).mean(-1)
        times = np.diff(x[:, :, 2:7], axis=0, prepend=np.zeros((1, 40, 5)))*1000
        if np.min(times) < -1e-5 or len(times) <= start:
            raise ValueError("invalid cumulative layer timing")
        values = np.concatenate([matched[..., None], x[:, :, 1:2], times,
                                 times[:, :, :3].sum(-1, keepdims=True)], axis=-1)
        stack.append(values[start:])
        assigned.append(x[start:, :, 0])
    a = np.array(assigned)
    if not (np.sort(a, axis=0) == np.arange(4)[:, None, None]).all():
        raise ValueError("missing arm")
    history = a[:, :, 0].astype(int)
    transitions = np.bincount((4*history[:, :-1]+history[:, 1:]).ravel(), minlength=16)
    if np.ptp(transitions) > 1:
        raise ValueError("unbalanced preceding treatment")
    ordered = np.take_along_axis(np.array(stack), np.argsort(a, axis=0)[..., None], axis=0)
    return dict(source=source, frames=len(ordered[0]), transitions=transitions.reshape(4, 4).tolist(), arms={
        method: {k: float(arr[:, :, j].mean()) for j, k in enumerate(columns)}
        for method, arr in zip(names, ordered)
    }, frame_ms={method: list(arr[:, :, -1].sum(1)/1000) for method, arr in zip(names, ordered)})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "data", "runs", "reference"):
        p.add_argument(key, type=Path)
    p.add_argument("rounds", type=int)
    p.add_argument("policies", type=lambda v: v.split(","))
    p.add_argument("inputs", nargs="+")
    args = p.parse_args()
    result = score(**vars(args))
    if any(name.startswith(("cross", "scan", "race", "bound")) for name in args.policies):
        prefix = args.policies[0][:-1]
        if set(args.policies) != {prefix+str(i) for i in range(4)}:
            raise ValueError("incomplete crossover")
        result["crossover"] = [crossover(args.root, source, i, prefix)
                               for i, source in enumerate(args.inputs)]
    print(json.dumps(result, indent=2))

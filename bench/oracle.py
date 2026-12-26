"""Compare conditional steady-state ceilings with fixed-route schedule proposals.

Run with numpy and scipy. Supply --fit and --check warm traces, then --target
warm traces from one capacity with their original calibration --plan trace.
No cold start, prompt, new activations, expert predictions or retokenization.
"""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np

from oracle_model import envelope, fit, memory
from oracle_schedule import placement, replay
from oracle_trace import EXPERT, load
from stream_metrics import MS


def save(path, obj):
    path.write_text(json.dumps(obj, default=lambda x: x.tolist(), allow_nan=False,
                               ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def info(t):
    return dict(trace=t.name, hash=t.digest, prompt=t.prompt, rows=t.rows, ms=t.steady_ms,
                hits=int(t.hits.sum()), resident=int(t.resident.sum()),
                c01_mean=float(t.c01.mean()), tail_wait=float(t.waits.mean()))


def validate(model, fit_prompts, traces, work):
    rows = []
    for t in traces:
        pred = replay(t, model, [(0, t.resident)], **work)
        rows.append(dict(**info(t), unseen=t.prompt not in fit_prompts, predicted=pred["ms"],
                         residual_ms=pred["ms"]-t.steady_ms, ape=abs(pred["ms"]/t.steady_ms-1)))
    held = [r for r in rows if r["unseen"]]
    if not held:
        raise ValueError("include a prompt absent from all fitting traces")
    return dict(rows=rows, unseen_prompts=len({r["prompt"] for r in held}),
                underestimates=sum(r["residual_ms"] < 0 for r in held), held_count=len(held),
                mae_ms=float(np.mean([abs(r["residual_ms"]) for r in held])),
                mape=float(np.mean([r["ape"] for r in held])), worst_ape=max(r["ape"] for r in held))


def schedules(t, model, work, directory, price):
    configs = [("current", 0, "runtime", 0), ("same_layout", 0, "binary", 0),
               ("frequency", -1, "runtime", 0), ("static", t.rows, "binary", 0)]
    for w in (8, 16, 32, 64):
        if w < t.rows:
            configs.extend((f"w{w}_fee{fee}", w, "binary", fee) for fee in (0., .25, 1.))
    rows = {}
    for name, window, policy, fee in configs:
        layouts = placement(t, model, policy, window, fee)
        # The first layout is optimistic. Also report the time to change
        # to it from the measured warm layout, without free setup overlap.
        trials = [("", False, False)]
        if name != "current":
            trials.append(("_slack", False, True))
        if len(layouts) > 1:
            trials.append(("_overlap", True, True))
        for suffix, prefetch, spread in trials:
            tag = name+suffix
            res = replay(t, model, layouts, policy=policy, spread=spread,
                         prefetch=prefetch, details=True, **work)
            save(directory / (tag+".json"), res)
            rows[tag] = {k: v for k, v in res.items() if k not in ("layouts", "events", "ledger")}
    # The relaxed shadow price can make zero and five hits equally
    # attractive. Sweep discounts and let a layer buy several slots at
    # once. No post-hoc changes to the service ledger.
    for mode, width in (("static", t.rows), ("dynamic", 32)):
        for scale in (0., .5, .75, .95, 1.):
            name = f"group_{mode}_{scale}"
            layouts = placement(t, model, "binary", width, .25, price*scale, grouped=True)
            res = replay(t, model, layouts, policy="binary", price=price*scale,
                         prefetch=True, spread=True, details=True, **work)
            save(directory / (name+".json"), res)
            rows[name] = {k: v for k, v in res.items() if k not in ("layouts", "events", "ledger")}
    # Host prior microbench, counterfactual only. Warm passes saved
    # 1.62 / 1.78 ms on ~3.89 prefetched gate/up pairs per layer.
    early = replace(model, prior_ms=.0109)
    for name, w in (("cpu_only", 0), ("cpu_prior", 0), ("prior_static", t.rows), ("prior_dynamic", 32)):
        policy = "runtime" if name == "cpu_only" else "binary"
        layouts = placement(t, early, policy, w, .25)
        res = replay(t, early, layouts, policy=policy, prefetch=True, spread=policy == "binary",
                     details=True, **work)
        save(directory / (name+".json"), res)
        rows[name] = {k: v for k, v in res.items() if k not in ("layouts", "events", "ledger")}
    return rows


def run(args):
    training, checks, targets = [[load(p) for p in paths] for paths in (args.fit, args.check, args.target)]
    hold = {t.prompt for t in training}
    if {t.digest for t in training} & {t.digest for t in checks+targets}:
        raise ValueError("calibration trace reused")
    if len({t.name for t in targets}) != len(targets):
        raise ValueError("target names must be unique")
    if not all(np.array_equal(t.resident, targets[0].resident) for t in targets):
        raise ValueError("targets must share a frozen placement")
    model = fit(training)
    capacity = int(targets[0].resident.sum())
    mem = memory(args.plan, args.budget, capacity)
    if any(t.positions > mem["positions"] for t in targets):
        raise ValueError("target prompt and limit exceed plan capacity")
    full = min(40*256, capacity + mem["spare_bytes"]//EXPERT)
    # Fractions represent effective serialized device service, not the
    # wall time of an overlapped CUDA call. Always report the sweep.
    work = dict(tail_ratio=args.tail, dac_ratio=args.dac)
    report = dict(memory=mem, calibration=[info(t) for t in training], model=asdict(model),
                  work=work, validation=validate(model, hold, checks+targets, work), targets=[])
    args.out.mkdir(parents=True, exist_ok=False)
    for i, t in enumerate(targets):
        sub = args.out / f"t{i}"
        sub.mkdir()
        aux = model.tail*args.tail + model.dac[8]*args.dac/8
        bounds = {
            "static": envelope(model, t.routes, capacity, static=True),
            "ideal": envelope(model, t.routes, capacity),
            "full_pool": envelope(model, t.routes, full),
            "cpu_prior": envelope(replace(model, prior_ms=.0109), t.routes, full),
            "no_handoff": envelope(replace(model, dense=model.dense-.025, prior_ms=.0109),
                                   t.routes, full),
            "cpu_prior_shared": envelope(replace(model, prior_ms=.0109), t.routes, full, auxiliary_ms=aux),
            "shared": envelope(model, t.routes, capacity, auxiliary_ms=aux),
            "shared_static": envelope(model, t.routes, capacity, static=True, auxiliary_ms=aux),
        }
        results = schedules(t, model, work, sub, bounds["shared"]["gpu_price"])
        # Report the cost of losing GPU overlap, without fitting to the
        # measured PCM wall. The no-overlap row serializes entire jobs.
        fragments = {}
        for label, quantum in (("fluid", 0.), ("50us", .05), ("100us", .1), ("serial", 10.)):
            fragments[label] = {}
            fractions = work if label != "serial" else dict(tail_ratio=1., dac_ratio=1.)
            for tag, c in (("current", model), ("cpu_only", replace(model, prior_ms=.0109))):
                fragments[label][tag] = replay(t, c, [(0, t.resident)], quantum_ms=quantum, **fractions)["ms"]
        sensitivity = []
        # Stress the fitted barriers and bandwidth prices. No selection of
        # a favorable scenario after seeing the target.
        for rate in (.85, 1., 1.15):
            variant = replace(model, cpu=model.cpu*rate, gpu_scale=rate, gpu_fixed=model.gpu_fixed*rate,
                              copy_gbs=model.copy_gbs/rate, ddr_gbs=model.ddr_gbs/rate)
            for share in (0., .5, 1., 1.35):
                b = envelope(variant, t.routes, capacity, auxiliary_ms=share*aux)
                sensitivity.append(dict(cost_factor=rate, aux_ms=share*aux, ceiling=b["x_ceiling"]))
        save(sub/"bounds.json", bounds)
        report["targets"].append(dict(**info(t), unseen=t.prompt not in hold, schedules=results,
                                      sensitivity=sensitivity, fragments=fragments,
                                      ceiling={k: v["x_ceiling"] for k, v in bounds.items()}))
        save(args.out/"report.json", report)
        print(t.name, "actual", round(t.steady_ms, 3), "replay", round(results["current"]["ms"], 3),
              "ideal x", round(bounds["ideal"]["x_ceiling"], 3),
              "shared x", round(bounds["shared"]["x_ceiling"], 3), flush=True)
    # Choose one policy across requests, and distinguish the best per
    # utterance (an additional degree of clairvoyance).
    weights = [t.rows-1 for t in targets]
    def mean(values):
        return float(np.average(values, weights=weights))
    cases = report["targets"]
    pooled = {}
    common = set.intersection(*(set(t["schedules"]) for t in cases))
    for tag in sorted(common):
        rows = [t["schedules"][tag] for t in cases]
        r = {k: mean([v[k] for v in rows]) for k in ("ms", "amortized_ms", "hit_rate",
             "tail_block_ms_frame", "dac_block_ms_frame", "copy_ms_frame", "backbone_ms_frame")}
        r["speed"] = MS/r["ms"]
        pooled[tag] = r
    report.update(pooled=pooled, measured_ms=mean([t.steady_ms for t in targets]),
                  best_by_request_ms=mean([min(s["ms"] for s in t["schedules"].values()) for t in cases]))
    save(args.out/"report.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fit", "check", "target"):
        parser.add_argument("--"+name, nargs="+", required=True, type=Path)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--budget", type=int, default=4096)
    parser.add_argument("--tail", type=float, default=.70)
    parser.add_argument("--dac", type=float, default=.65)
    run(parser.parse_args())

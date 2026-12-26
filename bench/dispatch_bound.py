"""Clairvoyant dispatch with immutable placement and original 40x8 route traces.

Example: python bench/dispatch_bound.py --fit ... --target ... --out DIR
Tight in the fractional resource model only. No weight loads or new IDs.
"""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from oracle import info, save
from oracle_model import READ, SAVE, fit
from oracle_schedule import replay
from oracle_trace import K, LAYERS, load
from stream_metrics import MS


def bound(cost, hits, auxiliary, flexible, prefetch=False):
    """Minimize max(serial chain, GPU service) across all observed layer visits.

    Aggregate by (layer, resident hits); each visit with h hits permits
    g=0..h on GPU. Mixing choices across visits relaxes integrality and
    placement in time. Simultaneous CPU/GPU service uses the same g.
    """
    if hits.ndim != 2 or hits.shape[1] != LAYERS or not len(hits) or np.any((hits < 0) | (hits > K)):
        raise ValueError("invalid resident counts")
    groups, visits = np.unique((hits+(K+1)*np.arange(LAYERS)).ravel(), return_counts=True)
    layer, cap = np.divmod(groups, K+1)
    rows, g = np.nonzero(np.arange(K+1) <= cap[:, None] if flexible
                         else np.arange(K+1) == cap[:, None])
    if prefetch:
        rows, g = np.tile(rows, 2), np.tile(g, 2)
        read = np.repeat([False, True], len(g)//2)
    else:
        read = g <= 4
    idx = layer[rows]
    base = cost.dense[idx]+cost.overhead-read*SAVE[idx]
    gpu = cost.gpu[g]+read*READ[idx]
    chain = base+np.maximum(gpu, cost.host[g])
    busy = base+gpu
    eq = np.zeros((len(groups), len(g)+1))
    eq[rows, np.arange(len(g))] = 1
    res = linprog(np.r_[np.zeros(len(g)), 1.],
                  A_ub=[np.r_[chain, -1], np.r_[busy, -1]],
                  b_ub=[-cost.c01, -cost.c01-auxiliary], A_eq=eq,
                  b_eq=visits/len(hits), method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    mass = res.x[:-1]
    return dict(ms=res.fun, speed=MS/res.fun, gpu_price=-res.ineqlin.marginals[1],
                shifted_per_frame=float(mass @ (cap[rows]-g)),
                choices=[[int(idx[j]), int(cap[rows[j]]), int(g[j]), int(read[j]), float(mass[j])]
                         for j in np.flatnonzero(mass > 1e-9)])


def analyze(cost, t, tail, dac):
    aux = cost.tail*tail + cost.dac[8]*dac/8
    h = t.hits
    results = {}
    for flex in (False, True):
        for l2 in (False, True):
            key = ("route" if flex else "fixed")+("_l2" if l2 else "")
            results[key] = bound(cost, h, aux, flex, l2)
    # A discrete optimistic controller: at each row the least expensive
    # uniform cap given that row's co-hits and the average residual demand.
    # Score once on actual packet boundaries (no extra GPU or CPU slots).
    choices = np.minimum(h[None, :, :], np.arange(K+1)[:, None, None])
    bases = cost.dense+cost.overhead-(choices <= 4)*SAVE
    gpu = cost.gpu[choices]+(choices <= 4)*READ
    chain = (bases+np.maximum(gpu, cost.host[choices])).sum(axis=2)
    busy = (bases+gpu).sum(axis=2)
    # Prefer an unchanged dispatch on ties.
    caps = K-np.argmax(-np.maximum(chain, busy+aux)[::-1], axis=0)
    finite = {}
    for tag, limits in (("current", None), ("clock", caps), ("five", np.full(t.rows, 5))):
        row = replay(t, cost, [(0, t.resident)], gpu_cap=limits, tail_ratio=tail, dac_ratio=dac)
        finite[tag] = {k: row[k] for k in ("ms", "speed", "buffer_ms", "hit_rate")}
    return dict(bounds=results, packet_replay=finite, cap=caps, resident=h)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("fit", "target"):
        p.add_argument("--"+k, type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    train, targets = [[load(f) for f in fs] for fs in (a.fit, a.target)]
    if {t.digest for t in train} & {t.digest for t in targets}:
        raise ValueError("target trace in calibration")
    c = fit(train)
    a.out.mkdir(exist_ok=False, parents=True)
    report = dict(calibration=[info(t) for t in train], targets=[info(t) for t in targets])
    for name, host, gpu, tail, dac in (("normal", 1., 1., .70, .65),
                                       ("cold_cpu", 1.6, 1., .70, .65),
                                       ("busy_gpu", 1., 1.6, .70, .65),
                                       ("heavy_audio", 1., 1., 1., 1.)):
        model = replace(c, cpu=c.cpu*host, gpu_scale=gpu, gpu_fixed=c.gpu_fixed*gpu)
        results = [analyze(model, t, tail, dac) for t in targets]
        save(a.out/(name+".json"), results)
        summary = {key: float(np.average([r[group][key]["ms"] for r in results],
                                       weights=[t.rows-(group == "packet_replay") for t in targets]))
                   for group in ("bounds", "packet_replay") for key in results[0][group]}
        report[name] = summary
        print(name, {k: round(v, 4) for k, v in summary.items()})
    save(a.out/"index.json", report)


if __name__ == "__main__":
    main()

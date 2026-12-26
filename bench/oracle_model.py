"""Conditional latency bounds. Units are decimal ms, bytes and GB/s.

Keep the current per-layer barrier and kernel costs. Relaxing the cost
assumptions changes the bound. No timing sample is a hardware guarantee.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

from oracle_trace import BANK, EXPERT, K, LAYERS, MIB
from stream_metrics import MS

# Each layer can warm the next projection. Measured full read and savings
# from the two shapes in the L2 benchmark. The last layer has no successor.
READ = np.array([.079 if (i+1)%4 == 3 else .1045 for i in range(LAYERS)])
SAVE = np.array([.0574 if (i+1)%4 == 3 else .0768 for i in range(LAYERS)])
READ[-1] = SAVE[-1] = 0
# 128-thread vectorized Q4_K gated/down pair. Shared work and publication
# are estimated separately; use the sensitivity sweep before comparing.
PAIR = np.interp(np.arange(9), [0, 1, 2, 5, 8], [0, 31.04, 34.33, 71.97, 111.85])/1000


@dataclass
class Cost:
    dense: np.ndarray
    cpu: float
    overhead: float
    c01: float
    tail: float
    dac: np.ndarray
    gpu_fixed: float = .024
    gpu_scale: float = 1.
    copy_gbs: float = 12.70
    ddr_gbs: float = 45.
    vram_gbs: float = 232.
    # Optional two-projection DDR lookahead, before the activation exists.
    prior_ms: float = 0.

    @property
    def prefetched(self):
        return np.minimum(4, K-np.arange(K+1)) if self.prior_ms else np.zeros(K+1)

    @property
    def read_time(self):
        # Per expert from the prior replay, at least its share of DDR.
        return self.prefetched * max(.027, (2/3)*EXPERT/(self.ddr_gbs*1e6))

    @property
    def host(self):
        return self.cpu * (K-np.arange(K+1)) - self.prior_ms*self.prefetched

    @property
    def gpu(self):
        return self.gpu_fixed + self.gpu_scale * PAIR

    @property
    def upload_ms(self):
        return EXPERT/(self.copy_gbs*1e6)

    def table(self, policy, price=0.):
        """Debit next layer's saved read here. Total telescopes within a frame."""
        if policy == "runtime":
            level = np.broadcast_to(np.arange(K+1) <= 4, (LAYERS, K+1))
        else:
            # Relax to fractional L2 traffic up to the end of CPU work, or
            # pick the cheaper of full prefetch and none for a realizable row.
            slack = self.host-self.gpu
            if policy == "fractional":
                level = np.clip(slack / np.maximum(READ[:, None], 1e-9), 0, 1)
            elif policy == "binary":
                exposed = (np.maximum(self.host, self.gpu+READ[:, None])
                           - np.maximum(self.host, self.gpu))
                level = (1-price)*exposed + price*READ[:, None] < SAVE[:, None]
            else:
                raise ValueError(policy)
        work = self.gpu + level*READ[:, None]
        base = self.dense[:, None] + self.overhead - level*SAVE[:, None]
        # Price GPU work that consumes time otherwise usable by C2..9
        # and DAC. Only for choosing placements; replay pays real costs.
        return base + (1-price)*np.maximum(work, self.host) + price*work, level


def fit(traces):
    """Fit only to calibration utterances, independently of target text and clocks."""
    dense, cpu, fixed, c01, serial = [], [], [], [], []
    chunks = {k: [] for k in (1, 2, 4, 8)}
    for r in traces:
        t = r.timing
        cold = r.rows*LAYERS*K - t["hot_hits"].sum()
        cpu.append(t["host_ms"].sum()/cold)
        saved = SAVE * (r.hits <= 4).mean(axis=0)
        dense.append(t["router_ready_ms"]/r.rows + np.roll(saved, 1))
        fixed.append((t["top8_ms"] + t["moe_ms"] - t["host_ms"] - t["join_ms"]).mean()/r.rows)
        c01.append(np.median(r.c01))
        serial.extend(r.serial)
        for n, elapsed in r.dac:
            if n in chunks:
                chunks[n].append(elapsed)
    # DAC wall under contention is a conservative service proxy. Reserve
    # its GPU time explicitly even for packets delivered much later.
    dac = np.interp(np.arange(9), list(chunks), [np.median(v) for v in chunks.values()])
    if not np.isfinite(dac).all():
        raise ValueError("need complete 1,2,4,8-frame DAC measurements")
    return Cost(np.median(dense, axis=0), float(np.median(cpu)), float(np.median(fixed)),
                float(np.median(c01)), float(np.median(serial)-np.median(c01)), dac)


def reuse_limit(routes, capacity):
    """Maximum possible hits without an intervening upload, relaxed.

    A preserved consecutive-use interval consumes distance slot-ticks.
    Take shortest intervals first, ignoring overlaps. At most capacity
    first touches are free. Each additional chain needs a new upload.
    """
    events = routes.reshape(-1, K)
    last = np.full(BANK*LAYERS, -1)
    gaps = []
    for t, ids in enumerate(events):
        prev = last[ids]
        gaps.extend(t-prev[prev >= 0])
        last[ids] = t
    budget = (len(events)-1)*capacity
    count = np.searchsorted(np.cumsum(np.sort(gaps)), budget, side="right")
    return int(min(routes.size, capacity+count))


def envelope(cost, routes, capacity, *, static=False, auxiliary_ms=0.):
    """LP lower bound on elapsed decode time for the specified service model.

    x[layer, h, prefetch] counts layer visits with h GPU hits, q is the number of
    loads, T is total ms. Fractional choices and ideal overlap, unlimited
    free initial choice within capacity. Optional aggregate GPU time for
    residuals and DAC. No first-packet or end-of-sequence transients.
    The two endpoints and host/GPU crossing span the piecewise-linear
    convex hull for every prefetch fraction. Use the same h for both
    CPU and GPU demand. Any real placement is feasible in this relaxation.
    """
    n = len(routes)
    chain, busy = [], []
    for p in (np.zeros((LAYERS, K+1)), cost.table("fractional")[1], np.ones((LAYERS, K+1))):
        base = cost.dense[:, None] + cost.overhead - p*SAVE[:, None]
        work = cost.gpu + p*READ[:, None]
        chain.append(base + np.maximum(work, cost.host))
        busy.append(base + work)
    causal = np.stack(chain, axis=-1).ravel()
    occupied = np.stack(busy, axis=-1).ravel()
    count = len(causal)
    # min T subject to resource and causal lower bounds.
    objective = np.zeros(count+2)
    objective[-1] = 1
    equality = np.zeros((LAYERS, count+2))
    equality[:, :count] = np.repeat(np.eye(LAYERS), 3*(K+1), axis=1)
    h = np.repeat(np.tile(np.arange(K+1), LAYERS), 3)
    if static:
        frequencies = np.bincount(routes.ravel(), minlength=BANK*LAYERS)
        retained = int(np.sort(frequencies)[::-1][:capacity].sum())
    else:
        retained = reuse_limit(routes, capacity)
    # Optimistic VRAM traffic: one read of each compact dense matrix
    # per frame. Ignore KV, DAC, recurrence, publication and writebacks.
    # For C0 use the smallest supported Q8 head. No inter-frame L2
    # retention of these matrices is assumed.
    bb = 2048*(40*(3*512+4096)+30*12352+10*9216)*34//32
    tw = 13*2048*(4096+9216+4096+3*6144)*33//32
    weights = bb + tw + 40*256*2048*2 + 9*4096*2048*2 + 4097*2048*34//32
    stream_ms = weights/(cost.vram_gbs*1e6)
    # DDR demand assumes one cold read per CPU expert and per upload.
    ram = EXPERT/(cost.ddr_gbs*1e6)
    vram = EXPERT/(cost.vram_gbs*1e6)
    constraints = [
        np.r_[causal, 0, -1],
        np.r_[occupied, 0, -1],
        np.r_[h, -1, 0],
        np.r_[0*h, cost.upload_ms, -1],
        np.r_[(K-h)*ram, ram, -1],
        np.r_[vram*h, vram, -1],
    ]
    rhs = [-n*cost.c01, -n*(cost.c01+auxiliary_ms), retained, 0., 0., -n*stream_ms]
    limits = [(0, None)]*count + [(0, 0 if static else None), (0, None)]
    sol = linprog(objective, A_ub=constraints, b_ub=rhs, A_eq=equality,
                  b_eq=np.full(LAYERS, n), bounds=limits, method="highs")
    if not sol.success:
        raise RuntimeError(sol.message)
    ms = float(sol.fun/n)
    # A second relaxation lets router and host handoffs vanish. Only
    # aggregate bandwidth constraints remain. Still conditional on rates.
    traffic = linprog(objective, A_ub=constraints[2:], b_ub=rhs[2:], A_eq=equality,
                      b_eq=np.full(LAYERS, n), bounds=limits, method="highs")
    if not traffic.success:
        raise RuntimeError(traffic.message)
    return dict(stream_bytes=weights, bandwidth_x=MS*n/traffic.fun, ms_floor=ms,
                x_ceiling=MS/ms, gpu_price=-float(sol.ineqlin.marginals[1]), retained_per_frame=retained/n,
                hits_per_frame=float(h @ sol.x[:count]/n), uploads_per_frame=float(sol.x[-2]/n),
                slack=dict(zip(("chain", "engine", "reuse_hits", "h2d", "ddr", "vram"), sol.slack/n)),
                layer_visits=sol.x[:count].reshape(LAYERS, K+1, 3).sum(axis=2).tolist())


def memory(plan_path, budget_mib, slots):
    """Read the measured single-session plan including arena slack and metadata."""
    from oracle_trace import fields
    with plan_path.open() as f:
        plan = fields(f.readline())
        f.readline()
        config = fields(f.readline())
    original = LAYERS*int(config["slots"])
    if not original or int(config["cpu_layers"]) != LAYERS or int(config["compact"]) != 1:
        raise ValueError("need an initial split-engine plan with a nonempty expert cache")
    if slots != original or not 0 < slots <= LAYERS*BANK:
        raise ValueError("invalid expert capacity")
    fixed = int(plan["fixed"]) + int(plan["bank"]) - original*EXPERT
    total = fixed + slots*EXPERT
    limit = min(budget_mib*MIB, int(plan["available"])-384*MIB)
    if total > limit:
        raise ValueError("expert cache exceeds requested budget")
    return dict(positions=int(plan["positions"]), fixed_bytes=fixed, budget_mib=budget_mib,
                total_mib=total/MIB, slots=slots, spare_bytes=limit-total)

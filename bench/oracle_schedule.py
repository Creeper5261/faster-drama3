"""Offline proposals and a serialized resource ledger for one warm utterance."""
import numpy as np

from oracle_model import READ, SAVE
from oracle_trace import BANK, EXPERT, K, LAYERS
from stream_metrics import FRAME, MS, measure


def select(routes, table, slots, previous=None, fee=0.):
    """Greedy marginal critical-path savings, recomputed for co-routed IDs.

    A score is total ms saved by a slot, not the number of GPU hits.
    Unhelpful slots can be left idle. An existing ID incurs no transfer.
    """
    ids = routes.reshape(-1, K)
    layers = np.arange(len(ids)) % LAYERS
    margins = -np.diff(table, axis=1)
    gains = np.bincount(ids.ravel(), np.repeat(margins[layers, 0], K),
                        minlength=LAYERS*BANK)
    if previous is not None:
        gains[~previous] -= fee
    selected = np.zeros_like(gains, dtype=bool)
    order = np.argsort(ids.ravel(), kind="stable") // K
    offsets = np.r_[0, np.bincount(ids.ravel(), minlength=len(gains)).cumsum()]
    counts = np.zeros(len(ids), dtype=int)
    for _ in range(slots):
        expert = gains.argmax()
        if gains[expert] <= 1e-10:
            break
        selected[expert] = True
        gains[expert] = -np.inf
        rows = order[offsets[expert]:offsets[expert+1]]
        layer, h = layers[rows], counts[rows]
        delta = margins[layer, np.minimum(h+1, K-1)] - margins[layer, h]
        np.add.at(gains, ids[rows], delta[:, None])
        counts[rows] += 1
    return selected


def groups(routes, table, slots, previous=None, fee=0.):
    """Multiple-choice knapsack over one ranked prefix per layer.

    A single hit can cost more than a miss even when several simultaneous
    hits would be beneficial. Evaluate the actual co-hit cost of every
    prefix before choosing the global split. Exact only in this family.
    """
    cap = min(slots, BANK)
    ids = routes.transpose(1, 0, 2).reshape(LAYERS, -1)
    freq = np.bincount(ids.ravel(), minlength=LAYERS*BANK).reshape(LAYERS, BANK)
    ranked = np.argsort(-freq, kind="stable")+BANK*np.arange(LAYERS)[:, None]
    rank = np.empty(LAYERS*BANK, dtype=int)
    rank[ranked] = np.arange(BANK)
    # The j-th smallest rank of a visit determines exactly when adding
    # a slot increases its hit count from j to j+1.
    crossing = np.sort(rank[routes], axis=-1)
    marginal = -np.diff(table, axis=1)
    gains = np.zeros((LAYERS, BANK))
    np.add.at(gains, (np.arange(LAYERS)[None, :, None], crossing), marginal[None, :, :])
    if previous is not None:
        gains -= ~previous[ranked]*fee
    prefix = np.pad(gains[:, :cap].cumsum(axis=1), ((0, 0), (1, 0)))
    budgets = np.arange(slots+1)
    remainder = budgets[:, None]-np.arange(cap+1)
    dp = np.zeros(slots+1)
    picks = []
    for values in prefix:
        scores = dp[remainder]+values
        scores[remainder < 0] = -np.inf
        k = scores.argmax(axis=1)
        picks.append(k)
        dp = scores[budgets, k]
    layout = np.zeros(LAYERS*BANK, dtype=bool)
    for order, choices in zip(ranked[::-1], reversed(picks)):
        count = choices[slots]
        layout[order[:count]] = True
        slots -= count
    return layout


def placement(r, cost, policy, window=0, fee=0., price=0., grouped=False):
    slots = int(r.resident.sum())
    table, _ = cost.table(policy, price)
    if window == 0:
        return [(0, r.resident.copy())]
    if window == -1:
        freq = np.bincount(r.routes.ravel(), minlength=LAYERS*BANK)
        layout = np.zeros_like(r.resident)
        layout[np.argsort(-freq, kind="stable")[:slots]] = True
        return [(0, layout)]
    result = []
    prev = None
    for start in range(0, r.rows, window):
        selector = groups if grouped else select
        prev = selector(r.routes[start:start+window], table, slots, prev, fee*cost.upload_ms)
        result.append((start, prev))
    return result


def transfers(routes, layouts, capacity, opportunities):
    """Copy into free slots or evict after last use. Never stage a second bank.

    Only C0/C1 windows from row 3 onward can hide H2D. Finish all late
    transfers serially at the boundary. No CPU expert reads during copies.
    """
    copies = [[] for _ in routes]
    hits = np.empty(routes.shape[:2], dtype=int)
    for idx, (begin, layout) in enumerate(layouts):
        if layout.sum() > capacity:
            raise ValueError("cache overflow")
        end = layouts[idx+1][0] if idx+1 < len(layouts) else len(routes)
        hits[begin:end] = layout[routes[begin:end]].sum(axis=2)
        if end == len(routes):
            break
        next_layout = layouts[idx+1][1]
        last = np.full(layout.size, begin-1)
        for row in range(begin, end):
            last[routes[row]] = row
        freed = sorted((int(last[i])+1, int(i)) for i in np.flatnonzero(layout & ~next_layout))
        free = [(begin, -1)]*(capacity-int(layout.sum())) + freed
        incoming = np.flatnonzero(next_layout & ~layout)
        if len(free) < len(incoming):
            raise ValueError("no eviction slot")
        # At the start of a window the previous transition must finish first.
        when = max(3, begin+1)
        for (ready, old), new in zip(free, incoming):
            when = max(ready, when)
            while when < end and len(copies[when]) >= opportunities:
                when += 1
            copies[min(when, end)].append((old, int(new), end))
    # An incoming ID is not visible to the router until its window
    # begins. Extra outgoing IDs may be invalidated at that boundary.
    live = set(np.flatnonzero(layouts[0][1]))
    changes = dict(layouts[1:])
    mask = layouts[0][1]
    for i, row in enumerate(routes):
        for old, new, due in copies[i]:
            if old >= 0:
                live.remove(old)
            if new in live or len(live) >= capacity or due < i:
                raise ValueError("invalid physical slot transition")
            live.add(new)
        if i in changes:
            needed = set(np.flatnonzero(changes[i]))
            if not needed.issubset(live):
                raise ValueError("late upload")
            live = needed
            mask = changes[i]
        # Every hit must have storage, including during an early eviction.
        if not set(row[mask[row]]).issubset(live):
            raise ValueError("in-use eviction")
    return hits, copies


def replay(r, cost, layouts, *, policy="runtime", prefetch=False, spread=False,
           tail_ratio=1., dac_ratio=1., details=False, price=0., quantum_ms=0., gpu_cap=None):
    """Replay single-lane generation, with no knowledge of future activations.

    Each backbone row has 40 serial barriers. CPU gaps supply fractional
    GPU service for the ordered residual chain, then one pending DAC job.
    Gaps are a fluid approximation, not a measured CUDA stream schedule.
    Model C2..9 wall as a separate precedence constraint even if the GPU
    portion is smaller. The PCM callback follows the next native drain.
    """
    if not (0 < tail_ratio <= 1 and 0 < dac_ratio <= 1):
        raise ValueError("bad work fractions")
    opportunities = int(cost.c01/cost.upload_ms) if prefetch else 0
    hits, copies = transfers(r.routes, layouts, int(r.resident.sum()), opportunities)
    if gpu_cap is not None:
        caps = np.asarray(gpu_cap)
        if (caps.shape != (r.rows,) or not np.issubdtype(caps.dtype, np.integer)
                or np.any((caps < 0) | (caps > K))):
            raise ValueError("invalid per-frame GPU cap")
        hits = np.minimum(hits, caps[:, None])
    _, masks = cost.table(policy, price)
    levels = masks[np.arange(LAYERS), hits]
    gpu = cost.gpu[hits] + levels*READ
    host = cost.host[hits]
    gap = np.maximum(0, host-gpu)
    dense = np.broadcast_to(cost.dense, gap.shape).copy()
    dense[:, 1:] -= levels[:, :-1]*SAVE[:-1]
    # May trade a full L2 prefetch for an earlier tail/PCM job. Never
    # count both the saved read and its freed GPU time.
    if spread:
        for i in range(3, r.rows):
            need = cost.tail*tail_ratio + cost.dac[8]*dac_ratio/8 - gap[i].sum()
            if need <= 0:
                continue
            release = np.minimum(READ, np.maximum(0, host[i]-cost.gpu[hits[i]]))*levels[i]
            for j in np.argsort(SAVE[:-1]/np.maximum(release[:-1], 1e-9)):
                if need <= 0 or release[j] <= SAVE[j]:
                    break
                dense[i, j+1] += SAVE[j]
                gpu[i, j] -= READ[j]
                levels[i, j] = 0
                gap[i, j] += release[j]
                need -= release[j]
    # One CPU team. Only gate and up weights are fetched. If fetching
    # overlaps the router deadline, make the host wait before top-8.
    read_wait = np.maximum(0., cost.read_time[hits]-dense)
    layer_ms = dense + read_wait + cost.overhead + np.maximum(host, gpu)
    durations = layer_ms.sum(axis=1)
    if quantum_ms < 0:
        raise ValueError("negative service quantum")
    # Stress fragmentation by discarding any sub-quantum residue.
    if quantum_ms:
        gap = np.floor(gap/quantum_ms)*quantum_ms
    slack = gap.sum(axis=1)
    # Row i follows generation of codes[i]. For i=0..2 this is before
    # C0 of frame i+1, so PCM 0 is already delivered when the span starts.
    clock = 0.
    events = [(FRAME, 0.)]
    ends = np.cumsum([k for k, _ in r.dac])-1
    chunks = {int(i): k for i, (k, _) in zip(ends, r.dac)}
    if chunks.get(0) != 1:
        raise ValueError("expected one-frame first packet")
    pending = None
    copy_ms = blocked = audio_wait = 0.
    total_copies = early = 0
    ledger = []

    def drain(now):
        nonlocal pending, audio_wait
        if pending:
            k, work, deadline = pending
            done = max(now+work, deadline)
            audio_wait += done-now
            events.append((k*FRAME, done))
            pending = None
            return done
        return now

    for i in range(r.rows):
        count = len(copies[i])
        ahead = sum(due > i for _, _, due in copies[i])
        if ahead > opportunities or (ahead and i < 3):
            raise ValueError("transfer outside allowed window")
        total_copies += count
        early += ahead
        # On the GPU, H2D writes still consume bandwidth alongside C0/C1.
        extra = (count-ahead)*cost.upload_ms + ahead*EXPERT/(cost.vram_gbs*1e6)
        copy_ms += extra
        start = clock
        clock += extra
        if i >= 3:
            clock += cost.c01
        b0 = clock
        clock += durations[i]
        if i >= 3:
            tail = max(0., cost.tail-durations[i], cost.tail*tail_ratio-slack[i])
            clock += tail
            blocked += tail
            if pending:
                k, work, deadline = pending
                spare = max(0., slack[i]-cost.tail*tail_ratio)
                pending = k, max(0., work-spare), deadline
        elif i < 2:
            clock += cost.c01 + cost.tail
        # The first two serialized rows produce frames 1 and 2. Row 2
        # supplies the hidden state for C0(3), already charged at row 3.
        emit = i+1 if i < 2 else i if i >= 3 else None
        # Native stream() polls a completed DAC result at each step,
        # including steps which will not themselves end a packet.
        if pending and pending[1] <= 0 and clock >= pending[2]:
            clock = drain(clock)
        if emit in chunks:
            clock = drain(clock)
            k = chunks[emit]
            pending = k, cost.dac[k]*dac_ratio, clock+cost.dac[k]
            if emit <= 5:
                clock = drain(clock)
        if details:
            ledger.append(dict(row=i, start_ms=start, backbone_ms=durations[i], bb_start_ms=b0,
                               gpu_slack_ms=slack[i], finish_ms=clock, changes=copies[i],
                               slack_by_layer=gap[i].tolist(),
                               hits=hits[i].tolist(), l2=levels[i].astype(int).tolist(),
                               host_read_ms=cost.read_time[hits[i]].tolist(), layer_ms=layer_ms[i].tolist()))
    clock = drain(clock)
    if [n for n, _ in r.packets] != [n for n, _ in events]:
        raise ValueError("packet replay mismatch")
    score = measure(r.rows*FRAME, clock, events)
    ms = clock/score["span_frames"]
    setup = int((layouts[0][1] & ~r.resident).sum())
    result = dict(ms=ms, speed=MS/ms, hit_rate=float(hits.mean()/K), transfers=total_copies,
                  preloaded=early, copy_ms_frame=copy_ms/r.rows, extra_initial_loads=setup,
                  initial_ms=setup*cost.upload_ms, amortized_ms=(clock+setup*cost.upload_ms)/(r.rows-1),
                  host_read_wait_ms_frame=float(read_wait.sum()/r.rows),
                  tail_block_ms_frame=blocked/r.rows, dac_block_ms_frame=audio_wait/r.rows,
                  buffer_ms=score["extra_buffer_ms"], stall_200_ms=max(0., score["extra_buffer_ms"]-200),
                  gpu_slack_ms_frame=float(slack.mean()), backbone_ms_frame=float(durations.mean()))
    if details:
        result.update(events=events, ledger=ledger,
                      layouts=[(i, np.flatnonzero(ids).tolist()) for i, ids in layouts])
    return result

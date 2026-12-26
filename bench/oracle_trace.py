"""Validated warm decode traces for the 40-layer split expert engine.

The position after the last emitted frame predicts EOS. It costs a backbone
pass even though there is no PCM for the EOS token. LIMIT has different
accounting, so it is intentionally rejected for latency calibration.
"""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

from stream_metrics import FRAME, measure

LAYERS, BANK, K = 40, 256, 8
EXPERT = 3 * 512 * 8 * 144
MIB = 1 << 20


def fields(line):
    return dict(k.split("=", 1) for k in line.split() if "=" in k)


@dataclass
class Trace:
    name: str
    prompt: str
    digest: str
    routes: np.ndarray  # frame x layer x rank, bank offset included
    resident: np.ndarray
    timing: dict
    c01: np.ndarray
    waits: np.ndarray
    serial: np.ndarray
    dac: list
    packets: list
    first_ms: float
    steady_ms: float
    positions: int

    @property
    def rows(self):
        return len(self.routes)

    @property
    def hits(self):
        return self.resident[self.routes].sum(axis=2)


def load(path: Path):
    return parse(path, path.read_bytes())


def parse(path: Path, data: bytes):
    lines = data.decode().splitlines()
    if not lines or lines[-1] != "finish eos":
        raise ValueError(f"{path}: expected complete EOS trace")
    head = fields(next(s for s in lines if s.startswith("cuda ")))
    schedule = next(s.split() for s in lines if s.startswith("schedule "))
    if (head["cpu_layers"] != "40" or head["compact"] != "1" or
            int(schedule[1]) not in (95, 127) or int(schedule[3]) <= 0):
        raise ValueError(f"{path}: expected warm compact split engine with L2 and pipeline")
    start = int(next(s.split()[1] for s in lines if s.startswith("prefill ")))
    prompt = next(s for s in lines if s.startswith("prompt "))
    if len(prompt.split()) != start + 1:
        raise ValueError(f"{path}: invalid prompt length")
    limit = int(next(s.split()[2] for s in lines if s.startswith("request ")))
    frames = [int(s.split()[1]) for s in lines if s.startswith("frame ")]
    n = len(frames)
    if frames != list(range(n)) or n >= limit:
        raise ValueError(f"{path}: need contiguous frames with room for full pipelining")
    routes = np.full((n, LAYERS, K), -1, dtype=np.int32)
    layout = np.zeros(LAYERS * BANK, dtype=bool)
    timings, experts = {}, set()
    c01, waits, serial, durations, packets = [], [], [], [], []
    for line in lines:
        if line.startswith("route "):
            parts = line.split()
            pos, layer = map(int, parts[1:3])
            row = pos - start
            if row < 0:
                continue
            ids = list(map(int, parts[3::2]))
            if (row >= n or not 0 <= layer < LAYERS or len(parts) != 3 + 2*K
                    or len(set(ids)) != K or min(ids) < 0 or max(ids) >= BANK
                    or routes[row, layer, 0] >= 0):
                raise ValueError(f"{path}: bad route at {pos}, {layer}")
            routes[row, layer] = [layer * BANK + i for i in ids]
        elif line.startswith("expert "):
            v = fields(line)
            layer = int(v["layer"])
            ids = [int(i) for i in v.get("hot_ids", "").split(",") if i]
            if (layer in experts or not 0 <= layer < LAYERS or len(ids) != len(set(ids))
                    or any(not 0 <= i < BANK for i in ids) or len(ids) != int(v.get("slots", 0))):
                raise ValueError(f"{path}: bad layout")
            experts.add(layer)
            for i in ids:
                layout[layer * BANK + i] = True
        elif line.startswith("timing phase=decode "):
            v = fields(line)
            layer = int(v["layer"])
            if layer in timings or int(v["rows"]) != n:
                raise ValueError(f"{path}: inconsistent timing rows")
            timings[layer] = {k: float(t) for k, t in v.items() if k not in ("layer", "phase")}
        elif line.startswith("pipeline "):
            v = fields(line)
            if int(line.split()[1]) != len(c01) + 3:
                raise ValueError(f"{path}: discontinuous pipeline")
            c01.append(float(v["c01_s"])*1000)
            waits.append(float(v["tail_wait_s"])*1000)
        elif line.startswith(("step_s 1 ", "step_s 2 ")):
            serial.append(float(line.split()[3])*1000)
        elif line.startswith("dac_s "):
            durations.append(float(line.split()[1])*1000)
        elif line.startswith("pcm "):
            _, count, t = line.split()
            packets.append((int(count), float(t)*1000))
    if (n < 5 or len(c01) != n-3 or len(serial) != 2 or len(durations) != len(packets)
            or set(timings) != set(range(LAYERS)) or len(experts) != LAYERS
            or layout.sum() != int(head["slots"])*LAYERS or (routes < 0).any()):
        raise ValueError(f"{path}: incomplete warm trace")
    timing = {k: np.array([timings[i][k] for i in range(LAYERS)]) for k in timings[0]}
    values = np.concatenate([*timing.values(), c01, waits, serial, durations])
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError(f"{path}: invalid stage timing")
    if not np.array_equal(layout[routes].sum(axis=(0, 2)), timing["hot_hits"]):
        raise ValueError(f"{path}: placement does not explain measured hits")
    metrics = measure(n*FRAME, packets[-1][1], packets)
    dac = [(p[0]//FRAME, d) for p, d in zip(packets, durations)]
    return Trace(path.parent.name + "/" + path.stem, sha256(prompt.encode()).hexdigest(),
                 sha256(data).hexdigest(), routes, layout, timing, np.array(c01),
                 np.array(waits), np.array(serial), dac, packets, metrics["first_ms"],
                 metrics["span_ms"]/metrics["span_frames"], start+limit)

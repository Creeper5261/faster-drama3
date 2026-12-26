"""Cross-check captured rank decisions against physical placement and actual Top-8.

Pass warm EOS traces from long_context.py together with their sibling JSON
and manifest. No model, third-party library or device is needed.
"""
import argparse
from collections import Counter
import json
from pathlib import Path


def fields(tokens):
    return dict(t.split("=", 1) for t in tokens)


def integers(ids):
    return [] if not ids else list(map(int, ids.split(",")))


def verify_rank(routes, bank, leased, layer, record):
    if len(routes) != 8 or len(set(routes)) != 8 or not all(0 <= e < 256 for e in routes):
        raise ValueError("invalid Top-8")
    cap, threshold = record["cap"], record["threshold"]
    if cap not in (4, 5, 8) or threshold not in (3, 4, 5) or record["audio"] not in (0, 1):
        raise ValueError("invalid dispatch control")
    resident = device = borrowed = 0
    for rank, expert in enumerate(routes):
        bit = 1 << rank
        if 256*layer+expert in leased:
            borrowed |= bit
        elif expert not in bank:
            continue
        resident |= bit
        if device.bit_count() < cap:
            device |= bit
    cold = 8-device.bit_count()
    enabled = layer < 39 and cold >= threshold
    actual = record["resident"], record["gpu"], record["cpu"], record["l2"]
    if actual != (resident, device, 255 ^ device, enabled):
        raise ValueError("resident, CPU/GPU rank ownership or L2 predicate mismatch")
    return Counter(layers=1, gpu=8-cold, cpu=cold, resident=resident.bit_count(),
                   moved=(resident ^ device).bit_count(), leased=(borrowed & device).bit_count(),
                   l2_change=int(layer < 39 and enabled != (cold >= 4)), audio=record["audio"])


def verify(path):
    plan = json.loads((path.parent/"manifest.json").read_text(encoding="utf-8"))["plan"]
    utterance = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if utterance["finish"] != "EOS":
        raise ValueError("need a complete warm utterance")
    first = utterance["prompt"]
    frames = utterance["metrics"]["frames"]
    bank, routes, leases, controls = {}, {}, {}, {}
    for line in path.read_text(encoding="utf-8").splitlines():
        data = line.split()
        if not data:
            continue
        if data[0] == "expert":
            entry = fields(data[1:])
            layer = int(entry["layer"])
            ids = integers(entry["hot_ids"])
            if (len(set(ids)) != int(entry["slots"]) or len(ids) != len(set(ids))
                    or layer in bank or any(not 0 <= e < 256 for e in ids)):
                raise ValueError("invalid permanent placement")
            bank[layer] = set(ids)
        elif data[0] == "kv_lease":
            pos, row = int(data[1]), fields(data[2:])
            keys = integers(row["keys"])
            end = plan["positions"]-432*((len(keys)+22)//23)
            if (len(keys) != int(row["active"]) or len(set(keys)) != len(keys)
                    or end != int(row["next"]) or end <= pos or pos in leases
                    or any(not 0 <= key < 40*256 for key in keys)):
                raise ValueError("invalid attention lease")
            leases[pos] = (end, keys)
        elif data[0] in ("dispatch", "route") and int(data[1]) >= first:
            key = int(data[1]), int(data[2])
            mapping = controls if data[0] == "dispatch" else routes
            if key in mapping:
                raise ValueError("duplicate layer")
            mapping[key] = ({k: int(v) for k, v in fields(data[3:]).items() if not k.endswith("_ms")}
                            if data[0] == "dispatch" else list(map(int, data[3::2])))
    if not frames or first+frames > plan["positions"]:
        raise ValueError("invalid request span")
    if (set(controls) != set(routes) or len(controls) != frames*40 or set(bank) != set(range(40))
            or sum(map(len, bank.values())) != 40*plan["slots"]):
        raise ValueError("incomplete capture")
    if bool(plan["scheduling"] & 4096) != (first in leases):
        raise ValueError("lease setting disagrees with trace")
    end, keys = plan["positions"], []
    result = Counter()
    for pos in range(first, first+frames):
        if pos in leases:
            old = keys
            if pos != first and (not old or end != pos):
                raise ValueError("unexpected lease change")
            end, keys = leases.pop(pos)
            # The lowest active band may hold fewer than 23 experts.
            if pos != first and keys != old[:((len(old)-1)//23)*23]:
                raise ValueError("incorrect retirement order")
            if any(e % 256 in bank[e//256] for e in keys):
                raise ValueError("leased a permanent expert")
        if end <= pos:
            raise ValueError("lease overlaps live history")
        leased = set(keys)
        for layer in range(40):
            key = pos, layer
            if key not in controls:
                raise ValueError("missing layer")
            decision = controls[key]
            if ((not plan["scheduling"] & 1024 and decision["cap"] != 8)
                    or (not plan["scheduling"] & 2048 and decision["threshold"] != 4)):
                raise ValueError("inactive control changed dispatch")
            result.update(verify_rank(routes[key], bank[layer], leased, layer, decision))
    if leases:
        raise ValueError("unused lease update")
    return dict(trace=path.name, frames=frames, **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    for filename in parser.parse_args().paths:
        print(json.dumps(verify(filename)))

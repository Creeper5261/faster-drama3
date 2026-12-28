"""Cross-check http_sweep runs against the uncached, serial SDK run."""
import argparse
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import median

from arrival_schedule import arrivals, flood


def codes(path):
    lines = path.read_text(encoding="utf8").splitlines()
    if not lines or lines[-1] != "finish eos" or any(
            line.startswith("timing phase=decode ") for line in lines):
        raise ValueError(f"Missing EOS or bypassed decode graph: {path}")
    result = []
    for line in lines:
        if line.startswith("frame "):
            fields = line.split()
            if len(fields) != 13 or int(fields[1]) != len(result):
                raise ValueError(f"Malformed frame: {path}")
            result.append(tuple(map(int, fields[2:12])))
    if not result:
        raise ValueError(f"No codes in {path}")
    return result


def client_metrics(rows):
    """Keep rejected and late clients visible even when aggregate throughput rises."""
    clients = {}
    for row in rows:
        user = clients.setdefault(row["user"], dict(offered=0, rejected=0, first=[]))
        user["offered"] += 1
        if row.get("busy"):
            user["rejected"] += 1
        else:
            user["first"].append((row["packets"][0][0]-row["due"])*1000)
    for user in clients.values():
        samples = user.pop("first")
        user.update(mean_ms=round(sum(samples)/len(samples), 1) if samples else None,
                    worst_ms=round(max(samples), 1) if samples else None)
    return clients


def audit(gold, file):
    data = json.loads(file.read_text())
    rows = data["rows"]
    if data["before"]["placement"]["slots"] != 256:
        raise ValueError("Not fully resident")
    if file.stem in ("arrivals", "light", "repeat", "varied", "varied_hot", "flood", "flood_hot"):
        expected = flood() if file.stem.startswith("flood") else arrivals(
            light=file.stem == "light", varied=file.stem.startswith("varied"))
        observed = [(r["offset"], r["user"], r["case"]) for r in rows]
        if observed != expected or len({u for _, u, _ in expected}) != data["clients"]:
            raise ValueError(f"Unexpected arrival schedule: {file}")
        origin = rows[0]["due"] - rows[0]["offset"]
        if any(abs(r["due"] - r["offset"] - origin) > 1e-6 for r in rows):
            raise ValueError(f"Inconsistent clock: {file}")
    first, connect, wait, rates, dispatch, completion = [], [], [], [], [], []
    gaps = frames = rejected = 0
    rejection_ms, admitted_ms = [], []
    for row in rows:
        scheduled = row.get("due", row["start"])
        timeline = [scheduled, row["start"], row["connected"]]
        timeline.extend(t for t, _ in row.get("packets", ()))
        timeline.append(row["end"])
        if not all(map(isfinite, timeline)) or timeline != sorted(timeline):
            raise ValueError(f"Invalid request timing at {file}")
        if row.get("busy"):
            rejected += 1
            rejection_ms.append((row["end"]-scheduled)*1000)
            continue
        key = row["case"]
        if row["pcm"] != (gold/f"{key}.sha").read_text().strip():
            raise ValueError(f"PCM divergence at {file} {key} {row['trace']}")
        ref = codes(gold/f"{key}.trace")
        if row["trace"]:
            if codes(file.parent/row["trace"]) != ref:
                raise ValueError(f"Code divergence at {file} {key}")
            frames += len(ref)
        packets = row["packets"]
        if sum(n for _, n in packets) != 2048*len(ref):
            raise ValueError(f"Length mismatch at {key}")
        first.append((packets[0][0]-row.get("due", row["start"]))*1000)
        connect.append((row["connected"]-row["start"])*1000)
        wait.append(row["wait"]*1000)
        if not isfinite(wait[-1]) or not 0 <= wait[-1] <= first[-1]:
            raise ValueError(f"Invalid queue timing at {file}")
        admitted_ms.append(first[-1]-wait[-1])
        dispatch.append((row["start"]-scheduled)*1000)
        completion.append((row["end"]-scheduled)*1000)
        rates.append(row["seconds"]/(row["end"]-scheduled))
        deadline = packets[0][0]+.2
        missed = False
        for arrival, count in packets:
            missed |= arrival > deadline
            deadline += count/44100
        gaps += missed
    if not first:
        raise ValueError(f"No successful requests at {file}")
    elapsed = max(r["end"] for r in rows)-min(r.get("due", r["start"]) for r in rows)
    def p95(values):
        return round(sorted(values)[ceil(.95*len(values))-1], 1)
    hits = data["after"]["prefix_cache"]["hits"]-data["before"]["prefix_cache"]["hits"]
    # Count the SLO against every scheduled request, including busy responses.
    return dict(run=file.parent.name, phase=file.stem, requests=len(rows), frames=frames,
                speed=round(sum(r.get("seconds", 0) for r in rows)/elapsed, 3),
                first_ms=round(median(first), 1), p95_ms=p95(first), connect95=p95(connect),
                queue95=p95(wait), dispatch95=p95(dispatch), finish95=p95(completion),
                audio_s=round(sum(r.get("seconds", 0) for r in rows), 3),
                first_max_ms=round(max(first), 1), within_300ms=sum(x<=300 for x in first),
                nonqueue95=p95(admitted_ms), reject95=p95(rejection_ms) if rejected else None,
                slowest=round(min(rates), 2), gaps=gaps, hits=hits, rejected=rejected,
                clients=client_metrics(rows) if "user" in rows[0] else {})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gold", type=Path)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    for run in args.runs:
        files = sorted(run.glob("*.json"))
        if not files:
            parser.error(f"No results in {run}")
        for file in files:
            print(json.dumps(audit(args.gold, file)))

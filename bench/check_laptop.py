"""Compare laptop_sweep runs, including reversed-order repeats; fail closed on drift."""
import argparse
import json
from math import ceil
from pathlib import Path
from statistics import median


def summarize(run, known):
    n = run["sessions"]
    if run["batch"] not in (None, "1"):
        raise ValueError("Expected default decode policy")
    plan = run["placement"]
    if (n not in (1, 2) or plan["sessions"] != n or plan["device"] != "cuda"
            or plan["positions"] != 512 or not plan["compact_tower"]
            or plan["vram_mib"] != 4096 or plan["estimated_mib"] > 4096):
        raise ValueError("Unexpected CUDA plan")
    samples = run["samples"]
    idle = [m for t, m in samples if t < run["begin"]]
    if len(idle) < 5:
        raise ValueError("Missing idle GPU samples")
    baseline = median(idle)
    peak = max(m for t, m in samples if t >= run["begin"]) - baseline
    result = {}
    for mode, voices in (("plain", ["default"] * 6), ("icl", ["a"] * 6), ("switch", "abbaab")):
        phase = run["phases"][mode]
        rows = phase["rows"]
        expected = list(enumerate(voices)) * run["inputs"]["repeat"]
        if len(phase["warm"]) != n or not expected or [(r["case"], r["voice"]) for r in rows] != expected:
            raise ValueError(f"Incomplete or reordered {mode} workload")
        for r in rows + phase["warm"]:
            key = r["case"], r["voice"]
            signature = r["pcm"], [size for _, size in r["packets"]]
            if (len(r["pcm"]) != 64 or not r["packets"] or r["finish"] != "EOS" or
                    known.setdefault(key, signature) != signature or
                    sum(signature[1]) / 44100 != r["seconds"]):
                raise ValueError(f"Audio mismatch in {run['build']} {mode} {key}")
        start, end = min(r["start"] for r in rows), max(r["end"] for r in rows)
        first = sorted((r["packets"][0][0] - r["start"]) * 1000 for r in rows)
        active = [m for t, m in samples if start <= t <= end]
        if len(active) < 2 or max(active) <= baseline or first[0] < 0:
            raise ValueError("Invalid timing or missing active GPU samples")
        hits = phase["after"]["hits"] - phase["before"]["hits"]
        if mode != "plain" and hits < len(rows):
            raise ValueError(f"Expected a warm prefix for every request in {mode}")
        result[mode] = dict(rate=sum(r["seconds"] for r in rows) / (end - start),
                            first_ms=median(first), p95_ms=first[ceil(.95 * len(first)) - 1],
                            phase_mib=max(active) - baseline, peak_mib=peak, hits=hits)
    return result


def compare(base, candidate):
    known, groups, failures = {}, [], []
    inputs, seen, plans = None, set(), {}
    trials = []
    for paths in (base, candidate):
        group = {1: [], 2: []}
        builds = set()
        for path in paths:
            if path.resolve() in seen:
                raise ValueError("Duplicate trial")
            seen.add(path.resolve())
            data = json.loads((path / "run.json").read_text(encoding="utf8"))
            builds.add(data["build"])
            data["inputs"]["model"] = data["inputs"]["model"].strip()
            inputs = inputs or data["inputs"]
            if inputs != data["inputs"]:
                raise ValueError("Different model, references or workload")
            plan = tuple(data["placement"][k] for k in ("slots", "scheduling"))
            if plans.setdefault(data["sessions"], plan) != plan:
                failures.append(f"{path.name}: placement changed")
            summary = summarize(data, known)
            group[data["sessions"]].append(summary)
            trials.append(dict(run=path.name, build=data["build"], sessions=data["sessions"],
                               slots=plan[0], scheduling=plan[1], summary=summary))
            if summary["plain"]["peak_mib"] > 4096:
                failures.append(f"{path.name}: GPU delta exceeded 4096 MiB")
        if len(builds) != 1 or not group[1] or len(group[1]) != len(group[2]):
            raise ValueError("Supply both session counts for one build per group")
        groups.append(group)
    if len(base) != len(candidate):
        raise ValueError("Unequal repeat counts")
    report = {}
    for n in (1, 2):
        for mode in ("plain", "icl", "switch"):
            key = f"{n}/{mode}"
            a, b = [{k: median(r[mode][k] for r in g[n]) for k in g[n][0][mode]}
                    for g in groups]
            report[key] = dict(base=a, candidate=b)
            if b["rate"] < .95 * a["rate"]:
                failures.append(f"{key}: throughput down over 5%")
            if b["first_ms"] > a["first_ms"] + max(15, .1 * a["first_ms"]):
                failures.append(f"{key}: median first PCM regressed")
            if b["p95_ms"] > a["p95_ms"] + max(40, .2 * a["p95_ms"]):
                failures.append(f"{key}: first PCM tail regressed")
    return dict(inputs=inputs, trials=trials, metrics=report, failures=failures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", nargs="+", type=Path, required=True)
    parser.add_argument("--candidate", nargs="+", type=Path, required=True)
    report = compare(**vars(parser.parse_args()))
    print(json.dumps(report, indent=2))
    raise SystemExit(bool(report["failures"]))

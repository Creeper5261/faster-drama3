"""Summarize a single stream_sweep JSONL file, aligning by cumulative PCM bytes."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
import sys


def at_boundaries(native, events):
    # A browser read can combine packets or end in the middle of a sample.
    delivered = wanted = 0
    times = []
    it = iter(events)
    for _, size in native:
        wanted += size
        while delivered < wanted:
            stamp, length, *_ = next(it)
            delivered += length
        times.append(stamp)
    return times


def metrics(row):
    start = row["start"]
    native = row["native"]
    t = [x[0] for x in native]
    audio = sum(x[1] for x in native) / 88.2
    last = t
    stages = {}
    for stage in ("send", "receive", "submit"):
        if row[stage]:
            last = at_boundaries(native, row[stage])
        stages[stage] = max(b-a for a, b in zip(t, last)) if row[stage] else 0
    play = row["submit"]
    slack = [(p[3] + p[1]/88200 - q[2])*1000 for p, q in zip(play, play[1:])]
    first = row.get("scheduled", last[0])
    overhead = row["call"] - start + first - t[0]
    return dict(total=row["end"]-start, audio=audio, first=first-start, overhead=overhead,
                interval=max((b-a for a, b in zip(t, t[1:])), default=0),
                ahead=min(slack, default=0), gaps=sum(x < -1e-6 for x in slack), **stages)


def report(rows):
    groups = defaultdict(list)
    rows = iter(rows)
    warm = next(rows)
    if warm["group"] != "warm" or warm["reason"] != "EOS":
        raise ValueError("Expected one warm-up")
    order = []
    for row in rows:
        arm = row["group"]
        order.append(arm)
        if arm not in set("ABCDEFG") or row["sha256"] != warm["sha256"] or row["reason"] != "EOS":
            raise ValueError("Mixed runs or different PCM")
        if arm in "EFG" and (not row["submit"] or not row["scheduled"] or
                             any(x[4] != 1 for x in row["submit"])):
            raise ValueError("Missing playback or altered playback rate")
        if arm == "G" and not any(a <= row["start"] <= b for a,b in row["asr"]):
            raise ValueError("Expected background transcription during click")
        groups[arm].append(metrics(row))
    if set(groups) != set("ABCDEFG") or "".join(order) != warm["order"]:
        raise ValueError("Expected a complete A-G run")
    baseline = groups["A"]
    duration = mean(x["total"] for x in baseline)
    first = mean(x["first"] for x in baseline)
    passed = True
    print("arm n mean_ms speed relative first_ms delta_ms max_overhead max_native_gap "
          "max_send max_receive max_submit min_ahead gaps")
    for group, runs in sorted(groups.items()):
        elapsed = mean(x["total"] for x in runs)
        speed = mean(x["audio"] for x in runs) / elapsed
        ratio = duration / elapsed
        onset = mean(x["first"] for x in runs)
        worst = [max(x[key] for x in runs)
                 for key in ("overhead", "interval", "send", "receive", "submit")]
        gaps = sum(x["gaps"] for x in runs)
        print(group, len(runs), *(round(x, 2) for x in (
            elapsed, speed, ratio*100, onset, onset-first, *worst, min(x["ahead"] for x in runs))), gaps)
        if group in "FG":
            passed &= ratio >= .98 and onset-first <= 50 and worst[0] <= 50 and gaps == 0
    return passed


if __name__ == "__main__":
    with Path(sys.argv[1]).open(encoding="utf8") as f:
        sys.exit(0 if report(map(json.loads, f)) else 1)

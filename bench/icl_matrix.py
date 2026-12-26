"""Shared request schedule and packet-level checks for streaming reference benchmarks.

The caller supplies the engine adapter. Start the per-request clock before
reading the WAV or attaching the prepared codes and stop it after draining
the final PCM. Keep model open, process launch and file output separate.
"""
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median
import argparse
import json
import math

try:
    from .stream_metrics import FRAME, MS, measure, read_events, rollup
except ImportError:
    from stream_metrics import FRAME, MS, measure, read_events, rollup


@dataclass(frozen=True)
class Request:
    phase: str
    text: str
    source: str


def schedule(warmup, targets, reverse=False):
    """A fresh process has one warm-up, one WAV encode and one codes block.

    The unconditioned requests after WAV evict a single-entry prefix cache.
    Keep WAV and codes on the same anchor. Never repeat a target inside the
    codes block, even if an engine caches complete prompts.
    """
    texts = list(targets)
    if len(texts) < 2 or any(not isinstance(t, str) or not t.strip()
                             for t in [warmup, *texts]):
        raise ValueError("need a warmup and at least two nonempty targets")
    if len({t.strip() for t in [warmup, *texts]}) != len(texts) + 1:
        raise ValueError("warmup and targets must be distinct")
    if reverse:
        texts.reverse()
    return [Request("warmup", warmup, "none"),
            Request("plain", texts[0], "none"),
            Request("wav", texts[0], "wav"),
            *(Request("plain", text, "none") for text in texts[1:]),
            Request("codes", texts[0], "codes"),
            *(Request("switch", text, "codes") for text in texts[1:])]


def score(plan, events, frames_limit, *, first_packet=FRAME):
    """Reject incomplete streams. Retain cap hits; never filter by speed."""
    rows = []
    for step, (samples, wall, packets) in zip(plan, events, strict=True):
        stats = measure(samples, wall, packets)
        if packets[0][0] != first_packet or not 0 < stats["frames"] <= frames_limit:
            raise ValueError("unexpected first PCM chunk or frame count")
        if stats["first_ms"] <= 0:
            raise ValueError("missing first audio timestamp")
        rows.append(dict(**asdict(step), **stats,
                         at_limit=stats["frames"] == frames_limit,
                         audio_ms=stats["frames"] * MS,
                         stall_200_ms=max(0., stats["extra_buffer_ms"] - 200.)))
    return rows


def summarize(rows):
    """Aggregate the measured requests across seeds. Never average ratios."""
    summary = {}
    for phase in ("plain", "wav", "codes", "switch"):
        group = [r for r in rows if r["phase"] == phase]
        if not group:
            raise ValueError("missing phase " + phase)
        if any(not math.isfinite(r["wall_ms"]) for r in group):
            raise ValueError("invalid timing")
        stats = rollup(group)
        summary[phase] = dict(**stats, count=len(group),
                              limit=sum(r["at_limit"] for r in group),
                              frames=sum(r["frames"] for r in group),
                              median_wall_ms=median(r["wall_ms"] for r in group),
                              stalls_200=sum(r["stall_200_ms"] > 0 for r in group),
                              worst_stall_200_ms=max(r["stall_200_ms"] for r in group))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", type=Path, help="JSON with warmup, targets and frames_limit")
    parser.add_argument("log", type=Path, help="stream_metrics RESULT lines or PCM events JSON")
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    job = json.loads(args.workload.read_text(encoding="utf-8"))
    plan = schedule(job["warmup"], job["targets"], args.reverse)
    rows = score(plan, read_events(args.log), job["frames_limit"])
    print(json.dumps(dict(summary=summarize(rows), requests=rows), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

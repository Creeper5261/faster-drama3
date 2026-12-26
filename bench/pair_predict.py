"""Causal C0/C1 proposals evaluated with the engine's exact next-frame RNG.
Requires numpy and fd3-pair-replay. Input is a serial diagnostic directory.
"""
import argparse
import io
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from pair_score import fixed


def load(root):
    _, _, _, frames = fixed(root/"frames.fixed")
    raw = np.fromfile(root/"teacher.f32", dtype=np.float32).reshape(len(frames), 2048+4097+4096)
    if not np.isfinite(raw).all() or len(frames) < 5:
        raise ValueError("invalid inference trace")
    return np.array(frames)[:, :2], raw[:, :2048], raw[:, 2048:]


def past(hidden):
    """Search strictly earlier states j < t, then reuse the logits at j+1 <= t."""
    norm = hidden / np.maximum(1.e-8, np.linalg.norm(hidden, axis=1, keepdims=True))
    scores = norm @ norm.T
    scores[np.triu_indices(len(hidden))] = -np.inf
    prev = scores.argmax(axis=1)+1
    prev[0] = 0
    return prev


def sample(replay, root, candidates):
    """Use the original sampler. Never advance its history on a speculative answer."""
    with tempfile.TemporaryDirectory() as tmp:
        files = []
        for j, logits in enumerate(candidates):
            path = Path(tmp)/f"{j}.f32"
            np.asarray(logits, dtype=np.float32).tofile(path)
            files.append(path)
        out = subprocess.check_output([replay, root, *files])
    rows = np.loadtxt(io.BytesIO(out), dtype=int, ndmin=2)
    if not np.array_equal(rows[:, 0], np.arange(1, len(rows)+1)):
        raise ValueError("nonconsecutive replay")
    return rows[:, 1:].reshape(len(rows), len(files), 2).transpose(1, 0, 2)


def accepted(equal, enabled):
    """Skip a verification point after every hit, matching the two-row lab."""
    indices = []
    i = 0
    while i < len(equal):
        if enabled[i]:
            indices.append(i)
            i += int(equal[i])
        i += 1
    return np.array(indices, dtype=int)


def metrics(truth, proposed, gate=None):
    equal = truth == proposed
    both = equal.all(axis=1)
    idx = accepted(both, np.ones(len(both), dtype=bool) if gate is None else gate)
    return np.array([len(both), *equal.sum(axis=0), both.sum(), len(idx), both[idx].sum()])


def compare(replay, root, extra=None):
    codes, h, logits = load(root)
    # Row t predicts frame t+1. The first legal attempt predicts frame 4.
    candidates = dict(stale=logits[:-1], history=logits[past(h[:-1])])
    candidates.update(extra or {})
    results = dict(repeat=codes[:-1])
    results.update(zip(candidates, sample(replay, root, candidates.values()), strict=True))
    return {k: metrics(codes[4:], v[3:]) for k, v in results.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("replay", type=Path)
    p.add_argument("serial", type=Path, nargs="+")
    args = p.parse_args()
    print("request policy eligible c0 c1 joint attempts hits")
    for root in args.serial:
        for policy, row in compare(args.replay, root).items():
            print(root, policy, *row, flush=True)

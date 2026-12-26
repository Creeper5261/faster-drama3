"""Separate compact Tower packing from Backbone drift and arithmetic.

BC and QC use captured CUDA Backbone outputs, but official FP32 Tower math.
BC loads GGUF projections as-is. QC re-materializes the group-128 INT8 values.
The stock CUDA run remains independent of both paths.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from reference import ROOT, Weights, fixed_tower, inputs, load_tower, save_arrays, write_json


def repack(groups):
    peak = groups.abs().amax(-1, keepdim=True)
    # A scalar numerator uses reciprocal-and-multiply in PyTorch.
    # FP32 division matters at exact half-integer packing boundaries.
    limit = torch.full_like(peak, 127)
    inv = torch.where(peak > 0, limit / peak, 0.)
    q = (groups * inv).round()
    if not torch.all(q.abs() <= 127):
        raise ValueError("invalid compact weight")
    return q * (peak / limit)


def compact(model):
    changed = []
    for key, layer in model.named_modules():
        if not isinstance(layer, nn.Linear) or key.startswith("codebook_heads."):
            continue
        if not key.endswith((".eh_proj", ".attention.wqkv", ".attention.wo",
                             ".feed_forward.w1", ".feed_forward.w2", ".feed_forward.w3")):
            raise ValueError(key)
        groups = layer.weight.view(-1, 128)
        groups.copy_(repack(groups))
        changed.append(key)
    if len(changed) != 13*6:
        raise ValueError(changed)
    return changed


def cuda_hidden(ck, src, prompt):
    # Prompt rows other than the last have no decode head. Reproduce the
    # sequential float sum in CudaBackbone::finish and verify on every decode row.
    x = np.load(src / "bb39.npz")["hidden"]
    gain = ck.quantized(ROOT + "norm.weight").numpy()
    ss = np.cumsum(x*x, axis=-1, dtype=np.float32)[:, -1:]
    h = x * (np.float32(1) / np.sqrt(ss / np.float32(2048) + np.float32(1e-6))) * (1+gain)
    captured = np.load(src / "final.npz")["hidden"]
    if not np.array_equal(h[prompt-1:], captured):
        raise ValueError(f"normalization mismatch {np.abs(h[prompt-1:] - captured).max()}")
    return torch.from_numpy(h)


def swap(ck, model, hidden, frames, prompt, dest, original):
    # Rotate only previous-frame C2..C9, preserving current target and C0/C1.
    end = prompt + min(16, len(frames)-prompt)
    clean = frames[:end]
    changed = clean.clone()
    changed[prompt:, 3:] = changed[prompt:, 3:].roll(1, 0)
    if not torch.equal(inputs(ck, "B", clean), inputs(ck, "B", changed)):
        raise ValueError("previous C2..C9 leaked into Backbone input")
    ref = original["logits"][:end-prompt]
    # prefill() uses next_frames through C8. Only the history argument may change.
    test = fixed_tower(model, hidden[:end], clean, prompt, previous=changed)["logits"]
    delta = (test - ref).abs().amax((1, 2))
    if delta[0] != 0 or not (delta[1:] > 0).all():
        raise ValueError("broken shifted-frame control")
    save_arrays(dest / "swap.npz", frames=changed, logits=test, max_error=delta)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "gguf", "reference", "cuda", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    ck = Weights(args.checkpoint, args.gguf)
    cases = {}
    for src in sorted(args.cuda.iterdir()):
        if not src.is_dir():
            continue
        prompt = json.loads((src / "verified.json").read_bytes())["prompt"]
        frames = np.load(args.reference / src.name / "input.npz")["frames"]
        cases[src.name] = (cuda_hidden(ck, src, prompt), torch.from_numpy(frames), prompt)
    args.output.mkdir(parents=True, exist_ok=False)
    model = load_tower(ck, "B")
    for name in ("BC", "QC"):
        if name == "QC":
            changed = compact(model)
        for key, (hidden, frames, prompt) in cases.items():
            dest = args.output / name / key
            dest.mkdir(parents=True)
            out = fixed_tower(model, hidden, frames, prompt)
            save_arrays(dest / "tower.npz", **out)
            if name == "BC":
                swap(ck, model, hidden, frames, prompt, dest, out)
            print(name, key, len(frames)-prompt, flush=True)
    write_json(args.output / "complete.json", dict(cases=list(cases), packed=changed))


if __name__ == "__main__":
    main()

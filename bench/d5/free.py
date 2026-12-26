"""Find the first free-generation split against the independent stock CUDA sequence.

The upstream Backbone has already run on every prefix. Its state is valid for a
free step iff every previously sampled code matched; never advance past a split.
Use the full upstream LM head and let decode_step sample its own within-frame
codes, including both semantic draws. Do not score unused post-EOS residuals.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from codebook import read
from reference import Weights, backbone, load_tower, write_json
from sampling_check import options


def full_head(ck, variant):
    model = backbone.FishOmniBackbone(ck.config.text, dtype=torch.float32, device="meta")
    weights = torch.empty_like(model.lm_head.weight, device="cpu")
    for start in range(0, len(weights), 4096):
        chunk = slice(start, start + 4096)
        weights[chunk].copy_(ck.value(variant, "lm_head.weight", chunk))
    model.lm_head.weight = nn.Parameter(weights, False)
    return model.eval()


def first_split(decoder, lm, stock, src):
    with (stock / "native.trace").open() as f:
        run = read(f)
    seed, (temperature, k, p) = options(run["settings"][1])
    prompt = len(run["settings"][0])
    fixed = torch.from_numpy(np.load(src / "input.npz")["frames"])
    if (fixed[:prompt, 0].tolist() != list(map(int, run["settings"][0]))
            or fixed[:prompt, 1:].any() or len(fixed) != prompt + len(run["frames"])):
        raise ValueError("wrong prefix")
    final = np.load(src / "final.npz")
    hidden = torch.from_numpy(final["hidden"])
    band = torch.from_numpy(final["logits"])
    history = torch.zeros_like(fixed)
    history[:prompt] = fixed[:prompt]
    positions = torch.arange(len(fixed))
    decoder.setup_caches(len(fixed))
    end = prompt - 1
    decoder.prefill(hidden[:end], positions[:end], history[:end], history[1:prompt])
    torch.manual_seed(seed)
    steps = []
    for i in range(len(run["frames"])+1):
        pos = end + i
        h = hidden[pos:pos+1]
        logits = lm.compute_logits(h)
        subset = torch.cat((logits[0, decoder.eos_id:decoder.eos_id+1],
                            logits[0, decoder.semantic_begin:decoder.semantic_end+1]))
        error = (subset - band[i]).abs().max().item()
        sample = decoder.decode_step(logits, h, positions[pos:pos+1], history[pos:pos+1],
                                     history[:pos+1, 0], temperature=temperature, top_k=k, top_p=p)
        produced = [-1] if sample[0, 0] == decoder.eos_id else sample[0, 1:].tolist()
        stock_row = list(run["frames"][i]) if i < len(run["frames"]) else [-1]
        steps.append(dict(frame=i, official=produced, stock=stock_row, lm_max_abs=error))
        for j, (a, b) in enumerate(zip(produced, stock_row)):
            if a != b:
                return dict(first=[i, j, a, b], steps=steps)
        if produced == [-1]:
            return dict(first=None, steps=steps)
        if not torch.equal(sample[0], fixed[pos+1]):
            raise ValueError("no valid Backbone state for the next free step")
        history[pos+1] = sample[0]
    raise ValueError("no natural termination")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "gguf", "stock", "reference", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    ck = Weights(args.checkpoint, args.gguf)
    status = json.loads((args.reference / "complete.json").read_bytes())
    lm = full_head(ck, status["variant"])
    decoder = load_tower(ck, status["variant"])
    args.output.mkdir(parents=True, exist_ok=False)
    for case in sorted(args.stock.iterdir()):
        if case.is_dir():
            result = first_split(decoder, lm, case, args.reference / case.name)
            write_json(args.output / (case.name + ".json"), result)
            print(case.name, result["first"], max(r["lm_max_abs"] for r in result["steps"]),
                  flush=True)


if __name__ == "__main__":
    main()

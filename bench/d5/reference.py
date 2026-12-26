"""Run the official FishOmni operators one layer at a time on fixed code histories.

A uses the checkpoint's scaled FP8 experts. B reads the GGUF projections.
Both materialize FP32 CPU weights and execute the same upstream functions.
Input: checkpoint, GGUF, new output directory, one or more capture directories.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from tokenizers import Tokenizer

from codebook import read
from weights import ROOT, Weights, backbone, layers, tower, write_json


def prompt_ids(tokenizer, text):
    if not text.lstrip().startswith("<|speaker:"):
        text = "<|speaker:0|> " + text
    parts = ["<|im_start|>system\n", "convert the provided text to speech", "<|im_end|>\n",
             "<|im_start|>user\n", text, "<|im_end|>\n", "<|im_start|>assistant\n<|voice|>"]
    return [i for part in parts for i in tokenizer.encode(part).ids]


def history(src, tokenizer, config):
    with (src / "native.trace").open() as f:
        data = read(f)
    meta = json.loads((src / "record.json").read_bytes())
    ids = [int(i) for i in data["settings"][0]]
    text = meta["text"]
    if ids != prompt_ids(tokenizer, text):
        raise ValueError("prompt mismatch")
    codes = torch.tensor(data["frames"])
    if len(codes) != meta["frames"] or data["reused"]:
        raise ValueError("expected full cold history")
    frames = torch.zeros(len(ids) + len(codes), 11, dtype=torch.long)
    frames[:len(ids), 0] = torch.tensor(ids)
    frames[len(ids):, 0] = codes[:, 0] + config.semantic_start_token_id
    frames[len(ids):, 1:] = codes
    return frames, len(ids)


def decoder(ck, variant, i):
    """Preserve official forward_gathered/grouped. Only materialize selected experts."""
    layer = backbone.DecoderLayer(ck.config.text, i, fp8=False, device="meta")
    for key, target in list(layer.named_parameters()):
        if key.startswith("mlp.experts."):
            continue
        tensor = ck.value(variant, ROOT + f"layers.{i}." + key)
        if tensor.numel() != target.numel():
            raise ValueError(key)
        parent, name = key.rsplit(".", 1)
        setattr(layer.get_submodule(parent), name, nn.Parameter(tensor.reshape(target.shape), False))

    cache = {}

    def fetch(number):
        if number not in cache:
            g, u, d = (ck.expert(variant, i, number, proj) for proj in ("gate", "up", "down"))
            cache[number] = (torch.cat((g, u)), d)
        return cache[number]

    def get(ids, dtype):
        if dtype != torch.float32:
            raise ValueError("reference precision changed")
        if isinstance(ids, int):
            return fetch(ids)
        pairs = [fetch(j) for j in ids.tolist()]
        return tuple(torch.stack(columns) for columns in zip(*pairs))

    layer.mlp.experts.expert_weights = get
    return layer, cache


def apply_layer(ck, layer, x, prompt):
    # Let the upstream layer runner build its own LayerContext and rotary tables.
    # Do not normalize between layers. The model norm runs once, after layer 39.
    module = backbone.FishOmniBackbone(ck.config.text, device="meta", dtype=torch.float32)
    module.model.layers = nn.ModuleList([layer])
    module.model.norm = nn.Identity()
    module.model.norm.register_buffer("weight", x.new_empty(0))  # device anchor for run_layers
    module.setup_caches(1, len(x))
    logits, ids, weights = [], [], []
    def capture_gate(_, args, output):
        logits.append(output)
    def capture_top(_, args):
        ids.append(args[1])
        weights.append(args[2])
    gate = layer.mlp.gate.register_forward_hook(capture_gate)
    expert = layer.mlp.experts.register_forward_pre_hook(capture_top)
    result = []
    try:
        for end in range(prompt, len(x) + 1):
            start = 0 if end == prompt else end - 1
            result.append(module.run_layers(x[None, start:end], torch.arange(start, end),
                                            kv_len=end, continue_state=start != 0,
                                            use_cache=True)[0])
    finally:
        gate.remove()
        expert.remove()
    return torch.cat(result), dict(router=torch.cat(logits), ids=torch.cat(ids),
                                   prob=torch.cat(weights))


def inputs(ck, variant, frames):
    # Only the main IDs and C1 embeddings enter this path. Use the upstream
    # embedding convention without instantiating any other decoder projections.
    audio = tower.FishOmniAudioDecoder(ck.config, dtype=torch.float32, device="meta")
    audio.codebook_embeddings.weight = nn.Parameter(
        ck.value(variant, "audio_decoder.codebook_embeddings.weight"), False)
    tokens = ck.value(variant, ROOT + "embed_tokens.weight", frames[:, 0].tolist())
    return audio.embed_backbone(frames, tokens)


def save_arrays(path, **tensors):
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez(f, **{k: v.numpy() for k, v in tensors.items()})
    tmp.replace(path)


def run_backbone(ck, variant, histories):
    t = time.monotonic()
    states = []
    for dest, (frames, _) in histories.items():
        x = inputs(ck, variant, frames)
        save_arrays(dest / "input.npz", hidden=x, frames=frames)
        states.append(x)
    for i in range(40):
        layer, cache = decoder(ck, variant, i)
        for k, (dest, (_, prompt)) in enumerate(histories.items()):
            states[k], trace = apply_layer(ck, layer, states[k], prompt)
            save_arrays(dest / f"bb{i:02}.npz", hidden=states[k], **trace)
        print(variant, i, "experts", len(cache), "elapsed", round(time.monotonic()-t, 2),
              flush=True)
        cache.clear()
        del layer
    norm = layers.ZeroCenteredRMSNorm(2048, ck.config.text.rms_norm_eps)
    norm.weight.copy_(ck.value(variant, ROOT + "norm.weight"))
    c = ck.config
    candidates = [c.eos_token_id, *range(c.semantic_start_token_id, c.semantic_end_token_id + 1)]
    lm = ck.value(variant, "lm_head.weight", candidates)
    for dest, x in zip(histories, states):
        hidden = norm(x)
        prompt = histories[dest][1]
        scores = torch.stack([lm @ h for h in hidden[prompt-1:]])
        save_arrays(dest / "final.npz", hidden=hidden, logits=scores)


def load_tower(ck, variant):
    model = tower.FishOmniAudioDecoder(ck.config, dtype=torch.float32)
    tower.load_audio_decoder_weights(model, (
        (name, ck.value(variant, name)) for name in ck.names if name.startswith("audio_decoder")))
    return model.eval()


def fixed_tower(model, hidden, frames, prompt, previous=None):
    """Teacher-force exactly the previously emitted codes, one frame at a time."""
    previous = frames if previous is None else previous
    model.setup_caches(len(frames))
    p = prompt - 1
    model.prefill(hidden[:p], torch.arange(p), frames[:p], frames[1:p+1])
    states = []
    def tap(_, args, result):
        states.append(result)
    handles = [layer.register_forward_hook(tap) for layer in
               (*model.shared_layers, *model.residual_layers)]
    scores = []
    try:
        for j in range(p, len(frames)-1):
            model.prefill(hidden[j:j+1], torch.tensor([j]), previous[j:j+1], frames[j+1:j+2])
            scores.append(torch.cat([h(x) for h, x in zip(model.codebook_heads, states[-9:])]))
    finally:
        for handle in handles:
            handle.remove()
    return dict(hidden=torch.cat(states).view(-1, 13, 2048), logits=torch.stack(scores))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("captures", nargs="+", type=Path)
    parser.add_argument("--variant", choices=["A", "B"], required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    ck = Weights(args.checkpoint, args.gguf)
    tokenizer = Tokenizer.from_file(str(ck.root / "tokenizer.json"))
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    hs = {}
    for src in args.captures:
        dest = out / src.name
        dest.mkdir()
        hs[dest] = history(src, tokenizer, ck.config)
    inventory = ck.inventory()
    inventory.update(variant=args.variant, dtype="float32", threads=args.threads)
    write_json(out / "inventory.json", inventory)
    run_backbone(ck, args.variant, hs)
    model = load_tower(ck, args.variant)
    for dest, (frames, prompt) in hs.items():
        hidden = torch.from_numpy(np.load(dest / "final.npz")["hidden"])
        save_arrays(dest / "tower.npz", **fixed_tower(model, hidden, frames, prompt))
        print("finished", dest.name, prompt, len(frames)-prompt, flush=True)
    write_json(out / "complete.json", dict(variant=args.variant, samples=len(hs)))


if __name__ == "__main__":
    main()

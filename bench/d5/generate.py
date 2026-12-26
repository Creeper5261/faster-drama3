"""Independent GGUF free reference. No engine trace or reference audio inputs."""
import argparse
from pathlib import Path
import time

from tokenizers import Tokenizer
import torch
from torch import nn

from free import full_head
from reference import (ROOT, Weights, decoder, layers, load_tower, prompt_ids,
                       save_arrays, write_json)


def streamed(ck, index):
    layer, cache = decoder(ck, "B", index)
    experts = layer.mlp.experts
    original = experts.expert_weights

    def read(ids, dtype):
        # Gather just the active rows. Never retain a bank per layer.
        try:
            return original(ids, dtype)
        finally:
            cache.clear()
    experts.expert_weights = read
    return layer


def load(ck, layer_loader=streamed):
    net = full_head(ck, "B")
    net.model.layers = nn.ModuleList(layer_loader(ck, i) for i in range(40))
    norm = layers.ZeroCenteredRMSNorm(2048, ck.config.text.rms_norm_eps)
    norm.weight.copy_(ck.value("B", ROOT + "norm.weight"))
    net.model.norm = norm
    audio = load_tower(ck, "B")
    return net.eval(), audio


def observe(net, traces):
    handles = []
    for layer, data in zip(net.model.layers, traces):
        def capture(_, args, data=data):
            x, ids, prob = args
            data["input"].append(x)
            data["ids"].append(ids)
            data["prob"].append(prob)

        def scores(_, args, result, data=data):
            data["router"].append(result)

        def residual(_, args, result, data=data):
            data["hidden"].append(result[0])

        handles += [layer.mlp.experts.register_forward_pre_hook(capture),
                    layer.mlp.gate.register_forward_hook(scores),
                    layer.register_forward_hook(residual)]
    return handles


def generate(ck, net, audio, text, seed, limit, dest):
    ids = prompt_ids(Tokenizer.from_file(str(ck.root / "tokenizer.json")), text)
    p = len(ids)
    if not 0 < limit <= 4096 or p + limit > ck.config.text.max_position_embeddings:
        raise ValueError("invalid request length")
    dest.mkdir(parents=True, exist_ok=False)
    frames = torch.zeros((p + limit, 11), dtype=torch.long)
    frames[:p, 0] = torch.tensor(ids)
    positions = torch.arange(len(frames))
    net.setup_caches(1, len(frames))
    audio.setup_caches(len(frames))
    traces = [dict(input=[], ids=[], prob=[], router=[], hidden=[]) for _ in range(40)]
    hooks = observe(net, traces)
    torch.manual_seed(seed)
    states = []
    start = time.perf_counter()
    try:
        for i in range(limit):
            end = p + i
            rows = slice(end-1 if i else 0, end)
            tokens = ck.value("B", ROOT + "embed_tokens.weight", frames[rows, 0].tolist())
            x = audio.embed_backbone(frames[rows], tokens)
            h = net(inputs_embeds=x[None], input_pos=positions[rows])[0]
            states.append(h)
            if not i:
                audio.prefill(h[:-1], positions[:p-1], frames[:p-1], frames[1:p])
            sample = audio.decode_step(net.compute_logits(h[-1:]), h[-1:], positions[end-1:end],
                                       frames[end-1:end], frames[:end, 0],
                                       temperature=.7, top_k=30, top_p=.7)
            if sample[0, 0].item() == audio.eos_id:
                break
            if sample[0, 0] != sample[0, 1] + audio.semantic_begin:
                raise ValueError("inconsistent semantic id")
            frames[end] = sample[0]
            if i % 20 == 0:
                print(dest.name, i, round(time.perf_counter()-start, 2), flush=True)
        else:
            raise RuntimeError("no natural EOS")
    finally:
        for handle in hooks:
            handle.remove()
    seconds = time.perf_counter() - start
    save_arrays(dest / "sequence.npz", frames=frames[:end], hidden=torch.cat(states))
    for j, data in enumerate(traces):
        tensors = {k: torch.cat(v) for k, v in data.items()}
        if any(len(a) != end for a in tensors.values()):
            raise RuntimeError("incomplete layer")
        save_arrays(dest / f"bb{j:02d}.npz", **tensors)
    write_json(dest / "complete.json", dict(prompt=p, frames=i, text=text, seed=seed,
               limit=limit, finish="eos", seconds=seconds, torch=str(torch.__version__),
               temperature=.7, top_k=30, top_p=.7, threads=torch.get_num_threads()))
    print(dest.name, "EOS", i, seconds, flush=True)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("checkpoint", "gguf", "lines", "output"):
        parser.add_argument(argument, type=Path)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--limit", type=int, default=320)
    args = parser.parse_args()
    torch.set_num_threads(4)
    ck = Weights(args.checkpoint, args.gguf)
    net, audio = load(ck)
    for i, text in enumerate(args.lines.read_text(encoding="utf8").splitlines(), 1):
        generate(ck, net, audio, text, args.seed, args.limit, args.output / str(i))


if __name__ == "__main__":
    main()

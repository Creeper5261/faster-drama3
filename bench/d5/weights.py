"""D5 weight sources for the upstream FishOmni CPU operators.

Use a trusted checkout of fish-speech on PYTHONPATH. Only tensors are read
from the checkpoint. No model-specific code from the weights is executed.
"""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import gguf
import numpy as np
from safetensors import safe_open
import torch

from fish_speech.models.text2semantic.fish_omni import backbone, config, layers, moe, tower
from fish_speech.models.text2semantic.fish_omni import fp8_moe

ROOT = "model.language_model."


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
                   encoding="utf-8")
    tmp.replace(path)


class Archive(gguf.GGUFReader):
    # gguf 0.19 otherwise constructs one Python object per embedded byte.
    def _get_field_parts(self, offs, raw_type):
        if raw_type == gguf.GGUFValueType.ARRAY and self._get(offs, np.uint32)[0] == 0:
            n = int(self._get(offs + 4, np.uint64)[0])
            if n > self.data.size - offs - 12:
                raise ValueError("invalid embedded bytes")
            return 12 + n, [self._get(offs + 12, np.uint8, n)], [0], [
                gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT8]
        return super()._get_field_parts(offs, raw_type)


class Weights:
    def __init__(self, original, converted):
        self.root = original
        self.config = config.FishOmniConfig.from_dict(json.loads(
            (original / "config.json").read_bytes()))
        self.names = json.loads((original / "model.safetensors.index.json").read_bytes())["weight_map"]
        self.files = {}
        for name in set(self.names.values()):
            if Path(name).name != name:
                raise ValueError("shards must be local to the model directory")

        self.archive = Archive(converted)
        fields = self.archive.fields
        names = fields["audiocpp.tensor_names"].contents()
        if len(names) != len(set(names)) or len(names) != len(self.archive.tensors):
            raise ValueError("invalid tensor directory")
        self.tensors = {n.removeprefix("model_weights/"): t
                        for n, t in zip(names, self.archive.tensors)
                        if n.startswith("model_weights/")}
        prefix = "audiocpp.embedded_files."
        offsets = fields[prefix + "offsets"].contents()
        data = fields[prefix + "data"].parts[-1]
        files = dict(zip(fields[prefix + "names"].contents(), zip(offsets, offsets[1:])))
        for key in ["config.json", "tokenizer.json"]:
            a, b = files[key]
            if bytes(data[a:b]) != (original / key).read_bytes():
                raise ValueError("different checkpoint metadata: " + key)
        c = self.config
        if (len(c.text.layer_types), c.text.num_experts, c.text.num_experts_per_tok,
            c.text.hidden_size, c.audio_decoder.vq_backbone_codebooks,
            c.audio_decoder.num_codebooks, c.audio_decoder.shared_enrichment_layers,
            c.semantic_start_token_id, c.semantic_end_token_id, c.eos_token_id) != (
                40, 256, 8, 2048, 1, 10, 4, 248099, 252194, 248046):
            raise ValueError("unsupported checkpoint geometry")

    def source(self, name, idx=None):
        # Avoid reserving copy-on-write pages for all shards on Windows.
        shard = self.names[name]
        if shard not in self.files:
            if len(self.files) == 2:
                self.files.pop(next(iter(self.files)))
            self.files[shard] = safe_open(self.root / shard, framework="pt", device="cpu")
        tensor = self.files[shard].get_tensor(name)
        return tensor if idx is None else tensor[idx]

    def quantized(self, name, idx=None):
        tensor = self.tensors[name]
        shape = tuple(reversed(tuple(map(int, tensor.shape))))
        raw = tensor.data
        if idx is not None:
            raw = raw[idx]
            shape = tuple(raw.shape[:-1]) + (shape[-1],)
        arr = gguf.dequantize(raw, tensor.tensor_type).reshape(shape)
        return torch.from_numpy(np.array(arr, dtype=np.float32, copy=True))

    def value(self, variant, name, idx=None):
        if variant == "A":
            return self.source(name, idx).float()
        if variant == "B":
            return self.quantized(name, idx)
        raise ValueError(variant)

    def expert(self, variant, layer, number, projection):
        base = ROOT + f"layers.{layer}.mlp.experts."
        if variant == "A":
            key = base + f"{number}.{projection}_proj.weight"
            values = self.source(key)
            scales = self.source(key + "_scale_inv")
            if values.dtype != fp8_moe.FP8_DTYPE or scales.dtype != torch.float32:
                raise ValueError("expected original block FP8")
            return moe.dequantize_fp8_blocks(values, scales, torch.float32)
        return self.quantized(base + projection + "_proj.weight", number)

    def inventory(self):
        # Sentinel projections cover every block. Check the entire unquantized
        # router, and one stratified expert per layer, including its down path.
        stats = []
        for i in range(40):
            key = ROOT + f"layers.{i}.mlp.gate.weight"
            if not torch.equal(self.source(key).float().half().float(), self.quantized(key)):
                raise ValueError(f"router mismatch at {i}")
            e = (i * 73 + 17) % 256
            for proj in ("gate", "up", "down"):
                a, b = (self.expert(v, i, e, proj) for v in "AB")
                error = float(torch.linalg.vector_norm(b - a) / torch.linalg.vector_norm(a))
                if not math.isfinite(error) or error > .5:
                    raise ValueError(f"suspicious expert mapping: {(i, e, proj, error)}")
                stats.append(dict(layer=i, expert=e, projection=proj, relative_l2=error))
        return dict(torch=torch.__version__, official_source={
            Path(mod.__file__).name: digest(mod.__file__)
            for mod in (backbone, layers, tower, config, fp8_moe, moe)},
            gguf_types=Counter(t.tensor_type.name for t in self.tensors.values()),
            matched_routers=40, expert_probes=stats)

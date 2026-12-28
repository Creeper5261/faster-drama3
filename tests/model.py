"""Malformed GGUF fixtures, built without model files."""
import math
import pathlib
import struct
import subprocess
import sys
import tempfile


def u(n):
    return struct.pack("<I", n)


def q(n):
    return struct.pack("<Q", n)


def s(text):
    return q(len(text)) + text.encode()


codec = "codec_weights/quantizer.semantic_quantizer.quantizers.0.codebook.weight"


def fixture(names=("dummy",), kind=1, offset=0, dims=(4,), logical=None):
    logical = logical or dims
    fields = [
        s("general.architecture") + u(8) + s("audiocpp"),
        s("audiocpp.model_spec.version") + u(4) + u(1),
        s("audiocpp.tensor_ranks") + u(9) + u(5) + q(len(names)) + u(len(logical))*len(names),
        s("audiocpp.tensor_shapes") + u(9) + u(11) + q(len(logical)*len(names))
        + b"".join(map(q, logical))*len(names),
        s("audiocpp.model_spec.family") + u(8) + s("fish_drama3"),
        s("audiocpp.tensor_names") + u(9) + u(8) + q(len(names)) + b"".join(map(s, names)),
        s("audiocpp.embedded_files.names") + u(9) + u(8) + q(1) + s("tokenizer.json"),
        s("audiocpp.embedded_files.offsets") + u(9) + u(10) + q(2) + q(0) + q(2),
        s("audiocpp.embedded_files.data") + u(9) + u(0) + q(2) + b"{}",
    ]
    data = b"GGUF" + u(3) + q(len(names)) + q(len(fields)) + b"".join(fields)
    for name in names:
        data += s(name) + u(len(dims)) + b"".join(map(q, reversed(dims))) + u(kind) + q(offset)
    return data + bytes(-len(data) % 32 + 2 * math.prod(dims))


for option in ("--help", "-h"):
    hint = subprocess.run([sys.argv[1], option], capture_output=True, timeout=10)
    if hint.returncode or hint.stderr or b"--summary" not in hint.stdout or b"--tokenizer" not in hint.stdout:
        raise RuntimeError((option, hint.returncode, hint.stdout, hint.stderr))

missing = subprocess.run([sys.argv[1]], capture_output=True, timeout=10)
if missing.returncode != 1 or missing.stdout or b"usage:" not in missing.stderr:
    raise RuntimeError((missing.returncode, missing.stdout, missing.stderr))

with tempfile.TemporaryDirectory() as tmp:
    path = pathlib.Path(tmp) / "输入 model.gguf"
    # Native directories use physical shapes directly and one tokenizer blob.
    native = (b"GGUF" + u(3) + q(1) + q(4)
              + s("general.architecture") + u(8) + s("drama3")
              + s("drama3.version") + u(4) + u(1)
              + s("drama3.tokenizer") + u(9) + u(0) + q(2) + b"{}"
              + s("drama3.tensor_names") + u(9) + u(8) + q(1) + s("example")
              + s("_fd3.0") + u(1) + q(4) + u(1) + q(0))
    native += bytes((-len(native)) % 32 + 8)
    for data, message in [
        (native, b"missing tensor"),
        (native.replace(s("drama3.version")+u(4)+u(1), s("drama3.version")+u(8)+s("1")), b"missing drama3.version"),
        (native.replace(b"drama3.version", b"drama3.missing"), b"missing drama3.version"),
        (native.replace(b"drama3.tokenizer", b"drama3.no_tokens"), b"missing drama3.tokenizer"),
        (native.replace(b"_fd3.0", b"_fd3.1"), b"invalid alias"),
        (b"", b"truncated header"),
        (b"not a GGUF model" * 2, b"invalid magic"),
        (fixture().replace(b"GGUF" + u(3), b"GGUF" + u(2)), b"expected GGUF v3"),
        (fixture().replace(b"audiocpp", b"otherapp", 1), b"general.architecture=audiocpp"),
        (fixture().replace(b"fish_drama3", b"fish_drama2"), b"model_spec.family=fish_drama3"),
        (fixture()[:36], b"truncated"),
        (fixture(offset=32), b"out-of-bounds"),
        (fixture(("x", "x")), b"duplicate"),
        (fixture(kind=7), b"encoding"),
        (fixture(), b"missing tensor"),
        (fixture(logical=(3,)), b"logical shape conflict"),
        (fixture((codec,), dims=(1024, 8)), b"expected 4096x8, got 1024x8"),
        (fixture((codec,), dims=(4096, 8)), b"layers.0.mlp.experts.gate_proj.weight"),
        (fixture().replace(b"tokenizer.json", b"tokenizer.jsox"), b"missing tokenizer"),
    ]:
        path.write_bytes(data)
        result = subprocess.run([sys.argv[1], path], capture_output=True, timeout=10)
        if result.returncode != 1 or message not in result.stderr:
            raise RuntimeError((message, result.returncode, result.stderr))

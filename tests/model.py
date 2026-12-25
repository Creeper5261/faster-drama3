"""Malformed GGUF fixtures, built without model files."""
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


def fixture(names=("dummy",), kind=1, offset=0):
    fields = [
        s("audiocpp.model_spec.family") + u(8) + s("fish_drama3"),
        s("audiocpp.tensor_names") + u(9) + u(8) + q(len(names)) + b"".join(map(s, names)),
        s("audiocpp.embedded_files.names") + u(9) + u(8) + q(1) + s("tokenizer.json"),
        s("audiocpp.embedded_files.offsets") + u(9) + u(10) + q(2) + q(0) + q(2),
        s("audiocpp.embedded_files.data") + u(9) + u(0) + q(2) + b"{}",
    ]
    data = b"GGUF" + u(3) + q(len(names)) + q(len(fields)) + b"".join(fields)
    for name in names:
        data += s(name) + u(1) + q(4) + u(kind) + q(offset)
    return data + bytes(-len(data) % 32 + 8)


with tempfile.TemporaryDirectory() as tmp:
    path = pathlib.Path(tmp) / "input.gguf"
    for data, message in [
        (fixture()[:36], b"truncated"),
        (fixture(offset=32), b"out-of-bounds"),
        (fixture(("x", "x")), b"duplicate"),
        (fixture(kind=7), b"encoding"),
        (fixture(), b"missing tensor"),
    ]:
        path.write_bytes(data)
        result = subprocess.run([sys.argv[1], path], capture_output=True, timeout=10)
        if result.returncode != 1 or message not in result.stderr:
            raise RuntimeError((message, result.returncode, result.stderr))

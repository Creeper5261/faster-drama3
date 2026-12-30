"""Compare outputs from independent little-endian native CPU runners."""
import hashlib
import math
from pathlib import Path
import struct
import sys

SIZES = {"q4-pack": 1024 * 144, "q8-pack": 8192 * 34}
for kind in ("fp32", "fp16", "q4", "q8"):
    SIZES[kind + "-dot"] = 64 * 4
    SIZES[kind + "-row"] = (19 if kind.startswith("fp") else 2048) * 4
for mode in ("standard", "ras", "argmax"):
    SIZES[mode] = 2 * 231 * 2  # two seeds, 23 frames of ten codes and EOS


def read(folder, name):
    path = folder / (name + ".bin")
    data = path.read_bytes()
    if len(data) != SIZES[name] or len(set(data)) < 2:
        raise ValueError(f"{path}: invalid size or constant data ({len(data)} bytes)")
    if name.endswith(("-dot", "-row")):
        if not all(math.isfinite(x) for x, in struct.iter_unpack("<f", data)):
            raise ValueError(f"{path}: non-finite float")
    elif not name.endswith("-pack"):
        codes = struct.unpack("<462H", data)
        for start in (0, 231):
            if codes[start+230] or min(codes[start:start+230:10]) == 0:
                raise ValueError(f"{path}: unexpected EOS")
    return data


def compare(reference, *others):
    for name in SIZES:
        expected = read(reference, name)
        for folder in others:
            actual = read(folder, name)
            if actual != expected:
                pos = next(i for i, (a, b) in enumerate(zip(actual, expected)) if a != b)
                raise ValueError(f"{folder} vs {reference}: {name} byte {pos} "
                                 f"{actual[pos]:02x} != {expected[pos]:02x}")
        print(name, len(expected), hashlib.sha256(expected).hexdigest())


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit("usage: compare_cpu.py REFERENCE OTHER [OTHER ...]")
    compare(*map(Path, sys.argv[1:]))

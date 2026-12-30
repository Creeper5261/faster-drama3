"""Compare outputs from independent little-endian native CPU runners."""
import hashlib
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

SIZES = {"q4-pack": 1024 * 144, "q8-pack": 8192 * 34}
for kind in ("fp32", "fp16", "q4", "q8"):
    SIZES[kind + "-dot"] = 64 * 4
    SIZES[kind + "-row"] = (19 if kind.startswith("fp") else 2048) * 4
for mode in ("standard", "ras", "argmax"):
    SIZES[mode] = 2 * 231 * 2  # two seeds, 23 frames of ten codes and EOS

# Run the same fixture against the original x86-64 implementation (8a5c184).
# For the 19-wide FP32 dot use the x86 Linux fused tail. Some MinGW versions
# previously split the first two tail operations into separate mul/add pairs.
# Compare hosts first for a byte offset, then guard against a shared regression.
BASELINE = {
    "argmax": "14da19a478594c672c46e45e4bc2d525a23221f6737f3ddbfc00083585c5e89b",
    "fp16-dot": "22be306c3cec733857b5fde65741fa6da82ae587760675efc8d4d147714d48e2",
    "fp16-row": "1a77ebadd905febe597a474d718d41100ebdfa95585424bebf1df069b69581f5",
    "fp32-dot": "8eb331d6cd18acc98874af6ea747e5e5382d51115a08a6598cd402e6ad78850c",
    "fp32-row": "c61e1cb10a5b40674c9718480c2101fa110af35ee5036cf800abc163477765e3",
    "q4-dot": "0b984ea201850d5792329b5b53abd73ae894adfa7df822ebcfd7cb59cfce4780",
    "q4-pack": "213469a7b3bd40383a83708e28a6743ef9830a52b734dfad0574142155c3e2ef",
    "q4-row": "f9cd680c00e08e115c26ec03331d200f162a3ef7e166b84a4d95d3d90ebd7b45",
    "q8-dot": "40520751bd35a700d79242cf93c84808ccd56e71c87068f7f4e824bcfdb35718",
    "q8-pack": "b68b1680deb55e53863ea6a820bcda204c5e70ab6724863a2e4cdda3739db7e5",
    "q8-row": "064ddcb9026d736f6a741b54867cf3d70de89937a5056eea6e546309018f2bc3",
    "ras": "05741d83d5f65fc4cb333ba96272ad8be82560dc5627d18b61dbfe9be6fb0f1b",
    "standard": "889eeec544e381958ea85c07ba53022e32465826e7fe0b88219edca72dd975eb",
}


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
        digest = hashlib.sha256(expected).hexdigest()
        if digest != BASELINE[name]:
            raise ValueError(f"{name}: changed from x86-64 baseline ({digest})")
        print(name, len(expected), digest)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--run":
        with tempfile.TemporaryDirectory() as folder:
            subprocess.run([Path(sys.argv[2]).resolve()], cwd=folder, check=True)
            compare(Path(folder))
    elif len(sys.argv) >= 3:
        compare(*map(Path, sys.argv[1:]))
    else:
        sys.exit("usage: compare_cpu.py --run EXECUTABLE | REFERENCE OTHER [OTHER ...]")

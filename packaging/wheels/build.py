"""Assemble a local wheel from a clean bindings wheel and audited native artifacts."""
import argparse
import re
from pathlib import Path
from zipfile import ZipFile

from wheel.wheelfile import WheelFile

APPLE = "macosx_15_0_arm64"
TARGETS = {
    APPLE: ("libfd3_api.dylib",),
    "linux_x86_64": ("libfd3_api.so", "nvidia-cublas-cu12==12.8.4.1", "nvidia-cuda-runtime-cu12==12.8.90"),
    "win_amd64": ("fd3_api.dll", "nvidia-cublas==13.11.0.59", "nvidia-cuda-runtime==13.5.76"),
}


def build(pure, platform, native, notices, output):
    library, *requires = TARGETS[platform]
    suffix = ".exe" if platform == "win_amd64" else ""
    files = [native / library, *(native / (name + suffix)
              for name in ("faster-drama3", "fd3-inspect", "fd3-convert"))]
    if platform == APPLE:
        files.append(native / "libomp.dylib")
        runtime_notices = ("libomp/LICENSE.txt", "libomp/LICENSE-openmp.txt", "rust/COPYRIGHT-library.html")
    else:
        runtime_notices = ("ARM-optimized-routines.txt", "gcc")
    for name in ("fd3-convert/ggml-LICENSE", "rust", *runtime_notices):
        if not (notices / name).exists():
            raise ValueError(f"Missing notice: {name}")
    if not pure.name.startswith("faster_drama3-") or not pure.name.endswith("-py3-none-any.whl"):
        raise ValueError("Expected a pure faster-drama3 wheel")
    target = output / pure.name.replace("-any.whl", f"-{platform}.whl")
    staging = output / ".staging" / target.name
    staging.parent.mkdir(exist_ok=True, parents=True)
    # Use fresh records for the platform payload. Do not inherit signatures.
    with ZipFile(pure) as src, WheelFile(str(staging), "w") as dst:
        for path in src.namelist():
            if path.endswith(("/RECORD", "/RECORD.jws", "/RECORD.p7s")):
                continue
            if not re.fullmatch(r"faster_drama3/(?:\w+\.py)|faster_drama3-[\w.]+\.dist-info/(?:METADATA|WHEEL|entry_points.txt|top_level.txt|licenses/LICENSE)", path):
                raise ValueError(f"Unexpected bindings file: {path}")
            data = src.read(path)
            if path.endswith(".dist-info/WHEEL"):
                data = data.replace(b"Root-Is-Purelib: true", b"Root-Is-Purelib: false")
                data = data.replace(b"Tag: py3-none-any", f"Tag: py3-none-{platform}".encode())
            if path.endswith(".dist-info/METADATA"):
                headers, separator, body = data.replace(b"\r\n", b"\n").partition(b"\n\n")
                data = headers.rstrip() + b"".join(f"\nRequires-Dist: {r}".encode() for r in requires)
                data += (separator or b"\n") + body
            dst.writestr(path, data)
        for file in files:
            data = file.read_bytes()
            magic = b"MZ" if suffix else b"\x7fELF"
            if platform == APPLE:
                magic = bytes.fromhex("cffaedfe 0c000001")  # little-endian Mach-O 64, arm64
                if b"/Users/" in data or b"/tmp/fd3-" in data:
                    raise ValueError(f"Remap build paths in {file.name}")
            if not data.startswith(magic):
                raise ValueError(f"Wrong binary format: {file.name}")
            if re.search(rb"(?i)(?:[a-z]:[\\/](?:Users|Projects)[\\/]|/mnt/[a-z]/|/home/[^/]+/|/dev/shm/)", data):
                raise ValueError(f"Remap build paths in {file.name}")
            if platform == "linux_x86_64":
                paths = {"faster-drama3": b"$ORIGIN\0",
                         library: b"$ORIGIN/../../nvidia/cublas/lib:$ORIGIN/../../nvidia/cuda_runtime/lib\0"}
                if file.name in paths and paths[file.name] not in data:
                    raise ValueError(f"Missing wheel runpath in {file.name}")
            dst.writestr("faster_drama3/_bin/" + file.name, data)
            dst.filelist[-1].create_system = 3
            dst.filelist[-1].external_attr = 0o100755 << 16
        for path in sorted(notices.rglob("*")):
            if path.is_symlink():
                raise ValueError(path)
            if path.is_file():
                data = path.read_bytes()
                allowed = ("DISCLAIMER", "ggml-LICENSE", "COPY", "LICENSE", "LICENCE", "NOTICE")
                if b"\0" in data or not ("COPYING" in path.name or path.name.startswith(allowed)
                                         or path.suffix.lower() in (".txt", ".md")):
                    raise ValueError(f"Review unexpected notice: {path}")
                dst.writestr("faster_drama3/licenses/" + path.relative_to(notices).as_posix(), data)
    staging.replace(target)
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pure", type=Path)
    parser.add_argument("platform", choices=TARGETS)
    for arg in ("native", "notices", "output"):
        parser.add_argument(arg, type=Path)
    build(**vars(parser.parse_args()))

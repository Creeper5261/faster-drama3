"""Repair a local x86-64 wheel, keeping the CUDA runtime in pip dependencies."""
import argparse
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

CUDA = ("libcudart.so.12", "libcublas.so.12", "libcublasLt.so.12")


def repair(wheel, output):
    if not wheel.name.startswith("faster_drama3-") or not wheel.name.endswith("-linux_x86_64.whl"):
        raise ValueError("Expected an unmodified Linux platform wheel")
    with TemporaryDirectory() as tmp:
        command = ["auditwheel", "repair", "--plat", "manylinux_2_38_x86_64", "-w", tmp]
        for library in CUDA:
            command.extend(["--exclude", library])
        subprocess.run([*command, wheel], check=True)
        fixed, = Path(tmp).glob("*.whl")
        with ZipFile(fixed) as archive:
            names = archive.namelist()
            metadata, = (name for name in names if name.endswith(".dist-info/METADATA"))
            for dep in (b"nvidia-cublas-cu12==", b"nvidia-cuda-runtime-cu12=="):
                if dep not in archive.read(metadata):
                    raise ValueError("Missing CUDA dependency")
            for name in names:
                if name.endswith("/") or not name.startswith(("faster_drama3.libs/", "faster_drama3/_bin/")):
                    continue
                if name.startswith("faster_drama3.libs/") and not re.fullmatch(
                        r"libgomp-[a-f0-9]+[.]so[.][0-9.]+", Path(name).name):
                    raise ValueError(f"Unexpected bundled dependency {name}")
                raw = Path(tmp) / "elf"
                raw.write_bytes(archive.read(name))
                tags = subprocess.check_output(["readelf", "-dW", raw], text=True)
                for line in tags.splitlines():
                    if "RPATH" in line or "RUNPATH" in line:
                        paths = line.split("[")[-1].split("]")[0].split(":")
                        if not all(p == "$ORIGIN" or p.startswith("$ORIGIN/") for p in paths):
                            raise ValueError(f"External build path in {name}")
                if name.endswith("/libfd3_api.so"):
                    for required in (*CUDA, "$ORIGIN/../../nvidia/cublas/lib",
                                     "$ORIGIN/../../nvidia/cuda_runtime/lib"):
                        if required not in tags:
                            raise ValueError(f"Missing {required}")
        output.mkdir(exist_ok=True, parents=True)
        with (output / fixed.name).open("xb") as dest:
            dest.write(fixed.read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("output", type=Path)
    repair(**vars(parser.parse_args()))

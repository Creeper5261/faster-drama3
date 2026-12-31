"""Assemble locally on Linux with setuptools, wheel, auditwheel, patchelf and binutils.

Inputs are reviewed native directories, plus a common tree of third-party
notices. No network, credentials or publication step. Use a fresh output path.
"""
import argparse
from contextlib import redirect_stdout
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from check_candidate import check
from wheels.build import build
from wheels.manylinux import repair
from windows.package import package

ROOT = Path(__file__).resolve().parents[1]


def normalize(source, dest):
    # Preserve executable bits, wheel RECORD bytes and dist-info ordering.
    with ZipFile(source) as src, ZipFile(dest, "x") as dst:
        for member in src.infolist():
            data = src.read(member)
            member.date_time = (1980, 1, 1, 0, 0, 0)
            member.extra = b""
            dst.writestr(member, data)


def assemble(windows, linux, notices, output):
    output.mkdir(parents=True)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        stage = root / "python/faster_drama3"
        stage.mkdir(parents=True)
        for name in ("pyproject.toml", "LICENSE", "README.md"):
            shutil.copyfile(ROOT / name, root / name)
        for module in (ROOT / "python/faster_drama3").glob("*.py"):
            shutil.copyfile(module, stage / module.name)
        shutil.copytree(ROOT / "python/faster_drama3/web", stage / "web")
        subprocess.run([sys.executable, "-I", "-c",
                        "from setuptools.build_meta import build_wheel; build_wheel('pure')"],
                       cwd=root, check=True, env=dict(os.environ, SOURCE_DATE_EPOCH="315532800"))
        pure, = (root / "pure").glob("*.whl")
        version = pure.name.split("-")[1]
        products = root / "products"
        build(pure, "win_amd64", windows, notices, products)
        build(pure, "linux_x86_64", linux, notices, root)
        raw, = root.glob("*-linux_x86_64.whl")
        repair(raw, products)
        package(windows, notices, products / f"faster-drama3-{version}-win-x64.zip", static_mingw=True)
        for file in products.iterdir():
            if file.is_file():
                normalize(file, output / file.name)
        for name in ("README.md", "README.zh-CN.md"):
            shutil.copyfile(ROOT / name, output / name)
        with (output / "SHA256SUMS").open("x", encoding="ascii", newline="\n") as checksums:
            with redirect_stdout(checksums):
                check(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("windows", "linux", "notices", "output"):
        parser.add_argument(arg, type=Path)
    assemble(**vars(parser.parse_args()))

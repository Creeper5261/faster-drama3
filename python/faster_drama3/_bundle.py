"""Locate the optional platform wheel payload without changing global PATH."""
import os
import sys
from pathlib import Path

BIN = Path(__file__).resolve().parent / "_bin"
CUDA = BIN.parents[1] / "nvidia" / "cu13" / "bin" / "x86_64"


def library():
    name = {"win32": "fd3_api.dll", "darwin": "libfd3_api.dylib"}.get(sys.platform, "libfd3_api.so")
    path = BIN / name
    return path if path.is_file() else None


def load(loader, name):
    if os.name == "nt" and Path(os.fsdecode(name)).resolve() == library() and CUDA.is_dir():
        with os.add_dll_directory(str(CUDA)):
            return loader(os.fspath(name))
    return loader(os.fspath(name))


def cli_options(executable):
    if os.name == "nt" and Path(executable).parent == BIN and CUDA.is_dir():
        return {"env": dict(os.environ, PATH=str(CUDA) + os.pathsep + os.environ.get("PATH", ""))}
    return {}

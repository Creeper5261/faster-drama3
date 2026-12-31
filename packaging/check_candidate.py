"""Validate a local Windows ZIP + platform wheel pair before publishing."""
import argparse
import base64
import csv
from email.parser import BytesParser
from hashlib import sha256
import io
from pathlib import Path, PurePosixPath
from zipfile import ZipFile


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inspect(file, bindings):
    with ZipFile(file) as package:
        names = [n for n in package.namelist() if not n.endswith("/")]
        require(len(names) == len(set(names)), "Duplicate archive entries")
        for name in names:
            path = PurePosixPath(name)
            require(not path.is_absolute() and ".." not in path.parts and ":" not in name
                    and chr(92) not in name, f"Invalid archive path {name}")
            require(path.suffix.lower() not in {".gguf", ".wav", ".pth", ".safetensors", ".pyc", ".log"},
                    f"Unexpected artifact {name}")
        prefix = "bin/runtime/" if file.suffix == ".zip" else ""
        sources = {name.removeprefix(prefix): package.read(name) for name in names
                   if name.startswith(prefix + "faster_drama3/web/")
                   or (name.startswith(prefix + "faster_drama3/") and name.endswith(".py"))}
        require(sources == bindings, f"Bindings drift in {file.name}")
        require(package.testzip() is None, f"Corrupt archive {file.name}")
        if prefix:
            for name in ("Setup.cmd", "runtime.lock.json", "bin/fd3.exe", "bin/fd3-server.exe"):
                require(name in names, f"Missing {name}")
            return
        record, = [name for name in names if name.endswith(".dist-info/RECORD")]
        rows = list(csv.reader(io.StringIO(package.read(record).decode())))
        require(sorted(row[0] for row in rows) == sorted(names), "Incomplete RECORD")
        for name, digest, size in rows:
            if name == record:
                continue
            data = package.read(name)
            expected = base64.urlsafe_b64encode(sha256(data).digest()).rstrip(b"=").decode()
            require(digest == "sha256=" + expected and int(size) == len(data), f"Bad RECORD for {name}")
        meta = BytesParser().parsebytes(package.read(record.removesuffix("RECORD") + "METADATA"))
        require(meta["Name"] == "faster-drama3" and "server" in meta.get_all("Provides-Extra", []),
                "Missing project metadata")
        require(file.name.startswith(f"faster_drama3-{meta['Version']}-"), "Wheel version mismatch")
        return meta["Version"]


def check(folder):
    root = Path(__file__).resolve().parents[1]
    bindings = {"faster_drama3/" + p.name: p.read_bytes()
                for p in (root / "python/faster_drama3").glob("*.py")}
    bindings.update({"faster_drama3/web/" + p.name: p.read_bytes()
                     for p in (root / "python/faster_drama3/web").iterdir() if p.is_file()})
    win, = folder.glob("*win_amd64.whl")
    linux, = folder.glob("*manylinux*x86_64.whl")
    release, = folder.glob("*win-x64.zip")
    archives = (win, linux, release)
    require(set(folder.glob("*.whl")) | set(folder.glob("*.zip")) == set(archives),
            "Unexpected additional archives")
    versions = [inspect(file, bindings) for file in archives]
    require(versions[0] == versions[1] and versions[0] in release.name, "Mismatched builds")
    with ZipFile(win) as wheel, ZipFile(release) as portable:
        for name in ("faster-drama3.exe", "fd3_api.dll", "fd3-inspect.exe", "fd3-convert.exe"):
            require(wheel.read("faster_drama3/_bin/" + name) == portable.read("bin/" + name),
                    f"Release and wheel differ for {name}")
    for file in archives:
        print(sha256(file.read_bytes()).hexdigest(), file.name, sep="  ")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    check(parser.parse_args().folder)

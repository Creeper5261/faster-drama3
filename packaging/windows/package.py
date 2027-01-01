"""Build a runtime-free Windows ZIP from native products and audited notices."""
import argparse
import json
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NATIVE = ("fd3_api.dll", "faster-drama3.exe", "fd3.exe", "fd3-server.exe", "fd3-inspect.exe", "fd3-convert.exe")
NOTICE = """This package includes the FD3 binaries and Python sources. See LICENSE and licenses/
for the project, Arm routines, Rust dependencies, toolchain and vendor notices.
No model, driver or standalone third-party runtime package is included.

Setup.cmd retrieves the archives listed in runtime.lock.json directly from their
publishers. Their terms apply separately. See https://docs.nvidia.com/cuda/eula/
and the license files under licenses/, bin/runtime and bin/audio after setup.
The embedded Python search path is restricted to this installation. Keep the
audio libraries replaceable. Do not redistribute the installed tree without
reviewing vendor terms and applicable source and relinking obligations.

For offline setup, put the unmodified archives in one directory under their
original filenames and run Setup.cmd -Cache "path-to-directory".
To repair an installation close all FD3 processes and run Setup.cmd -Force.
"""


def package(native, notices, output, static_mingw=False):
    lock = (HERE / "runtime.lock.json").read_bytes()
    if static_mingw:
        for name in NATIVE:
            deps = subprocess.check_output(["objdump", "-p", str(native / name)])
            for line in deps.lower().splitlines():
                if b"dll name: lib" in line:
                    raise ValueError(f"Unexpected dynamic runtime in {name}: {line!r}")
        lock = json.dumps([item for item in json.loads(lock) if item["kind"] != "gcc"], indent=2).encode()
    for name in ("ARM-optimized-routines.txt", "fd3-convert/ggml-LICENSE", "gcc", "mingw-w64", "winpthreads"):
        if not (notices / name).exists():
            raise ValueError(f"Missing notice: {name}")
    with ZipFile(output, "x", ZIP_DEFLATED) as archive:
        for name in NATIVE:
            archive.write(native / name, "bin/" + name)
        for name in ("fd3-first-run.cmd", "fd3-bench.cmd"):
            archive.write(ROOT / "cmake" / name, "bin/" + name)
        for source in sorted((ROOT / "python/faster_drama3").glob("*.py")):
            archive.write(source, "bin/runtime/faster_drama3/" + source.name)
        for name in ("desk.html", "desk.css", "desk.js", "books.js", "book-parser.js", "production.js", "cue-tags.js", "speech-engine.js", "history.js", "timing.js", "upload.js",
                     "index.html", "preview.css", "preview.js", "voice-warmup.js", "studio.js", "recordings.js", "workbench.js",
                     "pcm.js", "player.js", "waveform.js", "wav.js", "LICENSE-speech.txt"):
            archive.write(ROOT / "python/faster_drama3/web" / name, "bin/runtime/faster_drama3/web/" + name)
        archive.writestr("runtime.lock.json", lock)
        for name in ("Setup.cmd", "setup.ps1"):
            archive.write(HERE / name, name)
        archive.write(ROOT / "LICENSE", "LICENSE")
        archive.writestr("NOTICES.txt", NOTICE)
        for path in sorted(notices.rglob("*")):
            if path.is_symlink():
                raise ValueError(path)
            if path.is_file():
                data = path.read_bytes()
                if data.startswith(b"MZ") or b"\0" in data:
                    raise ValueError(f"Unexpected binary in notices: {path}")
                archive.writestr("licenses/" + path.relative_to(notices).as_posix(), data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("notices", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--static-mingw", action="store_true")
    package(**vars(parser.parse_args()))

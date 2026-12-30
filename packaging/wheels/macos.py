"""Make a CPU wheel from an Apple Silicon CMake install and its OpenMP keg."""
import argparse
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

from build import APPLE, build


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def rpaths(file):
    return re.findall(r"cmd LC_RPATH\s+cmdsize \d+\s+path (.*?) \(offset", output("otool", "-l", file))


def dependencies(file):
    lines = output("otool", "-L", file).splitlines()
    # The first load command on a dylib is its install name.
    for line in lines[2 if file.suffix == ".dylib" else 1:]:
        dep = line.strip().split(" (compatibility version")[0]
        if not dep.startswith(("/System/Library/", "/usr/lib/")):
            yield dep


def relocate(file):
    if output("lipo", "-archs", file) != "arm64":
        raise ValueError(f"Expected native arm64: {file}")
    version = re.search(r"platform (?:MACOS|1)\s+minos (\d+)\.(\d+)", output("otool", "-l", file))
    if not version or tuple(map(int, version.groups())) > (15, 0):
        raise ValueError(f"Incompatible deployment target: {file}")
    # Drop local/debug symbols (including object file paths) on staged copies only.
    if file.name != "libomp.dylib":
        subprocess.run(["strip", "-S", "-x", file], check=True)
    changes = []
    for dep in dependencies(file):
        name = Path(dep).name
        if name not in {"libomp.dylib", "libfd3_api.dylib"}:
            raise ValueError(f"{file.name}: unexpected dependency {dep}")
        changes.extend(["-change", dep, "@loader_path/" + name])
    for path in rpaths(file):
        changes.extend(["-delete_rpath", path])
    if file.suffix == ".dylib":
        changes.extend(["-id", "@rpath/" + file.name])
    if changes:
        subprocess.run(["install_name_tool", *changes, file], check=True)
    subprocess.run(["codesign", "--force", "--sign", "-", "--timestamp=none", file], check=True)
    subprocess.run(["codesign", "--verify", "--strict", file], check=True)
    print(output("otool", "-L", file))
    if rpaths(file) or any(d != "@loader_path/" + Path(d).name for d in dependencies(file)):
        raise ValueError(f"Unresolved dependencies: {file}")


def assemble(pure, install, omp, omp_license, destination):
    with TemporaryDirectory() as root:
        stage = Path(root)
        notices = stage / "licenses"
        shutil.copytree(install / "licenses", notices)
        (notices / "libomp").mkdir()
        license_file = next((p for p in sorted(omp.glob("LICENSE*")) if p.is_file()), None)
        if not license_file or "Apache License" not in license_file.read_text():
            raise ValueError(f"Review the libomp license in {omp}")
        shutil.copyfile(license_file, notices / "libomp/LICENSE.txt")
        shutil.copyfile(omp_license, notices / "libomp/LICENSE-openmp.txt")
        (notices / "libomp/NOTICE.txt").write_text(
            "LLVM OpenMP runtime. Modified install name and ad-hoc signature for local loading.\n")
        sources = [install / "bin" / name for name in ("fd3-inspect", "fd3-convert", "faster-drama3")]
        sources.extend([install / "lib/libfd3_api.dylib", omp / "lib/libomp.dylib"])
        for src in sources:
            target = stage / src.name
            shutil.copyfile(src, target)
            target.chmod(0o755)
            relocate(target)
        build(pure, APPLE, stage, notices, destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("pure", "install", "omp", "omp_license", "destination"):
        parser.add_argument(arg, type=Path)
    assemble(**vars(parser.parse_args()))

"""Run this checkout's community benchmark with an installed wheel or FD3_LIBRARY."""
from contextlib import ExitStack
from importlib.metadata import PackageNotFoundError, distribution
import os
from pathlib import Path
import sys


def run(args):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
    from faster_drama3.__main__ import main

    options = ["bench", "-m", "drama-3", "--vram", "4G", "--compact-tower",
               "--positions", "512", "--brief", "--community", "fd3-bench.md"]
    with ExitStack() as stack:
        # The source tree contains the new client, but no native payload.
        use_wheel = not os.environ.get("FD3_LIBRARY") and not any(
            arg in ("-h", "--help", "--library") or arg.startswith("--library=") for arg in args)
        if use_wheel:
            try:
                wheel = distribution("faster-drama3")
            except PackageNotFoundError:
                wheel = None
            name = "fd3_api.dll" if os.name == "nt" else "libfd3_api.so"
            library = wheel and wheel.locate_file("faster_drama3/_bin/" + name)
            if not library or not library.is_file():
                raise SystemExit("Run 'python -m pip install faster-drama3' in this environment "
                                 "or pass --library with the path to a built fd3_api library.")
            if os.name == "nt":
                cuda = wheel.locate_file("nvidia/cu13/bin/x86_64")
                if cuda.is_dir():
                    stack.enter_context(os.add_dll_directory(str(cuda)))
            options.extend(["--library", str(library)])
        return main([*options, *args])


if __name__ == "__main__":
    raise SystemExit(run(sys.argv[1:]))

"""Compare two built SDKs on one idle CUDA GPU. Provide the python/ roots and API libraries."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

from check_laptop import compare


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    paths = {"base": [], "candidate": []}
    sweep = Path(__file__).with_name("laptop_sweep.py")
    device = subprocess.check_output(["nvidia-smi", "-i", args.device, "--query-gpu=uuid",
                                      "--format=csv,noheader"], text=True).strip()
    if not device.startswith("GPU-") or "\n" in device:
        raise ValueError("Select one physical NVIDIA GPU")
    # Keep the read handle open across children (also helps WSL retain mapped pages).
    with args.model.open("rb") as model:
        digest = sha256()
        for block in iter(lambda: model.read(4 << 20), b""):
            digest.update(block)
        for turn, order in enumerate((("base", "candidate"), ("candidate", "base"))):
            for lanes in (1, 2):
                for arm in order:
                    sdk, library = map(Path, getattr(args, arm))
                    if not (sdk / "faster_drama3" / "__init__.py").is_file():
                        raise ValueError(f"Expected a python/ directory: {sdk}")
                    env = dict(os.environ, PYTHONPATH=str(sdk.resolve()), PYTHONDONTWRITEBYTECODE="1",
                               CUDA_VISIBLE_DEVICES=device, PYTHONNOUSERSITE="1")
                    env.pop("FD3_DECODE_BATCH", None)
                    out = args.output / f"{arm}-{lanes}-{turn}"
                    paths[arm].append(out)
                    print(out.name, flush=True)
                    subprocess.run([sys.executable, str(sweep), str(args.model), str(args.voices),
                                    str(out), "--model-sha256", digest.hexdigest(), "--build",
                                    sha256(library.read_bytes()).hexdigest(), "--library",
                                    str(library.resolve()), "--device", device, "--sessions",
                                    str(lanes)], env=env, check=True)
    report = compare(**paths)
    encoded = json.dumps(report, indent=2)
    (args.output / "report.json").write_text(encoded, encoding="utf8")
    print(encoded)
    return bool(report["failures"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("voices", type=Path, help="a.wav, a.txt, b.wav, b.txt")
    parser.add_argument("output", type=Path, help="New output directory")
    for arm in ("base", "candidate"):
        parser.add_argument("--" + arm, nargs=2, metavar=("PYTHON_ROOT", "API_LIBRARY"), required=True)
    parser.add_argument("--device", default="0", help="GPU UUID or physical ordinal")
    raise SystemExit(run(parser.parse_args()))

"""Compare two fresh native sessions, failing closed on inactive SSD paths."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def generate(args):
    from faster_drama3 import Session

    with tempfile.TemporaryDirectory() as tmp, Session(
        args.model, library=args.library
    ) as session:
        session.cuda(positions=512, sessions=1, vram_mib=4096, compact_tower=True)
        previous = 0
        for i, text in enumerate(args.text):
            if i == 1 and args.reference_wav:
                codes = session.encode_wav_bytes(args.reference_wav.read_bytes())
                session.set_references([(args.transcript, codes)])
            trace = Path(tmp) / f"{i}.trace"
            chunks = []
            end = session.speak(text, chunks.append, seed=args.seed, max_frames=240,
                                trace_path=trace)
            lines = trace.read_text(encoding="utf8").splitlines()
            codes = [line.split()[2:12] for line in lines if line.startswith("frame ")]
            stats = [line for line in lines if line.startswith("ssd ")]
            if end.name != "EOS" or not codes or any(len(c) != 10 for c in codes):
                raise RuntimeError(f"incomplete generation at request {i}")
            if sum(map(len, chunks)) != len(codes) * 4096:
                raise RuntimeError("unexpected PCM length")
            if i == 1 and args.reference_wav:
                experts = [dict(item.split("=") for item in line.split()[1:])
                           for line in lines if line.startswith("expert ")]
                pairs = sum(int(row["prompt_pairs"]) for row in experts)
                hits = sum(int(row["prompt_hits"]) for row in experts)
                (Path(args.result) / args.worker).write_text(json.dumps([pairs, hits]))
            if args.worker == "ssd":
                if len(stats) != 1:
                    raise RuntimeError("build with FD3_SSD_LAB and provide a valid pack")
                counters = dict(item.split("=") for item in stats[0].split()[1:])
                if int(counters["reads"]) == 0:
                    raise RuntimeError("no packed demand reads observed")
                demand = int(counters["demand"])
                accounted = sum(int(counters[k]) for k in ("hits", "reads", "correct", "copies"))
                if demand <= previous or demand != accounted:
                    raise RuntimeError(f"inactive or inconsistent cache at request {i}")
                policy = int(os.getenv("FD3_SSD_MAPPED", "0"))
                if policy != int(counters["policy"]):
                    raise RuntimeError("unexpected mapped policy")
                slots = int(counters["slots"])
                map_slots = int(counters["map_slots"])
                budget = int(os.getenv("FD3_SSD_MIB", "512")) << 20
                row_bytes = 3 * 589824
                preferred = int(os.getenv("FD3_SSD_DIRECT_ROWS", "0"))
                if policy and preferred:
                    expected = min(max(256, preferred), budget // row_bytes - 1,
                                   int(counters["layers"]) * 256)
                    if slots != expected:
                        raise RuntimeError("requested direct tier did not take effect")
                if (slots + map_slots + 1) * row_bytes > budget:
                    raise RuntimeError("row payload exceeds host budget")
                if int(counters["used"]) > slots or int(counters["map_used"]) > map_slots:
                    raise RuntimeError("row count exceeds allocation")
                lazy = int(os.getenv("FD3_SSD_VERIFY_ON_USE", "0"))
                checked = int(counters["verified"])
                full = int(counters["layers"]) * 256
                if (int(counters["on_use"]) != lazy or not 0 < checked <= full
                        or (not lazy and checked != full)):
                    raise RuntimeError("unexpected verification coverage")
                if policy == 3:
                    queues = [line for line in lines if line.startswith("trim_queue ")]
                    if len(queues) != 1 or " errors=0 " not in queues[0]:
                        raise RuntimeError("asynchronous trim failed or missing")
                previous = demand
                print(stats[0], file=sys.stderr)
            elif stats:
                raise RuntimeError("SSD enabled in reference")
            out = Path(args.result) / f"{args.worker}-{i}"
            out.with_suffix(".json").write_text(json.dumps([end.name, codes, list(map(len, chunks))]))
            out.with_suffix(".pcm").write_bytes(b"".join(chunks))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("pack", type=Path)
    parser.add_argument("text", nargs="+")
    parser.add_argument("--library", required=True)
    parser.add_argument("--dll-dir", type=Path, help="additional Windows runtime libraries")
    parser.add_argument("--shared", action="store_true",
                        help="share the host budget with asynchronously trimmed GGUF rows")
    parser.add_argument("--reference-wav", type=Path,
                        help="switch to a WAV reference after one calibration request")
    parser.add_argument("--transcript", help="text of the reference recording")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--worker", choices=["mapped", "ssd"], help=argparse.SUPPRESS)
    parser.add_argument("--result", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.reference_wav or args.transcript is not None:
        if not args.reference_wav or not (args.transcript or "").strip() or len(args.text) < 2:
            parser.error("reference testing requires WAV, transcript and at least two requests")
    if args.worker:
        if args.dll_dir:
            with os.add_dll_directory(args.dll_dir.resolve(strict=True)):
                generate(args)
        else:
            generate(args)
        return
    # Set variables before DLL initialization, including on mixed CRT builds.
    with tempfile.TemporaryDirectory() as tmp:
        for mode in ("mapped", "ssd"):
            env = os.environ.copy()
            env.pop("FD3_SSD_DIR", None)
            env.pop("FD3_SSD_MAPPED", None)
            if mode == "mapped":
                env.pop("FD3_SSD_PREFIX", None)
            if mode == "ssd":
                if args.shared:
                    env["FD3_SSD_MAPPED"] = "3"
                env["FD3_SSD_DIR"] = str(args.pack.resolve(strict=True))
            subprocess.run([sys.executable, *sys.argv, "--worker", mode, "--result", tmp],
                           env=env, check=True)
        if args.reference_wav and os.getenv("FD3_SSD_PREFIX") == "1":
            control, trial = (json.loads((Path(tmp) / name).read_text()) for name in ("mapped", "ssd"))
            if trial[0] <= control[0] or trial[1] <= control[1]:
                raise RuntimeError("no additional prefix pairs or hits on the frozen expert bank")
        for i in range(len(args.text)):
            for ext in ("json", "pcm"):
                a, b = (Path(tmp) / f"{mode}-{i}.{ext}" for mode in ("mapped", "ssd"))
                if a.read_bytes() != b.read_bytes():
                    raise RuntimeError(f"mismatch in request {i} ({ext})")
    print("Exact codes, EOS, packet lengths and PCM:", len(args.text), "requests")


if __name__ == "__main__":
    main()

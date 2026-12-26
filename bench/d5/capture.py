"""Record clean, single-request CUDA histories. Run with PYTHONPATH=python:bench."""
import argparse
import hashlib
import json
import wave
from dataclasses import asdict
from pathlib import Path

from codebook import read
from faster_drama3 import Session


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("text")
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--seed", default=17, type=int)
    parser.add_argument("--budget", default=4096, type=int)
    parser.add_argument("--limit", default=320, type=int)
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    trace = out / "native.trace"
    pcm = bytearray()
    with Session(args.model, library=args.library) as session:
        plan = session.cuda(positions=384, vram_mib=args.budget, compact_tower=args.compact)
        print(plan, flush=True)
        finish = session.speak(args.text, pcm.extend, seed=args.seed, max_frames=args.limit,
                               sampling="standard", temperature=.7, top_k=30, top_p=.7,
                               trace_path=trace)
    with wave.open(str(out / "output.wav"), "wb") as wav:
        wav.setparams((1, 2, 44100, 0, "NONE", "NONE"))
        wav.writeframes(pcm)
    with trace.open() as stream:
        record = read(stream, allow_limit=True)
    if len(pcm) != 4096 * len(record["frames"]) or record["reused"]:
        raise ValueError("incomplete or prefix-reused history")
    meta = dict(plan=asdict(plan), seed=args.seed, text=args.text,
                library_sha256=hashlib.sha256(args.library.read_bytes()).hexdigest(),
                finish=finish.name, frames=len(record["frames"]),
                pcm_sha256=hashlib.sha256(pcm).hexdigest())
    print(meta)
    (out / "record.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                     encoding="utf-8")


if __name__ == "__main__":
    main()

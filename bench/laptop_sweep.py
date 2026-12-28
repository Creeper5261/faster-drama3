"""Run once per build and lane count in a fresh process, against an idle GPU."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from threading import Barrier, Event, Thread
from time import perf_counter

from faster_drama3 import cuda_pool
from session_sweep import VARIED, trial


@contextmanager
def monitor(device):
    samples, ready = [], Event()
    command = ["nvidia-smi", "-i", device, "--query-gpu=memory.used",
               "--format=csv,noheader,nounits", "-lms", "100"]
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as proc:
        def read():
            for line in proc.stdout:
                if line.strip().isdigit():
                    samples.append((perf_counter(), int(line)))
                    if len(samples) >= 6:
                        ready.set()

        reader = Thread(target=read)
        reader.start()
        try:
            if not ready.wait(10):
                raise RuntimeError("No GPU memory samples. Check --device and nvidia-smi")
            yield samples
        finally:
            proc.terminate()
            proc.wait()
            reader.join()


def run(args):
    n = args.sessions
    if args.repeat < 1:
        raise ValueError("Repeat must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    voices = {}
    for name in ("a", "b"):
        audio = (args.voices / (name + ".wav")).read_bytes()
        text = (args.voices / (name + ".txt")).read_text(encoding="utf-8-sig").strip()
        voices[name] = audio, text
    if voices["a"][0] == voices["b"][0]:
        raise ValueError("Provide two different WAVs")
    inputs = dict(model=args.model_sha256.strip(), cases=VARIED[:6], repeat=args.repeat,
                  voices=[sha256(w + t.encode()).hexdigest() for w, t in voices.values()])
    with monitor(args.device) as samples:
        result = dict(inputs=inputs, build=args.build, sessions=n, samples=samples,
                      batch=os.getenv("FD3_DECODE_BATCH"), begin=perf_counter(), phases={})
        with cuda_pool(args.model, library=args.library, positions=512, sessions=n,
                       compact_tower=True, vram_mib=4096) as pool, ThreadPoolExecutor(n) as workers:
            result["placement"] = pool.state()["placement"]
            print(result["placement"], flush=True)

            def wave(jobs):
                barrier = Barrier(n)
                futures = [workers.submit(trial, pool, case, barrier, cases=VARIED,
                                          voice=voice, max_frames=320) for case, voice in jobs]
                return [dict(f.result(), voice=voice) for f, (_, voice) in zip(futures, jobs)]

            patterns = {"plain": ["default"], "icl": ["a"], "switch": "abbaab"}
            for mode, pattern in patterns.items():
                if mode == "icl":
                    for name, pair in voices.items():
                        pool.register_voice(name, *pair)
                warm = wave([(4 + j, pattern[-1 - j % len(pattern)])
                             for j in range(n)])
                before = pool.state()["prefix_cache"]
                rows = []
                for i in range(0, 6 * args.repeat, n):
                    rows.extend(wave([(j % 6, pattern[j % len(pattern)])
                                      for j in range(i, i + n)]))
                result["phases"][mode] = dict(warm=warm, rows=rows, before=before,
                                               after=pool.state()["prefix_cache"])
                print(mode, len(rows), flush=True)
                (args.output / "partial.json").write_text(json.dumps(result), encoding="utf8")
    (args.output / "run.json").write_text(json.dumps(result), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("voices", type=Path, help="Directory with a.wav, a.txt, b.wav, b.txt")
    parser.add_argument("output", type=Path)
    parser.add_argument("--model-sha256", required=True, help="Compute once before the suite")
    parser.add_argument("--build", required=True)
    parser.add_argument("--library", required=True)
    parser.add_argument("--device", default="0", help="Physical nvidia-smi GPU ID")
    parser.add_argument("--sessions", type=int, choices=(1, 2), required=True)
    parser.add_argument("--repeat", type=int, default=1)
    run(parser.parse_args())

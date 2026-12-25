"""Generate WAV from a local Drama-3 GGUF with its embedded HF tokenizer."""
import argparse
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import wave

from tokenizers import Tokenizer


def prompt(tokenizer, text):
    if not text.strip() or "<|" in text:
        raise ValueError("expected nonempty plain text without control tokens")
    template = ("<|im_start|>system\nconvert the provided text to speech<|im_end|>\n"
                "<|im_start|>user\n<|speaker:0|> " + text +
                "<|im_end|>\n<|im_start|>assistant\n<|voice|>")
    return tokenizer.encode(template, add_special_tokens=False).ids


def check_tokenizer(tokenizer):
    for symbol, expected in [("im_start", 248045), ("im_end", 248046),
                             ("speaker:0", 248083), ("voice", 248081),
                             ("semantic:0", 248099), ("semantic:4095", 252194)]:
        if tokenizer.token_to_id(f"<|{symbol}|>") != expected:
            raise ValueError("incompatible tokenizer")

def tokenizer_for(build, model):
    blob = subprocess.check_output([build / "fd3-inspect", model, "--tokenizer"])
    tokenizer = Tokenizer.from_str(blob.decode("utf-8"))
    check_tokenizer(tokenizer)
    return tokenizer


def receive(pipe, n):
    data = pipe.read(n)
    if len(data) != n:
        raise RuntimeError("incomplete PCM stream")
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("text", nargs="+")
    parser.add_argument("--build", type=Path, default=Path("build-win" if os.name == "nt" else "build"))
    parser.add_argument("--output", type=Path, required=True, help="new directory for WAV and traces")
    parser.add_argument("--fingerprint", action="store_true", help="hash the whole file before generation")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--max-frames", type=int, default=320)
    args = parser.parse_args()
    if not (0 <= args.seed < 2**32 and 1 <= args.max_frames <= 4096):
        parser.error("seed must be uint32 and frame limit must be 1..4096")
    tokenizer = tokenizer_for(args.build, args.model)
    prompts = [prompt(tokenizer, text) for text in args.text]
    args.output.mkdir(parents=True)
    if args.fingerprint:
        digest = hashlib.sha256()
        with args.model.open("rb") as f:
            for chunk in iter(lambda: f.read(2**22), b""):
                digest.update(chunk)
        (args.output / "model.sha256").write_text(digest.hexdigest() + "\n", encoding="ascii")
    command = [args.build / "fd3", args.model, args.output / "trace.txt"]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as worker:
        for i, ids in enumerate(prompts):
            line = " ".join(map(str, [args.seed, args.max_frames, *ids]))
            worker.stdin.write((line + "\n").encode())
            worker.stdin.flush()
            path = args.output / f"{i:03}.wav"
            samples = 0
            with wave.open(str(path), "wb") as wav, path.with_suffix(".pcm").open("wb") as raw:
                wav.setparams((1, 2, 44100, 0, "NONE", ""))
                while True:
                    count, = struct.unpack("<i", receive(worker.stdout, 4))
                    if count <= 0:
                        break
                    if count > 8 * 2048 or count % 2048:
                        raise RuntimeError("invalid block")
                    data = receive(worker.stdout, count * 2)
                    raw.write(data)
                    wav.writeframesraw(data)
                    samples += count
            if not samples:
                raise RuntimeError("no audio")
            print(path, samples // 2048, "eos" if count == 0 else "length", flush=True)
        worker.stdin.close()
        if worker.wait():
            raise RuntimeError("generator failed")


if __name__ == "__main__":
    main()

"""Bounded local synthesis. Each completed WAV has a receipt for safe retries."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from hashlib import sha256
from http.client import HTTPException
from itertools import chain
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import wave

from . import _bundle, _tools
from ._client import speak
from ._protocol import Problem, parse_json


def configure(commands):
    parser = commands.add_parser("batch", help="Synthesize UTF-8 lines or JSONL objects to numbered WAVs")
    _tools.options(parser)
    parser.add_argument("source", type=Path, help="Text file or .jsonl with one speech input per line")
    parser.add_argument("-o", "--output-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true",
                        help="Reuse verified output for unchanged lines, runtime and voices")
    parser.set_defaults(handler=run)


def _identity(args, state):
    if args.port is not None:
        return _tools.generation_id(state)
    path = Path(args.model).resolve()
    info = path.stat()
    files = []
    if args.voices_dir:
        for voice in sorted(Path(args.voices_dir).iterdir()):
            if voice.is_file() and voice.suffix.lower() in (".txt", ".wav"):
                files.append((voice.name, _digest(voice)))
    library = args.library or os.environ.get("FD3_LIBRARY") or _bundle.library()
    sources = sorted(Path(__file__).parent.glob("*.py"))
    # Unresolved system library names are only trusted within this instance.
    if library and Path(library).is_file() and sources:
        build = [_digest(Path(library)), *map(_digest, sources)]
    elif state is None:
        return None
    else:
        build = state["instance_id"]
    return [str(path), info.st_size, info.st_mtime_ns, args.device, args.compact_tower, args.positions, build, files]


def _digest(path):
    digest = sha256()
    with path.open("rb") as stream:
        while data := stream.read(65536):
            digest.update(data)
    return digest.hexdigest()


def _job(args, raw):
    if args.source.suffix.lower() == ".jsonl":
        item = parse_json(raw)
        allowed = {"input", "voice", "seed", "references", "max_frames", "temperature", "top_k", "top_p"}
        if "input" not in item or item.keys() - allowed:
            raise ValueError("Expected input and only supported speech settings")
    else:
        item = {"input": raw.decode("utf-8").strip()}
    return {"voice": args.voice, "seed": args.seed, "temperature": 0.7, "top_p": 0.7, "top_k": 30, **item}


class _GenerationChanged(ValueError):
    pass


def _unchanged(port, version):
    try:
        current = _tools.generation_id(_tools._health(port))
    except (OSError, ValueError, HTTPException) as exc:
        raise _GenerationChanged("Cannot confirm server identity during batch") from exc
    if current != version:
        raise _GenerationChanged("Server or voice registry changed during batch")


def _inspect(args, identity, index, raw):
    path = args.output_dir / f"{index:06d}.wav"
    receipt = path.with_suffix(".json")
    item = _job(args, raw)
    key = json.dumps([identity, item], allow_nan=False, sort_keys=True).encode()
    fingerprint = sha256(key).hexdigest()
    if path.is_symlink() or receipt.is_symlink():
        raise FileExistsError("Unexpected output link")
    if path.exists() or receipt.exists():
        if args.resume and path.is_file() and receipt.is_file():
            prior = parse_json(receipt.read_bytes())
            if prior.get("job") == fingerprint and prior.get("sha256") == _digest(path):
                return path, receipt, fingerprint, None
        raise FileExistsError("Output exists or changed. Use --resume for a matching receipt or a new directory")
    return path, receipt, fingerprint, item


def _completed_lines(args, file):
    # Only a local, fingerprinted build can be checked without a live endpoint.
    if not args.resume or args.port is not None or not args.output_dir.is_dir() or not file.seekable():
        return []
    try:
        identity = _identity(args, None)
        if identity is None:
            return []
        matches = []
        for index, line in _lines(file):
            _, _, _, item = _inspect(args, identity, index, line)
            if item is not None:
                return []
            matches.append(index)
        return matches
    except (OSError, ValueError, Problem):
        # Let the regular per-line path diagnose the error and finish other lines.
        return []
    finally:
        file.seek(0)


def _one(args, port, identity, version, index, raw):
    try:
        path, receipt, fingerprint, item = _inspect(args, identity, index, raw)
        if item is None:
            _unchanged(port, version)
            return dict(line=index, status="reused", file=path.name)

        with TemporaryDirectory(dir=args.output_dir) as folder:
            output = Path(folder) / path.name
            with wave.open(str(output), "wb") as wav:
                wav.setparams((1, 2, 44100, 0, "NONE", ""))
                try:
                    metrics = speak(port, item.pop("input"), item.pop("seed"), item.pop("voice"),
                                    args.timeout, options=item, sink=wav.writeframesraw, complete=True)
                finally:
                    # Removing a voice can itself cause the speech request to fail.
                    _unchanged(port, version)
            row = dict(line=index, status="saved", file=path.name, samples=metrics["samples"],
                       first_ms=metrics["first_ms"], wall_ms=metrics["wall_ms"])
            meta = Path(folder) / receipt.name
            meta.write_text(json.dumps(dict(row, job=fingerprint, sha256=_digest(output))), encoding="utf-8")
            os.link(output, path)
            try:
                os.link(meta, receipt)
            except OSError as exc:
                raise OSError(f"{path.name} saved without its receipt. Preserve it and retry in a new directory") from exc
            return row
    except _GenerationChanged as exc:
        return dict(line=index, status="failed", error=str(exc), aborted=True)
    except (OSError, ValueError, HTTPException, Problem, wave.Error) as exc:
        return dict(line=index, status="failed", error=str(exc))


def _lines(file):
    for i, raw in enumerate(file, 1):
        if i == 1:
            raw = raw.removeprefix(b"\xef\xbb\xbf")
        if raw.strip():
            yield i, raw


def _check_removed_lines(directory, file):
    # A blank or deleted line never reaches _inspect, even on a fully cached run.
    previous = {p.stem for p in directory.glob("*.json")
                if len(p.stem) >= 6 and p.stem.isdecimal() and not p.is_symlink() and p.is_file()}
    if not previous:
        return
    previous.difference_update(f"{index:06d}" for index, _ in _lines(file))
    file.seek(0)
    for stem in sorted(previous):
        path = directory / f"{stem}.wav"
        if path.is_file():
            try:
                receipt = parse_json(path.with_suffix(".json").read_bytes())
            except Problem:
                continue
            if receipt.get("file") == path.name and "job" in receipt:
                raise FileExistsError(f"{path.name} has no matching script line. Use a new output directory")


def run(args):
    _tools.check(args)
    counts = dict(saved=0, reused=0, failed=0)
    with args.source.open("rb") as file:
        if args.resume and file.seekable():
            _check_removed_lines(args.output_dir, file)
        if matches := _completed_lines(args, file):
            counts["reused"] = len(matches)
            for index in matches:
                print(json.dumps(dict(line=index, status="reused", file=f"{index:06d}.wav")))
            print(json.dumps(dict(summary=counts)))
            return 0
        jobs = _lines(file)
        first = next(jobs, None)
        if first is None:
            raise ValueError("Expected at least one nonblank line")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with _tools.endpoint(args) as (port, state, _):
            identity = _identity(args, state)
            version = _tools.generation_id(state)
            clients = min(args.clients, _tools._capacity(state))
            with ThreadPoolExecutor(max_workers=clients) as executor:
                pending = set()
                items = chain([first], jobs)
                while True:
                    while len(pending) < clients and (job := next(items, None)) is not None:
                        pending.add(executor.submit(_one, args, port, identity, version, *job))
                    if not pending:
                        break
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for task in done:
                        result = task.result()
                        if result.get("aborted"):
                            # Drain in-flight calls, but never enqueue another line for this version.
                            items = iter(())
                        counts[result["status"]] += 1
                        print(json.dumps(result), flush=True)
    print(json.dumps(dict(summary=counts)))
    return int(counts["failed"] > 0)

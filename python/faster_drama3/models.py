"""Inspect local Drama-3 weights or explicitly fetch a pinned community conversion."""

from hashlib import sha256
from http.client import HTTPException
import os
from pathlib import Path
from shutil import disk_usage
import stat
import sys
from time import monotonic
from urllib.request import HTTPRedirectHandler, Request, build_opener

from . import Session


CARD = "https://huggingface.co/Jmica/Drama-3-GGUF"
REVISION = "060acc8e5d9e5d16baf647c775dfe1a1438f5f35"
FILE = "drama-3-backbone-8bit-experts-Q4_K_S.gguf"
SIZE = 24603394560
DIGEST = "4ffc1028e0133497a551c5661a6b709639c4ac0da38b8d421ee51f52ab4b0574"
CHUNK = 4 * 1024 * 1024


class _HTTPS(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.lower().startswith("https://"):
            raise ValueError("Refusing non-HTTPS model redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _digest(file):
    file.seek(0)
    digest = sha256()
    while data := file.read(CHUNK):
        digest.update(data)
    return digest.hexdigest()


def _download(file, url, directory):
    start = file.seek(0, os.SEEK_END)
    if start > SIZE:
        raise ValueError("Oversized partial download. Use a new destination")
    if start == SIZE:
        return
    remaining = SIZE - start
    free = disk_usage(directory).free
    if free < remaining:
        raise OSError(f"Need {remaining:,} more bytes for the model, only {free:,} available. "
                      "Choose another destination or reuse a compatible GGUF")
    request = Request(url, headers={"Range": f"bytes={start}-", "Accept-Encoding": "identity"})
    try:
        with build_opener(_HTTPS).open(request, timeout=60) as response:
            if response.status == 206:
                if response.headers.get("Content-Range") != f"bytes {start}-{SIZE-1}/{SIZE}":
                    raise ValueError("Unexpected byte range. Partial download retained")
            elif response.status != 200 or start:
                raise ValueError("Source refused resume. Partial download retained")
            length = response.headers.get("Content-Length")
            if length is not None and int(length) != SIZE - start:
                raise ValueError("Unexpected download length")
            last = 0
            while file.tell() < SIZE:
                amount = min(CHUNK, SIZE - file.tell())
                data = response.read(amount)
                if not data or len(data) > amount:
                    raise OSError("Unexpected end or size of model download")
                file.write(data)
                if monotonic() - last >= 5:
                    print(f"Downloaded {file.tell() / SIZE:.1%}", file=sys.stderr, flush=True)
                    last = monotonic()
    except (HTTPException, OSError) as exc:
        raise OSError(f"Download interrupted ({type(exc).__name__}). Repeat to resume") from exc


def _lock(file):
    file.seek(0)
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        raise OSError("Cannot lock partial file. Check for another download") from exc


def fetch(path, *, mirror=False):
    """Only publish a complete, digest-verified file. Never replace user weights."""
    path = Path(path)
    if path.is_symlink():
        raise ValueError("Use a regular destination path")
    if path.exists():
        if path.is_file() and path.stat().st_size == SIZE:
            with path.open("rb") as file:
                if _digest(file) == DIGEST:
                    return "verified existing"
        raise FileExistsError("Different destination already exists. Use another name")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + "." + DIGEST[:12] + ".part")
    if partial.is_symlink() or (partial.exists() and not partial.is_file()):
        raise ValueError("Invalid partial download path")
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    with os.fdopen(os.open(partial, flags, 0o600), "r+b") as file:
        _lock(file)
        identity = os.fstat(file.fileno())
        if not stat.S_ISREG(identity.st_mode) or identity.st_nlink != 1:
            raise ValueError("Expected a private regular partial file")
        source = CARD.replace("huggingface.co", "hf-mirror.com") if mirror else CARD
        _download(file, f"{source}/resolve/{REVISION}/{FILE}", path.parent)
        file.flush()
        os.fsync(file.fileno())
        if file.tell() != SIZE or _digest(file) != DIGEST:
            raise ValueError("Model digest mismatch. Partial retained for inspection. Choose a new destination")
        if not os.path.samestat(identity, partial.lstat()):
            raise ValueError("Partial file changed during download")
        # link() is atomic and fails if another process created the destination.
        os.link(partial, path)
    if os.path.samestat(identity, partial.lstat()):
        partial.unlink()
    return "downloaded"


def check(path, library=None, verify=False):
    path = Path(path)
    if not path.is_file():
        raise ValueError("Expected a GGUF file. Run 'fd3 model info' for the supported download")
    with path.open("rb") as file:
        if file.read(4) != b"GGUF":
            raise ValueError("Expected GGUF weights. Check for an HTML error page or Git LFS pointer")
        if verify and (path.stat().st_size != SIZE or _digest(file) != DIGEST):
            raise ValueError("Does not match the pinned V2 community GGUF. Omit --verify for custom weights")
    # Let the native model loader validate the complete tensor inventory and tokenizer.
    with Session(path, library=library) as session:
        rows = session.prompt_rows("Hello.")
    print(f"Native loader and tokenizer OK ({rows} prompt rows). Run 'fd3 bench -m MODEL' for generation")


def configure(commands):
    model = commands.add_parser("model", help="Inspect or download weights")
    sub = model.add_subparsers(dest="action", required=True)
    sub.add_parser("info", help="Show source, license and hash without network access")
    verify = sub.add_parser("check", help="Test native loading of an existing single-file GGUF")
    verify.add_argument("path", type=Path)
    verify.add_argument("--library")
    verify.add_argument("--verify", action="store_true", help="Also require the pinned V2 SHA-256")
    download = sub.add_parser("fetch", help="Download the pinned Jmica V2 GGUF. Repeat to resume")
    download.add_argument("path", type=Path, help="Destination GGUF file")
    download.add_argument("--mirror", action="store_true", help="Use hf-mirror.com instead of Hugging Face")
    model.set_defaults(handler=run)


def run(args):
    if args.action == "check":
        return check(args.path, args.library, args.verify)
    print(f"Community conversion for audio.cpp (complete 256 experts). See {CARD}\n"
          f"Fish Audio Community License v1.0 applies to the model. Review the terms before use.\n"
          f"{CARD}/resolve/{REVISION}/{FILE}\n{SIZE} bytes, SHA-256 {DIGEST}", flush=True)
    if args.action == "fetch":
        print(fetch(args.path, mirror=args.mirror), args.path)
    else:
        print("Use an existing compatible GGUF or run 'fd3 model fetch drama3.gguf'")

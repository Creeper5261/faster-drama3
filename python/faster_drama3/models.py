"""Manage local Drama-3 models. Registry entries never own model files."""

from hashlib import sha256
from http.client import HTTPException
from urllib.error import HTTPError
import json
import os
from pathlib import Path
import re
from shutil import disk_usage
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from urllib.request import HTTPRedirectHandler, Request, build_opener


from . import _bundle

REPO = "dat218/faster-drama3-GGUF"
REVISION = "0f31f7a20aa51bfa7c1fc16432972ef7998f8bb6"
FILE = "drama3-Q4_K.gguf"
SIZE = 24615863136
DIGEST = "10834600dded71f04ed6f2c48eaa4c62cf529e06469c7a4b72428c02c46dfc5a"
CARD = f"https://huggingface.co/{REPO}"
TERMS = {
    "LICENSE": "733a32442087acbda12ecafe8e71eb8ee5890c89b50ce7ac4ea3777faa3c823e",
    "Notice": "8782eb5c502699aafc63a6b826d69350544d723e96cf46d0a2c3129af9a22210",
}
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


def _hub_token():
    explicit = os.getenv("HF_TOKEN")
    if explicit:
        return explicit.strip()
    if os.getenv("HF_HUB_DISABLE_IMPLICIT_TOKEN", "").upper() in {"1", "ON", "YES", "TRUE"}:
        return None
    # Optional integration only. Standalone builds need no Hub SDK.
    try:
        from huggingface_hub import get_token
    except ImportError:
        return None
    return get_token()


def _open(url, **headers):
    token = _hub_token() if url.startswith("https://huggingface.co/") else None
    opener = build_opener(_HTTPS)
    while True:
        request = Request(url, headers={"Accept-Encoding": "identity", **headers})
        if token:
            # Signed CDN redirects must never receive the user's Hub credentials.
            request.add_unredirected_header("Authorization", "Bearer " + token)
        try:
            return opener.open(request, timeout=60)
        except HTTPError as exc:
            exc.close()
            if exc.code not in (401, 403):
                raise
            if not token or not url.startswith(f"{CARD}/resolve/"):
                raise ValueError(f"HTTP {exc.code} downloading the model. Check {CARD} and your network.") from None
            # A stale local login must not block the public download. Retry once anonymously.
            token = None


def _terms(path):
    """Deliver the original agreement and change notice without replacing local files."""
    folder = path.parent / (path.name + ".license")
    if folder.is_symlink():
        raise ValueError("Refusing linked license directory")
    folder.mkdir(exist_ok=True)
    for name, digest in TERMS.items():
        target = folder / name
        if target.is_symlink():
            raise ValueError("Refusing linked license file")
        if not target.exists():
            with _open(f"{CARD}/resolve/{REVISION}/{name}") as response:
                data = response.read(65537)
            if len(data) > 65536 or sha256(data).hexdigest() != digest:
                raise ValueError(f"Invalid {name} from model repository")
            with TemporaryDirectory(dir=folder) as stage:
                tmp = Path(stage) / name
                tmp.write_bytes(data)
                os.link(tmp, target)
        if not target.is_file() or target.stat().st_size > 65536 or sha256(target.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Existing {name} differs from the distribution. Kept unchanged")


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
    try:
        with _open(url, Range=f"bytes={start}-") as response:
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
        raise OSError("Cannot lock file. Check for another model operation") from exc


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
    if mirror:
        raise ValueError("Use the official Hub endpoint for the licensed base model")
    _terms(path)
    partial = path.with_name(path.name + "." + DIGEST[:12] + ".part")
    if partial.is_symlink() or (partial.exists() and not partial.is_file()):
        raise ValueError("Invalid partial download path")
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    with os.fdopen(os.open(partial, flags, 0o600), "r+b") as file:
        _lock(file)
        identity = os.fstat(file.fileno())
        if not stat.S_ISREG(identity.st_mode) or identity.st_nlink != 1:
            raise ValueError("Expected a private regular partial file")
        _download(file, f"{CARD}/resolve/{REVISION}/{FILE}", path.parent)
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


_NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}")


def _registry():
    home = os.environ.get("FD3_HOME")
    return (Path(home).expanduser() if home else Path.home() / ".faster-drama3") / "models.json"


def _hub_file():
    """Only consider the pinned snapshot or its content-addressed blob."""
    cache = Path(os.getenv("XDG_CACHE_HOME", "~/.cache")).expanduser()
    home = Path(os.getenv("HF_HOME", cache / "huggingface")).expanduser()
    hub = Path(os.getenv("HF_HUB_CACHE") or os.getenv("HUGGINGFACE_HUB_CACHE") or home / "hub")
    repo = hub.expanduser() / ("models--" + REPO.replace("/", "--"))
    for file in (repo / "snapshots" / REVISION / FILE, repo / "blobs" / DIGEST):
        if file.is_file() and file.stat().st_size == SIZE:
            return file.resolve()


def _destination(name):
    return _registry().parent.absolute() / "models" / (name + ".gguf")


def pull(*, output=None, mirror=False):
    """Register the pinned GGUF in place. Explicit output bypasses discovery."""
    name = "drama-3"
    entries = _read()
    existing = False
    if output is not None:
        path = Path(output).absolute()
    elif name in entries:
        path = Path(entries[name])
        existing = True
    else:
        path = _destination(name)
        if not path.exists():
            cached = _hub_file()
            if cached:
                path, existing = cached, True
    _available(entries, name, path.resolve())
    if existing:
        if not path.is_file():
            raise ValueError("Missing model. Check the cache or run 'fd3 model remove drama-3'")
        with path.open("rb") as file:
            if path.stat().st_size != SIZE or _digest(file) != DIGEST:
                raise FileExistsError("Existing model differs from the pinned GGUF. Kept unchanged")
    else:
        fetch(path, mirror=mirror)
    path = path.resolve(strict=True)
    _update(name, path)
    return path


def _read():
    path = _registry()
    if path.is_symlink():
        raise ValueError(f"Invalid registry path: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except ValueError as exc:
        raise ValueError(f"Invalid registry: {path}") from exc
    if not isinstance(data, dict) or not all(
        _NAME.fullmatch(k) and isinstance(v, str) and Path(v).is_absolute() for k, v in data.items()
    ):
        raise ValueError(f"Invalid registry: {path}")
    return data


def resolve_model(model):
    """Only bare, non-existing names can refer to a registered model."""
    raw = os.fspath(model)
    if not isinstance(raw, str) or not _NAME.fullmatch(raw) or os.path.lexists(raw):
        return raw
    path = _read().get(raw)
    if path is None:
        return raw
    if not Path(path).is_file():
        raise ValueError(f"Missing model for {raw}: {path}. Remove the registration and import again")
    return path


def _validate_name(name):
    if not _NAME.fullmatch(name):
        raise ValueError("Use a model name of 1-64 letters, digits, - or _, starting with a letter or digit")


def _available(entries, name, path):
    if name in entries and Path(entries[name]) != path:
        raise ValueError(f"Model name already registered. Choose another name or run 'fd3 model remove {name}'")


def _update(name, path=None):
    registry = _registry()
    registry.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Serialize the short read-modify-publish section only. Readers see a complete file.
    with registry.with_suffix(".lock").open("a+b") as lock:
        _lock(lock)
        entries = _read()
        if path is None:
            if name not in entries:
                raise ValueError(f"Unknown model name: {name}")
            del entries[name]
        else:
            _available(entries, name, path)
            entries[name] = str(path)
        with TemporaryDirectory(dir=registry.parent) as directory:
            tmp = Path(directory) / registry.name
            tmp.write_text(json.dumps(entries, indent=2, sort_keys=True), encoding="utf-8")
            os.replace(tmp, registry)


def _tool(name):
    # Embedded Windows launchers set sys.executable to the launcher itself.
    # Avoid searching the current working directory implicitly on Windows.
    filename = name + (".exe" if os.name == "nt" else "")
    override = os.environ.get(name.upper().replace("-", "_") + "_PATH")
    if override:
        if not Path(override).is_absolute() or not Path(override).is_file():
            raise FileNotFoundError(f"Expected absolute executable path for {filename}")
        return override
    folders = [_bundle.BIN, Path(sys.executable).parent, *map(Path, os.get_exec_path())]
    for folder in folders:
        candidate = folder / filename
        if folder.is_absolute() and candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    raise FileNotFoundError(f"Install {filename} alongside fd3 or put it on PATH")


def generate(args):
    """Forward sampling and output options to the native CLI unchanged."""
    exe = _tool("faster-drama3")
    return subprocess.run([exe, "-m", resolve_model(args.model), *args.options],
                          **_bundle.cli_options(exe)).returncode


def check(path, library=None, verify=False):
    from .session import Session

    path = Path(resolve_model(path))
    if not path.is_file():
        raise ValueError("Expected a GGUF file. Run 'fd3 model info' for the supported download")
    with path.open("rb") as file:
        if file.read(4) != b"GGUF":
            raise ValueError("Expected GGUF weights. Check for an HTML error page or Git LFS pointer")
        if verify and (path.stat().st_size != SIZE or _digest(file) != DIGEST):
            raise ValueError("Does not match the pinned base GGUF. Omit --verify for custom weights")
    # Let the native model loader validate the complete tensor inventory and tokenizer.
    with Session(path, library=library) as session:
        rows = session.prompt_rows("Hello.")
    print(f"Native loader and tokenizer OK ({rows} prompt rows). Run 'fd3 bench -m MODEL' for generation")


def configure(commands):
    cli = commands.add_parser("generate", allow_abbrev=False, help="Generate with a model name or path",
                              usage="fd3 generate -m MODEL -t TEXT -o OUTPUT.wav [options]",
                              description="Forward other arguments to faster-drama3. See faster-drama3 --help")
    cli.add_argument("-m", "--model", required=True, help="Registered name or GGUF path")
    cli.set_defaults(handler=generate)
    model = commands.add_parser("model", help="Manage local weights and registered names",
                                description="Names are stored under FD3_HOME (default ~/.faster-drama3). "
                                            "Existing paths take priority over names.")
    sub = model.add_subparsers(dest="action", required=True)
    sub.add_parser("info", help="Show source, license and hash without network access")
    verify = sub.add_parser("check", help="Test native loading of an existing single-file GGUF")
    verify.add_argument("path", type=Path)
    verify.add_argument("--library")
    verify.add_argument("--verify", action="store_true", help="Also require the pinned SHA-256")
    download = sub.add_parser("fetch", help="Download the pinned GGUF. Repeat to resume")
    download.add_argument("path", type=Path, help="Destination GGUF file")
    download.add_argument("--mirror", action="store_true", help="Only the official Hub endpoint is supported")
    listing = sub.add_parser("list", help="Show local model names and paths")
    listing.add_argument("--json", action="store_true")
    remove = sub.add_parser("remove", help="Forget a name without deleting weights")
    remove.add_argument("name")
    register = sub.add_parser("import", help="Register a GGUF or convert an official checkpoint directory")
    register.add_argument("path", type=Path)
    register.add_argument("--name", default="drama-3", help="Local name (default: drama-3)")
    register.add_argument("--library")
    register.add_argument("--experts", choices=("q4_k", "q8_0"), help="Routed expert format for conversion (default: q4_k)")
    register.add_argument("--resume", action="store_true", help="Enable checkpoints from the first conversion. Repeat to resume")
    register.add_argument("-o", "--output", type=Path, help="Converted GGUF path (default: FD3_HOME/models/NAME.gguf)")
    pull = sub.add_parser("pull", help="Download, verify and register the pinned base GGUF")
    pull.add_argument("name", nargs="?", default="drama-3", choices=["drama-3"])
    pull.add_argument("-o", "--output", type=Path, help="Override registered, local and Hugging Face cache lookup")
    pull.add_argument("--mirror", action="store_true", help="Only the official Hub endpoint is supported")
    model.set_defaults(handler=run)


def run(args):
    if args.action == "list":
        entries = _read()
        if args.json:
            print(json.dumps([dict(name=n, path=p, present=Path(p).is_file())
                              for n, p in sorted(entries.items())]))
            return
        for name, path in sorted(entries.items()):
            status = "present" if Path(path).is_file() else "missing"
            print(f"{name}\t{status}\t{path}")
        return
    if args.action == "remove":
        _update(args.name)
        print("Removed registration:", args.name)
        return
    if args.action == "import":
        _validate_name(args.name)
        source = args.path.resolve(strict=True)
        convert = source.is_dir()
        if args.experts and not convert:
            raise ValueError("--experts requires an official checkpoint directory, not an existing GGUF")
        if args.resume and not convert:
            raise ValueError("--resume requires a checkpoint directory")
        if args.output and not convert:
            raise ValueError("Existing GGUF files are registered in place. Omit -o")
        path = (args.output or _destination(args.name)).absolute() if convert else source
        _available(_read(), args.name, path)
        if convert:
            if os.path.lexists(path):
                raise FileExistsError("Conversion destination exists. Choose a new path with -o")
            path.parent.mkdir(parents=True, exist_ok=True)
            flags = ["--resume"] if args.resume else []
            if args.experts:
                flags.extend(["--experts", args.experts])
            result = subprocess.run([_tool("fd3-convert"), *flags, source, path])
            if result.returncode:
                raise RuntimeError(f"Conversion failed (exit {result.returncode}). Model not registered")
        check(path, args.library)
        _update(args.name, path)
        print(f"Registered {args.name}: {path}")
        return
    if args.action == "check":
        return check(args.path, args.library, args.verify)
    print(f"{REPO} GGUF (256 routed experts per layer). See {CARD}\n"
          "Built with Fish Audio. Public download. No Hugging Face login or token required.\n"
          f"Fish Audio Community License v1.0: {CARD}/blob/{REVISION}/LICENSE\n"
          f"{CARD}/resolve/{REVISION}/{FILE}\n{SIZE} bytes, SHA-256 {DIGEST}", flush=True)
    if args.action == "pull":
        path = pull(output=args.output, mirror=args.mirror)
        print(f"Registered {args.name}: {path}")
    elif args.action == "fetch":
        print(fetch(args.path, mirror=args.mirror), args.path)
    else:
        print("Use 'fd3 model import PATH' for local weights or 'fd3 model pull drama-3' to download")

"""Opt-in model setup for the Windows workspace."""
from hashlib import sha256
from http.client import HTTPException
import json
import os
from pathlib import Path
from queue import Empty, Full, Queue
import re
import sys
from threading import Lock, Thread
from time import monotonic

from . import _asr, models
from ._protocol import Problem

Q4 = models.ARTIFACTS["q4_k"]
# SHA-256 of the first MiB of the pinned Q4, including the GGUF header.
SAMPLE = 1024 * 1024
SAMPLE_SHA = "ea3b89d500137542c682cafdc2091276b934789fea1c6e58d677f773cd52d952"
PROBE_SECONDS = 6


def _probe(artifact, results):
    # Include connection setup and CDN redirects in the time to a usable sample.
    ok = False
    try:
        with models._open(artifact.url, anonymous=True, timeout=PROBE_SECONDS,
                          Range=f"bytes=0-{SAMPLE - 1}") as response:
            digest = sha256()
            for block in models._read_range(response, 0, SAMPLE - 1, artifact.size):
                digest.update(block)
            ok = digest.hexdigest() == SAMPLE_SHA
    except (OSError, HTTPException, ValueError):
        pass
    results.put((artifact, ok))


def _prefer(mirror):
    """Race equal ranges without letting a blocked DNS lookup stall startup."""
    results = Queue()
    deadline = monotonic() + PROBE_SECONDS
    for item in (mirror, Q4):
        Thread(target=_probe, args=(item, results), daemon=True).start()
    preferred = mirror
    for _ in range(2):
        try:
            item, ok = results.get(timeout=max(0, deadline - monotonic()))
        except Empty:
            break
        if ok and item == mirror:
            return mirror, Q4
        if ok:
            preferred = Q4
            # Prefer the domestic endpoint when completion times are nearly tied.
            deadline = min(deadline, monotonic() + 0.15)
    return (preferred, mirror if preferred == Q4 else Q4)


def _obtain(path, artifact):
    if artifact == Q4:
        # Compatibility with HF-only download configurations.
        models._fetch(path, Q4)
        return
    print("正在测试魔搭和 Hugging Face 下载速度…", file=sys.stderr, flush=True)
    first, second = _prefer(artifact)
    print(f"下载源  {first.card}", file=sys.stderr, flush=True)
    try:
        models._fetch(path, first)
    except (models._Interrupted, models._SourceError):
        # Same digest, same locked partial. Never retry local errors or failed integrity checks.
        print(f"下载源连接中断，切换到 {second.card} 续传。", file=sys.stderr, flush=True)
        models._fetch(path, second)


def prepare(folder, source):
    path = folder / Q4.file
    asr = folder / "SenseVoiceSmall"
    for item in _asr._FILES:
        part = asr / item.file
        if not part.is_file() or part.stat().st_size != item.size:
            raise ValueError(f"转写模型不完整，请重新解压 models/SenseVoiceSmall/{item.file}")
    if not path.exists() and source is not None:
        # The network build can change transport, never the artifact or its hash.
        if not isinstance(source, dict) or not all(isinstance(source.get(k), str) for k in ("card", "revision")):
            raise ValueError("下载源配置有误，请重新解压程序包。")
        artifact = Q4._replace(card=source["card"], revision=source["revision"])
        if artifact != Q4 and not (
            re.fullmatch(r"https://modelscope\.cn/models/[\w-]+/[\w.-]+", artifact.card)
            and re.fullmatch(r"[\w.-]+", artifact.revision)
        ):
            raise ValueError("下载源配置有误，请重新解压程序包。")
        print(f"正在下载 {Q4.file}…", file=sys.stderr, flush=True)
        try:
            _obtain(path, artifact)
        except OSError as exc:
            raise OSError(f"下载未完成，点击继续下载。也可以手动将模型放到 {path}\n{exc}") from exc
    if not path.is_file() or path.stat().st_size != Q4.size:
        raise ValueError(f"请完整解压 models/{Q4.file}。已有文件不会被覆盖。")
    return path, asr



def local_models(folder):
    """Prefer the canonical Q4, then other complete local builds, independent of filename."""
    found = []
    for path in folder.iterdir():
        if path.suffix.lower() != ".gguf" or path.is_symlink():
            continue
        try:
            if not path.is_file() or path.stat().st_size not in (Q4.size, models.ARTIFACTS["q8_0"].size):
                continue
            with path.open("rb") as stream:
                if stream.read(4) == b"GGUF":
                    found.append((path.name != Q4.file, path.stat().st_size, path))
        except OSError:
            continue
    return [item[-1] for item in sorted(found)]


_dialog = Lock()


def choose_file():
    """Only a selection in the native dialog can grant a path to the browser."""
    import ctypes as c
    from ctypes.wintypes import DWORD, WORD, LPCWSTR, LPWSTR
    if os.name != "nt":
        raise Problem("此文件选择器需要 Windows")
    ptr = c.c_void_p

    class OpenFile(c.Structure):
        _fields_ = [
            ("size", DWORD), ("owner", ptr), ("instance", ptr), ("filter", LPCWSTR),
            ("custom", ptr), ("max_custom", DWORD), ("index", DWORD), ("file", LPWSTR),
            ("capacity", DWORD), ("filename", ptr), ("max_title", DWORD), ("directory", LPCWSTR),
            ("title", LPCWSTR), ("flags", DWORD), ("offset", WORD), ("extension", WORD),
            ("default_ext", LPCWSTR), ("data", ptr), ("hook", ptr), ("template", ptr),
            ("reserved", ptr), ("reserved_size", DWORD), ("flags_ex", DWORD)]

    if not _dialog.acquire(blocking=False):
        raise Problem("已有文件选择窗口")
    try:
        name = c.create_unicode_buffer(32768)
        dll = c.WinDLL("comdlg32")
        dll.GetOpenFileNameW.argtypes = [c.POINTER(OpenFile)]
        # Explorer, file must exist, path must exist, don't change process cwd.
        dialog = OpenFile(size=c.sizeof(OpenFile), title="选择 Drama 3 模型",
                          filter="GGUF 模型\0*.gguf\0所有文件\0*.*\0\0", index=1,
                          file=c.cast(name, LPWSTR), capacity=len(name), flags=0x81808)
        if dll.GetOpenFileNameW(c.byref(dialog)):
            return Path(name.value)
        if dll.CommDlgExtendedError():
            raise Problem("无法打开文件选择窗口")
    finally:
        _dialog.release()


def remember(path):
    if home := os.getenv("FD3_HOME"):
        try:
            dest = Path(home) / "selected-model.txt"
            temp = dest.with_suffix(".tmp")
            temp.write_text(str(path), encoding="utf-8")
            temp.replace(dest)
        except OSError as exc:
            print(f"无法记住模型路径：{exc}", file=sys.stderr)


def selected(data):
    try:
        path = Path((data / "selected-model.txt").read_text("utf-8"))
        if path.is_absolute() and path.is_file():
            return path
    except (OSError, ValueError):
        pass


class Setup:
    """Only accept user actions from the existing same-origin workspace endpoint."""
    def __init__(self, folder, config):
        self.folder = folder
        self.config = config
        self.partial = folder / f"{Q4.file}.{Q4.digest[:12]}.part"
        self.actions = Queue(maxsize=1)
        self.message = ""
        self.running = False

    def info(self):
        try:
            received = self.partial.stat().st_size
        except OSError:
            received = 0
        return dict(received=received, total=Q4.size, downloading=self.running, message=self.message)

    def submit(self, body):
        if body == {"action": "pick_model"}:
            action = choose_file()
            if action is None:
                return {"cancelled": True}
        elif body in ({"action": "scan"}, {"action": "download"}):
            action = body["action"]
        else:
            raise Problem("请先选择模型")
        if self.running:
            raise Problem("正在下载模型")
        try:
            self.actions.put_nowait(action)
        except Full:
            raise Problem("正在处理上一次选择") from None
        return {"ok": True}

    def wait(self, listener):
        while listener.is_alive():
            try:
                action = self.actions.get(timeout=.25)
            except Empty:
                continue
            self.message = ""
            if isinstance(action, Path):
                return action
            try:
                paths = local_models(self.folder)
                if paths:
                    return paths[0]
                if action == "scan":
                    self.message = "请将完整的 Drama 3 Q4_K 或 Q8_0 放进 models 文件夹。"
                    continue
                if (self.folder / Q4.file).exists():
                    self.message = "同名模型不完整，请先移出 models 文件夹。"
                    continue
                self.running = True
                source = json.loads(Path(self.config).read_text("utf-8"))
                return prepare(self.folder, source)[0]
            except (OSError, ValueError, HTTPException) as exc:
                print(exc, file=sys.stderr, flush=True)
                self.message = "模型未就绪，请查看启动窗口或重试。"
            finally:
                self.running = False

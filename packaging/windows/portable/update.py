"""Signed updates for the Windows workspace."""
import ctypes as c
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

from faster_drama3 import models

APP = Path(__file__).resolve().parent
HUB = "https://modelscope.cn/models/Creeper5261/faster-drama3-WebUI/resolve/master"
RELEASES = "https://github.com/Creeper5261/faster-drama3/releases"
MANIFEST = "fd3-webui-update.json"
ARCHIVE = "FD3-WebUI-Windows-Download.zip"
PRODUCT = "faster-drama3-webui-windows-x64-v1"
Q4 = models.ARTIFACTS["q4_k"]


def verify(public, signature, message):
    """One-shot Ed25519 verification with the OpenSSL 3 shipped by embedded Python."""
    if len(public) != 32 or len(signature) != 64:
        raise ValueError("更新签名格式错误")
    lib = c.CDLL(str(APP / "bin/runtime/libcrypto-3.dll"))
    ptr, size = c.c_void_p, c.c_size_t

    def bind(name, result, *args):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, result
        return fn

    key_new = bind("EVP_PKEY_new_raw_public_key_ex", ptr, ptr, c.c_char_p, ptr, ptr, size)
    ctx_new = bind("EVP_MD_CTX_new", ptr)
    init = bind("EVP_DigestVerifyInit", c.c_int, ptr, ptr, ptr, ptr, ptr)
    check = bind("EVP_DigestVerify", c.c_int, ptr, ptr, size, ptr, size)
    key_free = bind("EVP_PKEY_free", None, ptr)
    ctx_free = bind("EVP_MD_CTX_free", None, ptr)
    key = key_new(None, b"ED25519", None, public, len(public))
    ctx = ctx_new()
    try:
        if not key or not ctx or init(ctx, None, None, None, key) != 1:
            raise ValueError("无法初始化更新验证")
        if check(ctx, signature, len(signature), message, len(message)) != 1:
            raise ValueError("更新签名不匹配")
    finally:
        ctx_free(ctx)
        key_free(key)


def version(value):
    if not isinstance(value, str) or not re.fullmatch(r"(0|[1-9][0-9]{0,6})(\.(0|[1-9][0-9]{0,6})){2}", value):
        raise ValueError("不支持的版本号")
    return tuple(map(int, value.split(".")))


def decode(raw, public):
    entry = json.loads(raw)
    if (not isinstance(entry, dict) or set(entry) != {"product", "version", "size", "sha256", "signature"}
            or entry["product"] != PRODUCT or type(entry["size"]) is not int or not 0 < entry["size"] < 2**31
            or not isinstance(entry["sha256"], str) or not re.fullmatch("[a-f0-9]{64}", entry["sha256"])
            or not isinstance(entry["signature"], str)):
        raise ValueError("更新清单格式错误")
    version(entry["version"])
    signature = bytes.fromhex(entry.pop("signature"))
    message = json.dumps(entry, sort_keys=True, separators=(",", ":")).encode("ascii")
    verify(public, signature, message)
    return entry


def latest(public):
    offers = []
    for url in (HUB, RELEASES + "/latest/download"):
        try:
            with models._open(f"{url}/{MANIFEST}", anonymous=True, timeout=6) as response:
                raw = response.read(8193)
                if response.status != 200 or len(raw) > 8192:
                    raise ValueError("更新清单响应异常")
            entry = decode(raw, public)
        except (OSError, HTTPException, ValueError, RecursionError):
            continue
        source = HUB if url == HUB else f"{RELEASES}/download/v{entry['version']}"
        offers.append((entry, source))
    if not offers:
        raise OSError("未获取到可验证的 WebUI 更新清单。可稍后重试。")
    # The mirror's ZIP URL is mutable. Never request it for a newer GitHub-only release.
    newest = max((entry for entry, _ in offers), key=lambda entry: version(entry["version"]))
    if any(entry["version"] == newest["version"] and entry != newest for entry, _ in offers):
        raise ValueError("同一版本存在不同的发布清单，已取消更新")
    return newest, [source for entry, source in offers if entry == newest]


class _Program(models._Artifact):
    @property
    def url(self):
        return f"{self.card}/{self.file}"


def fetch(entry, folder, sources):
    target = folder / ARCHIVE
    for source in sources:
        print("下载源  " + ("魔搭" if source == HUB else "GitHub Release"), flush=True)
        package = _Program(PRODUCT, entry["version"], ARCHIVE, entry["size"], entry["sha256"], {}, source)
        try:
            models._fetch(target, package)
            return target
        except (models._SourceError, models._Interrupted):
            if source == sources[-1]:
                raise
            print("魔搭暂时不可用，改从 GitHub 续传。")


def install(root, entry, archive, *, versions=None):
    """Keep the old installation intact and publish the new directory in one rename."""
    new = (versions / entry["version"] if versions is not None else
           root.with_name(f"faster-drama3-WebUI-{entry['version']}"))
    if new.exists():
        raise FileExistsError(f"目标目录已存在，请检查 {new}")
    with TemporaryDirectory(dir=new.parent) as temp:
        stage = Path(temp) / "webui"
        with archive.open("rb") as stream:
            if archive.stat().st_size != entry["size"] or models._digest(stream) != entry["sha256"]:
                raise ValueError("更新包校验失败")
            with ZipFile(stream) as bundle:
                if bundle.read("app/version.txt").decode("ascii").strip() != entry["version"]:
                    raise ValueError("更新包版本与清单不符")
                names = bundle.namelist()
                required = {"启动配音.cmd", "检查更新.cmd", "app/launch.py", "app/update.py",
                            "app/download.json", "app/bin/runtime/python.exe", "app/bin/fd3_api.dll",
                            "app/bin/fd3-server.exe", "app/webui-ed25519.pub"}
                if not required.issubset(names) or any(
                        name.startswith("/") or ":" in name or "\\" in name or ".." in name.split("/")
                        or name.lower().endswith(".gguf") for name in names):
                    raise ValueError("更新包不适用于 Windows WebUI")
                bundle.extractall(stage)
        old = root / "models" / Q4.file
        if versions is None and old.exists():
            print("正在校验已有 Q4 模型…")
            if old.is_symlink() or not Q4.matches(old):
                raise ValueError("本地模型不匹配，已保留原安装")
            (stage / "models").mkdir(exist_ok=True)
            os.link(old, stage / "models" / Q4.file)
            print("已复用本地 Q4 模型，无需重新下载。", flush=True)
        stage.rename(new)
    return new


def active(app):
    """Resolve only complete installations published by install() under this bundle."""
    try:
        selected = (app / "versions/current").read_text("ascii").strip()
        if version(selected) > version((app / "version.txt").read_text("ascii").strip()):
            candidate = app / "versions" / selected / "app"
            if (candidate.resolve() == candidate and
                    (candidate / "version.txt").read_text("ascii").strip() == selected and
                    all((candidate / name).is_file() for name in
                        ("launch.py", "bin/runtime/python.exe", "bin/fd3-server.exe", "bin/fd3_api.dll"))):
                return candidate
    except (OSError, ValueError):
        pass
    return app


def check(app, automatic):
    versions = app / "versions"
    versions.mkdir(exist_ok=True)
    with (versions / "update.lock").open("a+b") as lock:
        models._lock(lock)
        current = (active(app) / "version.txt").read_text("ascii").strip()
        offer, sources = latest(bytes.fromhex((app / "webui-ed25519.pub").read_text("ascii")))
        if version(offer["version"]) <= version(current):
            if not automatic:
                print("已是最新版本。")
            return
        print(f"发现新版 {offer['version']}", flush=True)
        if not automatic and input("下载并安装？[Y/N] ").strip().lower() != "y":
            return
        cache = app / "data" / "updates" / offer["sha256"]
        archive = fetch(offer, cache, sources)
        pending = versions / "current.tmp"
        pending.write_text(offer["version"], encoding="ascii")
        install(app.parent, offer, archive, versions=versions)
        pending.replace(versions / "current")
        print("更新完成，下次启动自动使用新版。", flush=True)


def background(app):
    try:
        check(app, True)
    except (OSError, HTTPException, BadZipFile, KeyError, ValueError, AttributeError):
        print("更新暂不可用，继续使用当前版本。", flush=True)


def main():
    check(APP, False)


if __name__ == "__main__":
    try:
        main()
    except (OSError, EOFError, BadZipFile, KeyError, ValueError, AttributeError, KeyboardInterrupt) as exc:
        sys.exit(f"未更新，原版本仍可使用。{exc}")

"""Assemble a Windows portable WebUI with private runtimes and offline ASR."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from package import HERE, ROOT, package

sys.path.insert(0, str(ROOT / "python"))
from faster_drama3 import _asr, models

PORTABLE = HERE / "portable"
Q4 = models.ARTIFACTS["q4_k"]


def checked(path, digest):
    with path.open("rb") as file:
        if models._digest(file) != digest:
            raise ValueError(f"Digest mismatch: {path}")
    return path


def runtime(stage, native, notices, cache):
    # Install the ordinary release at build time, using only pinned archives.
    base = stage / "base.zip"
    package(native, notices, base, static_mingw=True)
    app = stage / "app"
    with ZipFile(base) as release:
        release.extractall(app)
    powershell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    # A parent PowerShell 7 session can shadow Windows PowerShell's built-ins.
    env = dict(os.environ, PSModulePath=str(powershell.parent / "Modules"))
    subprocess.run([powershell, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                    "-File", app / "setup.ps1", "-Cache", cache], env=env, check=True)
    for item in json.loads((app / "runtime.lock.json").read_text()):
        if item["kind"] not in ("python", "cuda", "cublas"):
            continue
        path = checked(cache / item["url"].split("/")[-1], item["sha256"])
        with ZipFile(path) as dist:
            if item["kind"] == "python":
                dist.extract("python.exe", app / "bin/runtime")
            else:
                license_file, = (name for name in dist.namelist() if name.endswith("/licenses/LICENSE"))
                (app / "licenses" / (item["kind"] + "-LICENSE")).write_bytes(dist.read(license_file))
    for item in json.loads((PORTABLE / "extra.lock.json").read_text()):
        name = item.get("file") or item["url"].split("/")[-1]
        path = checked(cache / name, item["sha256"])
        if item["kind"] == "audio":
            with ZipFile(path) as wheel:
                for member in wheel.namelist():
                    # The .data scripts copy DLLs already in sherpa_onnx/lib.
                    if ".data/" not in member:
                        wheel.extract(member, app / "bin/audio")
        else:
            folder = (stage / "models/SenseVoiceSmall" if name.startswith("SenseVoice-")
                      else app / "licenses")
            folder.mkdir(parents=True, exist_ok=True)
            (folder / name).write_bytes(path.read_bytes())


def write_model(archive, path, artifact):
    """Stream once into ZIP64, hashing the exact bytes that will be shipped."""
    if path.stat().st_size != artifact.size:
        raise ValueError(f"Unexpected size: {path}")
    digest = sha256()
    # Incompressible quantized weights, kept outside the staging tree.
    with path.open("rb") as src, archive.open("models/" + artifact.file, "w", force_zip64=True) as dst:
        while block := src.read(models.CHUNK):
            digest.update(block)
            dst.write(block)
    if digest.hexdigest() != artifact.digest:
        raise ValueError(f"Digest mismatch: {path}")


def build(native, notices, cache, terms, asr, output, q4=None, modelscope=None, revision=None):
    if output.exists():
        raise FileExistsError(output)
    if modelscope and (q4 or not re.fullmatch(r"[\w-]+/[\w.-]+", modelscope)
                       or not re.fullmatch(r"[\w.-]+", revision or "")):
        raise ValueError("Use --modelscope OWNER/REPO --revision TAG for a download build only")
    if revision and not modelscope:
        raise ValueError("--revision requires --modelscope")
    for name, digest in Q4.terms.items():
        checked(terms / name, digest)
    _asr._weights(asr)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp).resolve()
        runtime(stage, native, notices, cache.resolve())
        result = stage / "portable.zip"
        with ZipFile(result, "x", compresslevel=2) as archive:
            for folder in ("app/bin", "app/licenses", "models"):
                for path in sorted((stage / folder).rglob("*")):
                    if path.is_file() and not path.name.startswith(".") and "__pycache__" not in path.parts:
                        archive.write(path, path.relative_to(stage), compress_type=ZIP_DEFLATED)
            for name in ("LICENSE", "runtime.lock.json"):
                archive.write(stage / "app" / name, "app/" + name)
            for name in ("launch.py", "extra.lock.json", "notices.txt"):
                archive.write(PORTABLE / name, "app/" + ("NOTICES.txt" if name == "notices.txt" else name))
            version, = re.findall(r'^version = "([0-9]+\.[0-9]+\.[0-9]+)"$', (ROOT / "pyproject.toml").read_text("utf-8"), re.M)
            archive.writestr("app/version.txt", version)
            archive.write(PORTABLE / "webui-ed25519.pub", "app/webui-ed25519.pub")
            archive.write(PORTABLE / "update.py", "app/update.py")
            update = (PORTABLE / "update.cmd").read_text("utf-8")
            archive.writestr("检查更新.cmd", update.replace("\n", "\r\n"))
            for name in Q4.terms:
                archive.write(terms / name, f"models/{Q4.file}.license/{name}")
            for item in _asr._FILES:
                archive.write(asr / item.file, "models/SenseVoiceSmall/" + item.file)
            command = (PORTABLE / "launch.cmd").read_text("utf-8")
            edition = "离线完整版。已包含 Q4_K 和 SenseVoiceSmall，首次启动也无需联网。"
            if q4:
                print("Packing and verifying Q4_K…", flush=True)
                write_model(archive, q4, Q4)
            else:
                card = f"https://modelscope.cn/models/{modelscope}" if modelscope else Q4.card
                config = dict(card=card, revision=revision or Q4.revision)
                archive.writestr("app/download.json", json.dumps(config))
                command = command.replace("%*", "--download %*")
                sources = ("默认使用魔搭，Hugging Face 实测更快时优先用它。断线后自动换源续传。"
                           if modelscope else "从 Hugging Face 下载，可断点续传。")
                edition = (f"分离版。首次启动自动下载 Q4_K，无需登录。{sources}\n"
                           f"已有相同模型可放在 models/{Q4.file}，跳过下载。转写模型已内置。")
            guide = (PORTABLE / "guide.txt").read_text("utf-8").format(edition=edition)
            archive.writestr("启动配音.cmd", command.replace("\n", "\r\n"))
            archive.writestr("使用说明.txt", guide.replace("\n", "\r\n").encode("utf-8-sig"))
        result.rename(output)
        print(output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("native", "notices", "cache", "terms", "asr", "output"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--q4", type=Path, help="Bundle the pinned Q4_K GGUF for offline use")
    parser.add_argument("--modelscope", help="Use an already published OWNER/REPO for the download build")
    parser.add_argument("--revision", help="ModelScope tag or commit")
    build(**vars(parser.parse_args()))

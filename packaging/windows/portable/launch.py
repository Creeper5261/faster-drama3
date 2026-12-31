"""Entry point for the extracted Windows WebUI, using only its private runtime."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from threading import Event, Thread

from faster_drama3 import _asr, models, server

APP = Path(__file__).resolve().parent
MODELS = APP.parent / "models"
Q4 = models.ARTIFACTS["q4_k"]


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
        print(f"首次启动，正在下载 {Q4.file}，完成后自动启动。中断后可再次双击续传。", flush=True)
        print(artifact.card, flush=True)
        try:
            models._fetch(path, artifact)
        except OSError as exc:
            raise OSError(f"下载未完成，重新双击可续传。也可以手动将模型放到 {path}\n{exc}") from exc
    if not path.is_file() or path.stat().st_size != Q4.size:
        raise ValueError(f"请完整解压 models/{Q4.file}。已有文件不会被覆盖。")
    return path, asr


def show(port, browser):
    url = f"http://127.0.0.1:{port}/"
    print(f"本机配音页面  {url}", flush=True)
    if browser:
        try:
            os.startfile(url)
        except OSError:
            print("未能打开浏览器，请复制上面的地址手动打开。")


def stop(child):
    child.stdin.close()
    try:
        child.wait(timeout=15)
    except subprocess.TimeoutExpired:
        # A Windows process can remain unsignalled in a MinGW DLL finalizer
        # after the pool, CUDA context and listener have already closed.
        print("服务退出超时，正在关闭本次启动的进程。", file=sys.stderr, flush=True)
        child.kill()
        child.wait(timeout=5)


def serve(args, address, options):
    stopping = Event()
    if options.exit_on_stdin_eof:
        def watch():
            try:
                server._wait_for_parent(sys.stdin.fileno())
            except OSError:
                # Windows signals EOF on the owner pipe as ERROR_BROKEN_PIPE.
                pass
            finally:
                stopping.set()
        Thread(target=watch, daemon=True).start()
    # Keep the existing server CLI (including its local library resolution).
    # Only the launcher handles Ctrl+C. Closing its pipe asks the child to stop.
    child = subprocess.Popen([APP / "bin/fd3-server.exe", "--exit-on-stdin-eof", *args],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    try:
        ready = child.stdout.readline()
        if not ready:
            raise RuntimeError("服务未能启动，请查看上面的错误信息。")
        port = json.loads(ready)["port"]
        tmp = address.with_suffix(".tmp")
        tmp.write_text(str(port), encoding="ascii")
        tmp.replace(address)
        print("引擎已就绪。请保留这个窗口，按 Ctrl+C 停止服务。", flush=True)
        show(port, options.browser)
        while not stopping.wait(0.5):
            if child.poll() is not None:
                raise RuntimeError(f"服务已退出，退出码 {child.returncode}")
    finally:
        try:
            child.stdout.close()
            stop(child)
        finally:
            address.unlink(missing_ok=True)


def launch(options):
    data = APP / "data"
    data.mkdir(exist_ok=True)
    address = data / "port"
    # The kernel releases the lock even when the console window is closed.
    with (data / "server.lock").open("a+b") as lock:
        try:
            models._lock(lock)
        except OSError:
            try:
                port = int(address.read_text(encoding="ascii"))
            except (FileNotFoundError, ValueError):
                port = 0
            if 0 < port <= 65535:
                show(port, options.browser)
                return
            print("配音服务正在启动，请稍候。", flush=True)
            return
        address.unlink(missing_ok=True)
        config = APP / "download.json"
        source = json.loads(config.read_text("utf-8")) if options.download else None
        model, asr = prepare(MODELS, source)

        print("正在加载 Drama 3，首次启动可能需要一点时间…", flush=True)
        serve(["-m", str(model), "--asr", str(asr), "--port", "0", "--positions", "512",
               "--vram", "4G", "--compact-tower"], address, options)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-browser", dest="browser", action="store_false")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--exit-on-stdin-eof", action="store_true")
    print("faster-drama3  ·  Built with Fish Audio", flush=True)
    print("仅使用已获授权的声音。使用须遵守 models 目录内的模型许可及使用限制。", flush=True)
    try:
        launch(parser.parse_args())
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError, ValueError) as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()

"""Entry point for the extracted Windows WebUI, using only its private runtime."""
import argparse
import json
import os
from pathlib import Path
from queue import Empty, Queue
import runpy
import socket
import subprocess
import sys
from threading import Event, Thread

from faster_drama3 import _portable, models, server

APP = Path(__file__).resolve().parent


def show(port, browser):
    url = f"http://127.0.0.1:{port}/"
    print(f"本机配音页面  {url}", flush=True)
    if browser:
        try:
            root = server.interface_root()
            for key in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
                if not root or not os.environ.get(key):
                    continue
                edge = Path(os.environ[key]) / "Microsoft/Edge/Application/msedge.exe"
                if edge.is_file():
                    args = [str(edge), f"--user-data-dir={root / 'Edge-Compatibility'}",
                            "--no-first-run", "--no-default-browser-check", "--disable-background-mode"]
                    if not server.interface_gpu(root):
                        args.append("--disable-gpu")
                    subprocess.Popen([*args, "--new-window", url], stdin=subprocess.DEVNULL,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    return
            os.startfile(url)
        except OSError:
            print("未能打开浏览器，请复制上面的地址手动打开。")


def bind_lifetime(child):
    """Keep only our server in a kill-on-close job, never the user's browser."""
    import ctypes as c
    from ctypes.wintypes import DWORD, HANDLE
    kernel = c.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = HANDLE
    job = kernel.CreateJobObjectW(None, None)
    if not job:
        raise c.WinError(c.get_last_error())
    # JOBOBJECT_EXTENDED_LIMIT_INFORMATION on Win64. LimitFlags follows two LARGE_INTEGERs.
    limits = (DWORD * 36)()
    limits[4] = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    try:
        if not kernel.SetInformationJobObject(HANDLE(job), 9, c.byref(limits), c.sizeof(limits)):
            raise c.WinError(c.get_last_error())
        if not kernel.AssignProcessToJobObject(HANDLE(job), HANDLE(int(child._handle))):
            raise c.WinError(c.get_last_error())
    except BaseException:
        kernel.CloseHandle(HANDLE(job))
        raise
    return lambda: kernel.CloseHandle(HANDLE(job))


def watch_owner():
    # Terminating cmd.exe alone does not deliver CTRL_CLOSE_EVENT to its children.
    import ctypes as c
    from ctypes.wintypes import HANDLE
    kernel = c.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = HANDLE
    parent = kernel.OpenProcess(0x100000, False, os.getppid())  # SYNCHRONIZE
    if not parent:
        raise c.WinError(c.get_last_error())

    def wait():
        if kernel.WaitForSingleObject(HANDLE(parent), -1) == 0:
            os._exit(0)  # Closing this process also closes its server job.
    Thread(target=wait, daemon=True).start()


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


def preferred_port(data):
    """Reuse the browser origin for IndexedDB when this installation's port is free."""
    try:
        port = int((data / "last-port").read_text("ascii"))
        if 1024 <= port <= 65535:
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", port))
                return str(port)
    except (ValueError, OSError):
        pass
    return "0"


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
    child = subprocess.Popen([APP / "bin/fd3-server.exe", "--exit-on-stdin-eof", "--preview-startup", *args],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)

    # Keep Ctrl+C and owner EOF effective even during a long CUDA startup.
    messages = Queue()

    def read_startup():
        try:
            for _ in range(2):
                line = child.stdout.readline()
                if not line:
                    break
                event = json.loads(line)
                messages.put(event)
                if event.get("ready") is not False:
                    break
        except (ValueError, OSError):
            pass
        finally:
            messages.put(None)

    release = None
    try:
        if os.name == "nt":
            release = bind_lifetime(child)
        Thread(target=read_startup, daemon=True).start()
        shown = False
        while True:
            if stopping.is_set():
                return
            try:
                event = messages.get(timeout=.2)
            except Empty:
                continue
            if stopping.is_set():
                return
            if not event:
                raise RuntimeError("服务未能启动，请查看上面的错误信息。")
            if shown and (not event.get("ready") or event.get("port") != port):
                raise RuntimeError("未收到引擎就绪确认。")
            port = event["port"]
            if event.get("ready") is not False:
                break
            if event.get("setup"):
                address.write_text(str(port), encoding="ascii")
                (address.parent / "last-port").write_text(str(port), encoding="ascii")
                print("工作台已打开，请在页面中选择模型。", flush=True)
            else:
                print("正在预热引擎…", flush=True)
            show(port, options.browser)
            shown = True
        tmp = address.with_suffix(".tmp")
        tmp.write_text(str(port), encoding="ascii")
        tmp.replace(address)
        (address.parent / "last-port").write_text(str(port), encoding="ascii")
        print("引擎已就绪。请保留这个窗口，按 Ctrl+C 停止服务。", flush=True)
        if not shown:
            show(port, options.browser)
        while not stopping.wait(0.5):
            if child.poll() is not None:
                raise RuntimeError(f"服务已退出，退出码 {child.returncode}")
    finally:
        try:
            stop(child)
        finally:
            if release:
                release()
            child.stdout.close()
            address.unlink(missing_ok=True)


def launch(options, root=None, updater=None):
    root = root or APP.parent
    folder = root / "models"
    data = root / "app/data"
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
        if updater:
            Thread(target=updater["background"], args=(root / "app",), daemon=True).start()
        config = APP / "download.json"
        setup = []
        if options.download:
            model = _portable.selected(data)
            if model is None:
                local = _portable.local_models(folder)
                model = local[0] if local else None
            asr = folder / "SenseVoiceSmall"
            if model is None:
                model = folder / _portable.Q4.file
                setup = ["--preview-download", str(config)]
        else:
            model, asr = _portable.prepare(folder, None)

        serve([*setup, "-m", str(model), "--asr", str(asr), "--port", preferred_port(data), "--positions", "512",
               "--preview-library", str(root / "voices"),
               *(["--device", "cpu"] if options.cpu else ["--compact-tower"]),
               "--sessions", str(options.sessions)], address, options)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-browser", dest="browser", action="store_false")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--watch-owner", action="store_true")
    parser.add_argument("--no-update", action="store_true")
    parser.add_argument("--workspace-root", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--sessions", type=int, choices=(1, 2), default=1)
    parser.add_argument("--exit-on-stdin-eof", action="store_true")
    options = parser.parse_args()
    root = options.workspace_root or APP.parent
    print("faster-drama3  ·  Built with Fish Audio", flush=True)
    try:
        if options.watch_owner:
            watch_owner()
        if not options.download:
            return launch(options)
        updater = runpy.run_path(str(root / "app/update.py"))
        current = updater["active"](root / "app")
        if not options.workspace_root and current != APP:
            command = [current / "bin/runtime/python.exe", "-I", "-B", "-X", "utf8",
                       current / "launch.py", "--workspace-root", root, *sys.argv[1:]]
            with subprocess.Popen(command) as child:
                try:
                    sys.exit(child.wait())
                except KeyboardInterrupt:
                    child.wait()
                    return
        launch(options, root, None if options.no_update else updater)
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError, ValueError) as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()

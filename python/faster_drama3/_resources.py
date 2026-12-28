"""Optional board-level telemetry, independent of the CUDA runtime."""
from contextlib import contextmanager
import os
import subprocess
import sys
from threading import Event, Thread
from time import perf_counter, process_time


def _peak_mib():
    if os.name == "nt":
        from ctypes import Structure, byref, c_size_t, sizeof, windll
        from ctypes.wintypes import DWORD, HANDLE

        class Counters(Structure):
            _fields_ = [("cb", DWORD), ("faults", DWORD), ("peak", c_size_t),
                        ("remaining", c_size_t * 7)]

        info = Counters()
        info.cb = sizeof(info)
        if windll.psapi.GetProcessMemoryInfo(HANDLE(-1), byref(info), info.cb):
            return info.peak / 2**20
    elif sys.platform.startswith(("linux", "darwin")):
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return rss / (2**20 if sys.platform == "darwin" else 1024)
    return None


@contextmanager
def _board(index, metrics):
    if index < 0:
        raise ValueError("Specify a nonnegative physical GPU index")
    command = ["nvidia-smi", "-i", str(index), "--query-gpu=name,driver_version,memory.total,memory.used",
               "--format=csv,noheader,nounits", "-lms", "200"]
    ready = Event()
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as process:
        def observe():
            for line in process.stdout:
                try:
                    name, version, total, used = line.strip().rsplit(", ", 3)
                    used, total = int(used), int(total)
                except ValueError:
                    continue
                if not ready.is_set():
                    metrics.update(index=index, device=name, driver=version, total_mib=total,
                                   baseline_mib=used, peak_mib=used, samples=0)
                metrics["samples"] += 1
                metrics["peak_mib"] = max(metrics["peak_mib"], used)
                ready.set()

        worker = Thread(target=observe)
        worker.start()
        try:
            if not ready.wait(5):
                raise ValueError("No GPU samples. Check the physical GPU index or omit --observe-gpu")
            yield
        finally:
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
            worker.join()
    if metrics["samples"] < 2:
        raise ValueError("No GPU samples during measurement")
    metrics["increase_mib"] = metrics["peak_mib"] - metrics["baseline_mib"]


@contextmanager
def measure(in_process, gpu):
    metrics = {}
    start, cpu = perf_counter(), process_time()
    if gpu is None:
        yield metrics
    else:
        with _board(gpu, metrics.setdefault("board", {})):
            start, cpu = perf_counter(), process_time()
            yield metrics
    if in_process:
        elapsed = perf_counter()-start
        metrics.update(process_peak_mib=_peak_mib(), process_s=elapsed,
                       average_cpu_cores=(process_time()-cpu)/elapsed)

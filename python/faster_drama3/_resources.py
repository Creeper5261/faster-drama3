"""Optional board-level telemetry, independent of the CUDA runtime."""
from contextlib import ExitStack, contextmanager
import subprocess
from statistics import median
from threading import Event, Thread
from time import perf_counter, process_time

from . import _host


def _single_gpu():
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader,nounits"],
                                timeout=4, capture_output=True, check=True,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        rows = result.stdout.split()
        if len(rows) > 1:
            return None, "multiple GPUs, specify --observe-gpu INDEX"
        if rows and rows[0].isdigit():
            return int(rows[0]), "auto"
    except (OSError, subprocess.SubprocessError):
        pass
    return None, "unavailable"


@contextmanager
def _board(index, metrics, timeline):
    if index < 0:
        raise ValueError("Specify a nonnegative physical GPU index")
    query = "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu"
    command = ["nvidia-smi", "-i", str(index), query,
               "--format=csv,noheader,nounits", "-lms", "200"]
    ready = Event()
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as process:
        def observe():
            for line in process.stdout:
                try:
                    name, version, total, used, util = line.strip().rsplit(", ", 4)
                    used, total = int(used), int(total)
                except ValueError:
                    continue
                if not ready.is_set():
                    metrics.update(index=index, device=name, driver=version, total_mib=total,
                                   baseline_mib=used, peak_mib=used, samples=0)
                metrics["samples"] += 1
                metrics["peak_mib"] = max(metrics["peak_mib"], used)
                if timeline:
                    timeline.board.append((perf_counter(), used, int(util) if util.isdigit() else None))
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


def _disk_rate(rows):
    samples = [(t, count) for t, _, _, count in rows if count is not None]
    if len(samples) >= 2:
        start, before = samples[0]
        end, after = samples[-1]
        if end > start and after >= before:
            return (after - before) / 2**20 / (end - start)
    return None


class Timeline:
    """Sample off the request path. Exclude setup of probes and teardown of the server."""

    def __init__(self):
        self.marks = []
        self.host = []
        self.board = []

    def mark(self, name):
        now = perf_counter()
        self.marks.append((name, now, process_time()))
        return now

    @contextmanager
    def sample(self, stack):
        read = _host.disk_counter(stack)
        stop = Event()

        def collect():
            while not stop.is_set():
                rss, available, count = _host.rss(), _host.memory()[1], read()
                self.host.append((perf_counter(), rss, available, count))
                stop.wait(0.2)

        worker = Thread(target=collect)
        worker.start()
        try:
            yield
        finally:
            stop.set()
            worker.join()

    def summaries(self, baseline):
        result = {}
        for (name, start, cpu), (_, end, finish) in zip(self.marks, self.marks[1:]):
            host = [r for r in self.host if start <= r[0] < end]
            board = [r for r in self.board if start <= r[0] < end]
            used = max((r[1] for r in board), default=None)
            util = [r[2] for r in board if r[2] is not None]
            result[name] = dict(
                average_cpu_cores=(finish-cpu)/(end-start), host_samples=len(host),
                sampled_peak_rss_mib=max((r[1] for r in host if r[1] is not None), default=None),
                min_available_mib=min((r[2] for r in host if r[2] is not None), default=None),
                system_read_mib_s=_disk_rate(host), board_samples=len(board),
                board_peak_mib=used,
                board_increase_mib=used-baseline if used is not None and baseline is not None else None,
                gpu_util_median_pct=median(util) if util else None)
        return result

    def trace(self):
        origin = self.marks[0][1]
        return dict(marks=[dict(phase=name, ms=(t-origin)*1000, cpu_s=cpu-self.marks[0][2])
                           for name, t, cpu in self.marks],
                    host=[dict(ms=(t-origin)*1000, rss_mib=rss, available_mib=free, system_read_bytes=n)
                          for t, rss, free, n in self.host if origin <= t < self.marks[-1][1]],
                    board=[dict(ms=(t-origin)*1000, used_mib=used, util_pct=util)
                           for t, used, util in self.board if origin <= t < self.marks[-1][1]])


@contextmanager
def measure(in_process, gpu, timeline=None, *, cuda=True):
    metrics = {}
    auto = timeline is not None and gpu is None and cuda
    if timeline:
        metrics["hardware"] = _host.inventory()
        if auto:
            gpu, metrics["gpu_probe"] = _single_gpu()
        else:
            metrics["gpu_probe"] = "manual" if gpu is not None else "off"
    with ExitStack() as stack:
        if gpu is not None:
            board = {}
            try:
                stack.enter_context(_board(gpu, board, timeline))
                metrics["board"] = board
            except (ValueError, OSError):
                if not auto:
                    raise
                metrics["gpu_probe"] = "unavailable"
        if timeline:
            stack.enter_context(timeline.sample(stack))
        start, cpu = perf_counter(), process_time()
        yield metrics
        elapsed = perf_counter() - start
        if in_process:
            metrics.update(process_peak_mib=_host.peak_mib(), process_s=elapsed,
                           average_cpu_cores=(process_time()-cpu)/elapsed)
    board = metrics.get("board")
    if timeline:
        metrics["phases"] = timeline.summaries(board and board["baseline_mib"])
        if board:
            # Discard baseline and teardown samples from both the total and the phases.
            stages = metrics["phases"].values()
            board["samples"] = sum(s["board_samples"] for s in stages)
            board["peak_mib"] = max((s["board_peak_mib"] for s in stages if s["board_samples"]), default=None)
            if not board["samples"]:
                metrics["gpu_probe"] = "no samples during measurement"
    if board:
        if not auto and board["samples"] < (1 if timeline else 2):
            raise ValueError("No GPU samples during measurement")
        peak = board["peak_mib"]
        board["increase_mib"] = peak - board["baseline_mib"] if peak is not None else None

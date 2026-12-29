"""Best-effort local bench counters. No administrator access or optional packages."""
from contextlib import contextmanager
import ctypes as c
import json
import os
from pathlib import Path
import platform
import subprocess
import sys


_MIB = 2**20
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _proc_kib(path, key):
    try:
        with open(path, encoding="ascii", errors="replace") as info:
            for line in info:
                if line.startswith(key + ":"):
                    return int(line.split()[1]) / 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


if os.name == "nt":
    class _Memory(c.Structure):
        _fields_ = [("size", c.c_uint32), ("load", c.c_uint32), ("total", c.c_uint64),
                    ("available", c.c_uint64), ("other", c.c_uint64 * 5)]

    class _Process(c.Structure):
        _fields_ = [("size", c.c_uint32), ("faults", c.c_uint32), ("peak", c.c_size_t),
                    ("current", c.c_size_t), ("other", c.c_size_t * 6)]

    def _windows_rss():
        data = _Process()
        data.size = c.sizeof(data)
        if c.windll.psapi.GetProcessMemoryInfo(c.c_void_p(-1), c.byref(data), data.size):
            return data.current / _MIB, data.peak / _MIB
        return None, None


def memory():
    if os.name == "nt":
        data = _Memory()
        data.size = c.sizeof(data)
        if c.windll.kernel32.GlobalMemoryStatusEx(c.byref(data)):
            return data.total / _MIB, data.available / _MIB
        return None, None
    return _proc_kib("/proc/meminfo", "MemTotal"), _proc_kib("/proc/meminfo", "MemAvailable")


def rss():
    return _windows_rss()[0] if os.name == "nt" else _proc_kib("/proc/self/status", "VmRSS")


def peak_mib():
    if os.name == "nt":
        return _windows_rss()[1]
    if sys.platform.startswith(("linux", "darwin")):
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / (_MIB if sys.platform == "darwin" else 1024)
    return None


def _windows_info():
    shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    script = """
    $ErrorActionPreference='Stop'
    $cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
    $ram = @(Get-CimInstance Win32_PhysicalMemory | Select-Object Capacity,ConfiguredClockSpeed,SMBIOSMemoryType)
    @{cpu=$cpu.Name; ram=$ram} | ConvertTo-Json -Compress
    """
    proc = subprocess.run([str(shell), "-NoProfile", "-NonInteractive", "-Command", script],
                          capture_output=True, timeout=6, creationflags=_NO_WINDOW, check=True)
    data = json.loads(proc.stdout)
    types = {24: "DDR3", 26: "DDR4", 30: "LPDDR4", 34: "DDR5", 35: "LPDDR5"}
    modules = [dict(capacity_mib=int(row["Capacity"]) // _MIB,
                    configured_mt_s=int(row.get("ConfiguredClockSpeed") or 0) or None,
                    type=types.get(row.get("SMBIOSMemoryType"))) for row in data["ram"]]
    return dict(cpu=data["cpu"].strip(), modules=modules)


def inventory():
    total, available = memory()
    result = dict(cpu=None, logical_cpus=os.cpu_count(), total_mib=total, available_mib=available,
                  modules=[], os=platform.system(), arch=platform.machine(),
                  release=platform.version() if os.name == "nt" else platform.release().split("-")[0],
                  wsl="microsoft" in platform.release().lower(), python=platform.python_version())
    try:
        if os.name == "nt":
            result.update(_windows_info())
        elif sys.platform.startswith("linux"):
            with open("/proc/cpuinfo", errors="replace") as cpu:
                for line in cpu:
                    if line.startswith("model name"):
                        result["cpu"] = line.partition(":")[2].strip()
                        break
    except (OSError, subprocess.SubprocessError, KeyError, TypeError, ValueError, AttributeError):
        pass
    return result


@contextmanager
def _windows_reads():
    class Raw(c.Structure):
        _fields_ = [("status", c.c_uint32), ("time", c.c_uint32 * 2), ("first", c.c_int64),
                    ("second", c.c_int64), ("count", c.c_uint32)]

    pdh = c.windll.pdh
    query, counter = c.c_void_p(), c.c_void_p()
    if pdh.PdhOpenQueryW(None, 0, c.byref(query)):
        raise OSError("PDH query unavailable")
    try:
        path = r"\PhysicalDisk(_Total)\Disk Read Bytes/sec"
        if pdh.PdhAddEnglishCounterW(query, path, 0, c.byref(counter)):
            raise OSError("Physical disk counter unavailable")

        def read():
            # Raw first value is cumulative bytes. Derive rates only within a phase.
            data = Raw()
            if (not pdh.PdhCollectQueryData(query)
                    and not pdh.PdhGetRawCounterValue(counter, None, c.byref(data))
                    and data.status in (0, 1) and data.first >= 0):
                return data.first
            return None

        yield read
    finally:
        pdh.PdhCloseQuery(query)


def _linux_reads():
    # Count whole disks only. Omit partitions, loop devices and device-mapper aliases.
    disks = {d.name for d in Path("/sys/block").iterdir() if (d / "device").exists()}

    def read():
        try:
            with open("/proc/diskstats") as stats:
                rows = [int(row[5]) for row in map(str.split, stats) if row[2] in disks]
            if rows and len(rows) == len(disks):
                return sum(rows) * 512
        except (OSError, IndexError, ValueError):
            pass
        return None

    return read


def disk_counter(stack):
    try:
        if os.name == "nt":
            return stack.enter_context(_windows_reads())
        if sys.platform.startswith("linux"):
            return _linux_reads()
    except (OSError, AttributeError):
        pass
    return lambda: None

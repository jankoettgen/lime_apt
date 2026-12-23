"""Shared helpers for the performance study (#68; not part of the app, not part of the test suite).

Paths and settings come from `config.local.toml` next to this file (ignored by git; start from
`config.example.toml`), or from the file named by the environment variable
`LIME_PERFORMANCE_CONFIG`.

`Recorder` times the steps of a computation. Per step it records the wall time and the CPU time of
the whole process (all threads, `time.process_time`), whose ratio is the number of cores busy on
average; an external process (`monitor.py`) samples the private bytes and the CPU time every
`monitor_interval_ms`, from which come the peak memory within the step and the peak number of
busy cores (over windows of 200 ms). Nothing of LIME is changed: the scripts call the same
functions the views' workers call, in the same order, with the same arguments.
"""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import threading
import time
import tomllib
from contextlib import contextmanager
from ctypes import wintypes
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent
CONFIG_PATH = Path(os.environ.get("LIME_PERFORMANCE_CONFIG", HERE / "config.local.toml"))
if not CONFIG_PATH.exists():
    raise SystemExit(f"No configuration at {CONFIG_PATH}: copy config.example.toml to config.local.toml and set the paths.")
CONFIG = tomllib.loads(CONFIG_PATH.read_text(encoding="utf-8"))
OUT = Path(CONFIG["output_dir"])
MEASURE = CONFIG["measure"]
DATASETS = {d["key"]: d for d in CONFIG["datasets"]}


def selected_datasets() -> list[dict]:
    keys = [a for a in sys.argv[1:] if not a.startswith("-")] or list(DATASETS)
    return [DATASETS[key] for key in keys]


def output_dir(key: str) -> Path:
    path = OUT / key
    path.mkdir(parents=True, exist_ok=True)
    return path


def gib(n_bytes: float) -> float:
    return n_bytes / 2**30


class Recorder:
    """Times steps (`step`), with an external monitor for memory and CPU while it is open."""

    def __init__(self, out_dir: Path, name: str) -> None:
        self.out_dir = out_dir
        self.name = name
        self.steps: list[dict] = []
        self._samples_path = out_dir / f"{name}_samples.csv"
        self._stop_path = out_dir / f"{name}.stop"
        self._stop_path.unlink(missing_ok=True)
        self._journal_path = out_dir / f"{name}_steps.jsonl"
        self._journal_path.unlink(missing_ok=True)
        self._monitor = subprocess.Popen(
            [sys.executable, str(HERE / "monitor.py"), str(os.getpid()), str(MEASURE["monitor_interval_ms"]),
             str(self._samples_path), str(self._stop_path)]
        )  # fmt: skip
        time.sleep(0.5)  # the monitor's first samples

    @contextmanager
    def step(self, view: str, step: str, **params):
        """Record one step. `params` are the settings it ran with (kept with the result)."""
        wall0, perf0, cpu0 = time.time(), time.perf_counter(), time.process_time()
        try:
            yield
        finally:
            perf1, cpu1, wall1 = time.perf_counter(), time.process_time(), time.time()
            self.add({
                "view": view, "step": step, "params": params, "t0": wall0, "t1": wall1,
                "seconds": perf1 - perf0, "cpu_seconds": cpu1 - cpu0,
            })  # fmt: skip

    def add(self, step: dict) -> None:
        """Keep a step and append it to the journal (`<name>_steps.jsonl`) at once, so a run that
        is stopped from outside loses no finished step: `recover` attaches the memory later."""
        self.steps.append(step)
        with self._journal_path.open("a", encoding="utf-8") as journal:
            journal.write(json.dumps(step) + "\n")

    def close(self) -> list[dict]:
        """Stop the monitor, attach memory and peak cores to every step, write the JSON."""
        time.sleep(0.2)
        self._stop_path.write_text("stop")
        self._monitor.wait(timeout=30)
        self._stop_path.unlink(missing_ok=True)
        return attach_samples(self.steps, self._samples_path, self.out_dir / f"{self.name}.json")

    @staticmethod
    def recover(out_dir: Path, name: str) -> list[dict]:
        """The JSON of a run that was stopped before `close`: its journal plus its samples."""
        lines = (out_dir / f"{name}_steps.jsonl").read_text(encoding="utf-8").splitlines()
        steps = [json.loads(line) for line in lines if line.strip()]
        return attach_samples(steps, out_dir / f"{name}_samples.csv", out_dir / f"{name}.json")


def attach_samples(steps: list[dict], samples_path: Path, json_path: Path) -> list[dict]:
    """Attach memory and peak cores from the monitor's samples to every step; write the JSON."""
    samples = np.loadtxt(samples_path, delimiter=",", ndmin=2)
    t, ws, private, cpu = samples.T
    for s in steps:
        inside = (t >= s["t0"]) & (t <= s["t1"])
        before = t < s["t0"]
        base = private[before][-1] if before.any() else private[0]
        s["private_start_gib"] = gib(base)
        s["private_peak_gib"] = gib(private[inside].max()) if inside.any() else gib(base)
        s["private_extra_gib"] = s["private_peak_gib"] - s["private_start_gib"]
        s["working_set_peak_gib"] = gib(ws[inside].max()) if inside.any() else float("nan")
        s["samples"] = int(inside.sum())
        s["cores_mean"] = s["cpu_seconds"] / s["seconds"] if s["seconds"] > 0 else float("nan")
        # Peak: busy cores over windows of about 200 ms (CPU time is sampled, not continuous).
        k = np.flatnonzero(inside)
        peak = float("nan")
        if k.size >= 2:
            lo, rates = 0, []
            for hi in range(1, k.size):
                while t[k[hi]] - t[k[lo]] > 0.2 and lo < hi - 1:
                    lo += 1
                dt = t[k[hi]] - t[k[lo]]
                if dt >= 0.15:
                    rates.append((cpu[k[hi]] - cpu[k[lo]]) / dt)
            if rates:
                peak = max(rates)
        s["cores_peak"] = peak
    json_path.write_text(json.dumps(steps, indent=1), encoding="utf-8")
    return steps


MIN_FREE_GIB = 4.0


class MemoryLow(Exception):
    pass


class _MemoryStatus(ctypes.Structure):
    _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD)] + [
        (name, ctypes.c_ulonglong)
        for name in ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile",
                     "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual")
    ]  # fmt: skip


class _ProcessCounters(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
        (name, ctypes.c_size_t)
        for name in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                     "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage",
                     "PrivateUsage")
    ]  # fmt: skip


def free_gib() -> float:
    status = _MemoryStatus()
    status.dwLength = ctypes.sizeof(status)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return status.ullAvailPhys / 2**30


def private_gib() -> float:
    # The handle types must be declared: without them, ctypes passes the pseudo handle of
    # GetCurrentProcess (-1) as a 32-bit int, the call fails and PrivateUsage stays 0.
    kernel32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    counters = _ProcessCounters()
    counters.cb = ctypes.sizeof(counters)
    if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise OSError(ctypes.get_last_error() or "GetProcessMemoryInfo failed")
    return counters.PrivateUsage / 2**30


class _PowerStatus(ctypes.Structure):
    _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte), ("BatteryLifePercent", ctypes.c_ubyte),
                ("SystemStatusFlag", ctypes.c_ubyte), ("BatteryLifeTime", wintypes.DWORD), ("BatteryFullLifeTime", wintypes.DWORD)]  # fmt: skip


def on_ac_power() -> bool:
    """Whether the machine runs on mains power (`GetSystemPowerStatus`, ACLineStatus 1)."""
    status = _PowerStatus()
    ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status))
    return status.ACLineStatus == 1


def require_ac_power() -> None:
    """Stop the run when the machine is on battery: times measured then are not comparable."""
    if not on_ac_power():
        raise SystemExit("on battery power: measurement stopped (times on battery are not comparable)")


class MemoryGuard:
    """Samples the free physical memory and this process's private bytes every 20 ms (a thread
    of this process: it needs the GIL, which the NumPy kernels measured here mostly release)."""

    def __init__(self):
        self.low = False
        self.lowest_free = self.peak_private = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._watch, daemon=True)
        self.reset()
        self._thread.start()

    def reset(self):
        self.lowest_free, self.peak_private = free_gib(), private_gib()

    def _watch(self):
        while not self._stop.wait(0.02):
            free = free_gib()
            self.lowest_free = min(self.lowest_free, free)
            self.peak_private = max(self.peak_private, private_gib())
            self.low = free < MIN_FREE_GIB

    def check(self):
        if self.low:
            raise MemoryLow()

    def wait_for_memory(self, timeout=120.0):
        end = time.monotonic() + timeout
        while free_gib() < MIN_FREE_GIB:
            if time.monotonic() > end:
                raise SystemExit(f"free memory stays below {MIN_FREE_GIB} GiB: stopped")
            time.sleep(0.5)
        self.low = False


def print_steps(steps: list[dict]) -> None:
    for s in steps:
        params = ", ".join(f"{k}={v}" for k, v in s["params"].items())
        print(
            f"{s['view']:<11} {s['step']:<34} {s['seconds']:8.3f} s  cores {s['cores_mean']:5.2f} (peak {s['cores_peak']:5.2f})"
            f"  private +{s['private_extra_gib']:6.2f} GiB (peak {s['private_peak_gib']:6.2f})  {params}"
        )


def load_dataset(dataset: dict, recorder: Recorder | None = None):
    """The dataset as the app loads it (`read_epos`, `read_rrng`); with a recorder, the load is a step."""
    from lime_apt.io.epos import read_epos
    from lime_apt.io.rrng import read_rrng

    if recorder is None:
        return read_epos(dataset["epos"]), read_rrng(dataset["rrng"])
    with recorder.step("load", "read_epos (memmap, mult, event)"):
        epos = read_epos(dataset["epos"])
    with recorder.step("load", "read_rrng"):
        ranges = read_rrng(dataset["rrng"])
    return epos, ranges


def warm_page_cache(epos) -> float:
    """Read every column once, so later steps find the file in the page cache (the app's load
    does that too, for the bounds and the views shown first). Returns the seconds it took."""
    t = time.perf_counter()
    for name in ("x", "y", "z", "m_n", "det_x", "det_y", "pslep"):
        float(np.asarray(getattr(epos, name)[:: 1 << 20]).sum())
        np.asarray(getattr(epos, name)).max()
    return time.perf_counter() - t


def volume_steps(rec, view, x, y, z, mult, bin_size, min_counts, params):
    """`analysis.multiplicity.multiplicity_volume` (no region, no error volume), step by step: the
    same calls on the same blocks as inside it. Returns the edges and the local PME."""
    from lime_apt.analysis.multiplicity import _cube_edges
    from lime_apt.core.events import EVENT_BLOCK
    from lime_apt.core.histogram import histogramdd_in_blocks

    with rec.step(view, "volume: grid edges (min/max)", **params):
        edges = [_cube_edges(x, bin_size), _cube_edges(y, bin_size), _cube_edges(z, bin_size)]

    def all_ions():
        for k in range(0, x.size, EVENT_BLOCK):
            yield x[k : k + EVENT_BLOCK], y[k : k + EVENT_BLOCK], z[k : k + EVENT_BLOCK]

    def multi_hit_ions():
        for k in range(0, x.size, EVENT_BLOCK):
            selected = mult[k : k + EVENT_BLOCK] > 1
            yield x[k : k + EVENT_BLOCK][selected], y[k : k + EVENT_BLOCK][selected], z[k : k + EVENT_BLOCK][selected]

    with rec.step(view, "volume: histogram all ions", **params):
        count_volume, _ = histogramdd_in_blocks(all_ions, edges)
    with rec.step(view, "volume: histogram multi-hit ions", **params):
        multi_volume, _ = histogramdd_in_blocks(multi_hit_ions, edges)
    with rec.step(view, "volume: ratio, min. occupancy", **params), np.errstate(divide="ignore", invalid="ignore"):
        pme = np.where(count_volume >= min_counts, multi_volume / count_volume, np.nan)
    return edges, pme

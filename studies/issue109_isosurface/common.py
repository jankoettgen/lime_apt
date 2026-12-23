"""Shared helpers of the isosurface study (#109; not part of the app, not part of the test suite).

Paths and settings come from `config.local.toml` next to this file (ignored by git; start from
`config.example.toml`), or from the file named by the environment variable `LIME_ISO109_CONFIG`.
Datasets are read with `lime_apt.io.epos.read_epos` (memory-mapped), never changed.

`Recorder` times the steps of a computation: wall time, the peak private bytes of this process
within the step (sampled every 20 ms by a thread of its own) and the free physical memory at the
start and the end of the step (`GlobalMemoryStatusEx`; other programs use large parts of the 32 GB).
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
import threading
import time
import tomllib
from contextlib import contextmanager
from ctypes import wintypes
from pathlib import Path

import numpy as np

from lime_apt.analysis.multiplicity import MultiplicityCounts, multiplicity_counts
from lime_apt.io.epos import read_epos

sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
CONFIG_PATH = Path(os.environ.get("LIME_ISO109_CONFIG", HERE / "config.local.toml"))
if not CONFIG_PATH.exists():
    raise SystemExit(f"No configuration at {CONFIG_PATH}: copy config.example.toml to config.local.toml and set the paths.")
CONFIG = tomllib.loads(CONFIG_PATH.read_text(encoding="utf-8"))
OUT = Path(CONFIG["output_dir"])
FIGURES = Path(CONFIG["figure_dir"])
ANALYSIS = CONFIG["analysis"]
DATASETS = {d["key"]: d for d in CONFIG["datasets"]}


def selected_datasets(default: list[str] | None = None) -> list[dict]:
    keys = [a for a in sys.argv[1:] if not a.startswith("-")] or default or list(DATASETS)
    return [DATASETS[key] for key in keys]


def output_dir(key: str) -> Path:
    path = OUT / key
    path.mkdir(parents=True, exist_ok=True)
    return path


def figure_path(name: str) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    return FIGURES / name


def load(dataset: dict):
    return read_epos(dataset["epos"])


def roi(dataset: dict):
    value = dataset.get("roi")
    return None if value is None else tuple(tuple(map(float, pair)) for pair in value)


def counts_for(dataset, data=None) -> MultiplicityCounts:
    """The voxel counts at the configured voxel size, counted once and kept in `counts_<size>.npz`."""
    path = output_dir(dataset["key"]) / f"counts_{ANALYSIS['bin_size']:g}.npz"
    if path.exists():
        z = np.load(path)
        return MultiplicityCounts(z["x_edges"], z["y_edges"], z["z_edges"], z["count_volume"], z["multi_volume"])
    if data is None:
        data = load(dataset)
    counts = multiplicity_counts(data.x, data.y, data.z, data.mult, ANALYSIS["bin_size"], roi=roi(dataset))
    np.savez_compressed(path, x_edges=counts.x_edges, y_edges=counts.y_edges, z_edges=counts.z_edges,
                        count_volume=counts.count_volume, multi_volume=counts.multi_volume)  # fmt: skip
    return counts



def save_json(path: Path, value) -> None:
    def default(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.generic):
            return o.item()
        raise TypeError(type(o))

    path.write_text(json.dumps(value, indent=1, default=default), encoding="utf-8")


# -- memory ---------------------------------------------------------------------------------------


class _MemoryStatus(ctypes.Structure):
    _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD)] + [
        (name, ctypes.c_ulonglong)
        for name in ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile", "ullTotalVirtual",
                     "ullAvailVirtual", "ullAvailExtendedVirtual")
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
    kernel32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    counters = _ProcessCounters()
    counters.cb = ctypes.sizeof(counters)
    psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
    return counters.PrivateUsage / 2**30


class Recorder:
    """Steps with wall time, peak private memory (GiB) and free memory at start and end (GiB)."""

    def __init__(self):
        self.steps: list[dict] = []

    @contextmanager
    def step(self, name: str, **info):
        peak = [private_gib()]
        stop = threading.Event()

        def sample():
            while not stop.wait(0.02):
                peak[0] = max(peak[0], private_gib())

        thread = threading.Thread(target=sample, daemon=True)
        before, free_before = private_gib(), free_gib()
        thread.start()
        start = time.perf_counter()
        try:
            yield
        finally:
            seconds = time.perf_counter() - start
            stop.set()
            thread.join()
            peak[0] = max(peak[0], private_gib())
            record = {
                "step": name, "seconds": seconds, "private_before_gib": before, "private_peak_gib": peak[0],
                "step_extra_gib": peak[0] - before, "free_before_gib": free_before, "free_after_gib": free_gib(), **info,
            }  # fmt: skip
            self.steps.append(record)
            print(
                f"  {name:<34} {seconds:8.2f} s  peak +{record['step_extra_gib']:.2f} GiB "
                f"(private {peak[0]:.2f})  free {free_before:.1f} -> {record['free_after_gib']:.1f} GiB",
                flush=True,
            )

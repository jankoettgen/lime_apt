"""Shared helpers of the comparison study (#114; not part of the app, not part of the test suite).

Paths and settings come from `config.local.toml` next to this file (ignored by git; start from
`config.example.toml`), or from the file named by the environment variable `LIME_META114_CONFIG`.
Datasets are read with `lime_apt.io.epos.read_epos` (memory-mapped), never changed.

`Recorder` times the steps of a computation: wall time, the peak private bytes of this process
within the step (sampled every 20 ms by a thread of its own) and the free physical memory at the
start and the end of the step (`GlobalMemoryStatusEx`; other programs use parts of the 32 GB).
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

sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import meta

CONFIG_PATH = Path(os.environ.get("LIME_META114_CONFIG", HERE / "config.local.toml"))
if not CONFIG_PATH.exists():
    raise SystemExit(f"No configuration at {CONFIG_PATH}: copy config.example.toml to config.local.toml and set the paths.")
CONFIG = tomllib.loads(CONFIG_PATH.read_text(encoding="utf-8"))
OUT = Path(CONFIG["output_dir"])
FIGURES = Path(CONFIG["figure_dir"])
ANALYSIS = CONFIG["analysis"]
MEASUREMENTS = CONFIG["measurements"]


def settings(section: dict | None = None) -> meta.ExtractionSettings:
    section = ANALYSIS if section is None else section
    pair = section["pair"]
    isotopes = pair.get("isotopes")
    return meta.ExtractionSettings(
        meta.PairChoice(pair["element"], int(pair["n_low"]), None if isotopes is None else tuple(isotopes)),
        float(ANALYSIS["pixel_size"]),
    )


def min_counts() -> meta.MinCounts:
    return meta.MinCounts(**ANALYSIS.get("min_counts", {}))


def output_dir(*parts: str) -> Path:
    path = OUT.joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def figure_path(name: str) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    return FIGURES / name


def session_path() -> Path:
    return output_dir() / "series.limecompare"


def save_json(path: Path, value) -> None:
    def lists(v):
        if isinstance(v, dict):
            return {k: lists(x) for k, x in v.items()}
        if isinstance(v, list | tuple):
            return [lists(x) for x in v]
        return v.tolist() if hasattr(v, "tolist") and hasattr(v, "shape") else v

    path.write_text(json.dumps(meta._plain(lists(value)), indent=1, ensure_ascii=False), encoding="utf-8")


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


def total_gib() -> float:
    status = _MemoryStatus()
    status.dwLength = ctypes.sizeof(status)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return status.ullTotalPhys / 2**30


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
                f"  {name:<28} {seconds:8.2f} s  peak +{record['step_extra_gib']:.2f} GiB "
                f"(private {peak[0]:.2f})  free {free_before:.1f} -> {record['free_after_gib']:.1f} GiB",
                flush=True,
            )

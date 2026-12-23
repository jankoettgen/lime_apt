"""Threads for block-wise computations (issue #68): how many, and running blocks on them in order.

NumPy releases the GIL inside the kernels that dominate the block loops of this package
(`np.histogramdd`/`np.searchsorted`, sorting), so the blocks of one computation can run on a
thread pool of the same process: measured on a dataset of 122 million ions (8 cores), 6.6 to 7.3
cores busy at 8 threads. Every thread holds the temporaries of one block, so the number of
threads is bounded by memory as well as by cores (`thread_count`), and never exceeds the number
of blocks: a thread more than blocks would only hold memory.

Memory: the threads may take what the system has free (`free_memory_bytes`) less a reserve for
the rest of the system and the program (`memory_reserve_bytes`). The memory-mapped .epos files
(`register_mapping`, called by `lime_apt.io.epos.read_epos`) take a special place in it. Their
pages, once read, are clean copies of the file, which the operating system can drop at once and
read again later, so the system does not run short of memory over them. But every computation
goes through them -- every pass over x, y and z reads the whole file, since the records
interleave all fields --, so a thread pool that planned on their room would push out the very
pages the next block reads, and turn every pass into disk reads. Hence:

- They are not counted as free. Windows (`ullAvailPhys` of `GlobalMemoryStatusEx`) does not count
  pages in a working set as available anyway; Linux counts the page cache in `MemAvailable`, so
  the files' pages in it (`mincore`) are taken off (`free_memory_bytes`).
- They lower the reserve instead (`memory_reserve_bytes`): of the 4 GiB, as much as the files'
  resident pages cover, down to 1 GiB. What the reserve is for -- room the system can get at once
  -- they provide: the system drops them before it pages out anything. With a 5.0 GiB dataset loaded
  (all of it mapped and resident) the threads may use all but 1 GiB of the free memory,
  where they kept 4 GiB before: with 5 GiB free, 4 GiB instead of 1 GiB for the threads.
- Resident: Windows, the process's shareable working set (`WorkingSetSize` less
  `PrivateWorkingSetSize` of `GetProcessMemoryInfo`), at most the mapped files' size -- the
  per-page query `QueryWorkingSetEx` gives the same 5.0 GiB there, but takes 0.5 s; Linux,
  `mincore` over each mapping (page cache, whether this process maps the page or not).

A file on a network drive is the exception: its pages do not cover the reserve, which then stays
the full 4 GiB truly free, for a page the system drops has to be read over the network again
(`_network_reason`). Windows: a UNC path, or `GetDriveTypeW` = `DRIVE_REMOTE` for its drive;
Linux: the file system type of its mount in `/proc/self/mountinfo` (`NETWORK_FILE_SYSTEMS`). A file
whose location cannot be determined (no drive type, no mount found, another system) counts as on
a network drive. Determined once per file and logged once, with the path and the reason. Its pages
in the page cache are still not free memory on Linux. On Windows the shareable working set cannot
be split by file, so a network file in it is taken as wholly resident (the local files cover the
reserve only with what is left beside it).

Counting the files' pages as free memory instead (the other way considered) would let the threads
take them: with such a dataset loaded and 5 GiB free, 6.4 GiB of threads, the reserve then made of nothing
but the file's own pages, every one of which the computation needs again in its next pass.

`LIME_MAX_THREADS` (an integer >= 1, in the environment) lowers the upper bound of 8; an invalid
value is ignored, and logged once.

`ordered_map` runs a function over blocks on such a pool and hands back the results in block
order, never in the order the threads finish: a sum of floating-point numbers built from them
in that order is bit-identical to the one-thread loop. It hands at most `2 * n_threads` blocks
to the pool ahead, and checks a cancel event before every block starts.
"""

from __future__ import annotations

import ctypes
import logging
import ntpath
import os
import posixpath
import re
import sys
import threading
import weakref
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TypeVar

import numpy as np

from lime_apt.core.pairs import Cancelled

log = logging.getLogger(__name__)

MAX_THREADS = 8
MEMORY_RESERVE_BYTES = 4 << 30  # left free for the rest of the system and the program
MIN_FREE_BYTES = 1 << 30  # left free however much of the reserve mapped files cover
MAX_THREADS_VARIABLE = "LIME_MAX_THREADS"
# file system types (/proc/self/mountinfo) of network drives on Linux
NETWORK_FILE_SYSTEMS = frozenset({"nfs", "nfs4", "cifs", "smb3", "sshfs", "fuse.sshfs"})
_DRIVE_UNKNOWN, _DRIVE_NO_ROOT_DIR, _DRIVE_REMOTE = 0, 1, 4  # GetDriveTypeW

T = TypeVar("T")
R = TypeVar("R")

_mappings: dict[int, weakref.ref] = {}  # the memory-mapped files of the loaded datasets, by id
_reported_invalid: set[str] = set()
_locations: dict[str | None, str | None] = {}  # file name -> why it counts as on a network drive (None: local)


class _MemoryStatus(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


class _ProcessCounters(ctypes.Structure):
    """`PROCESS_MEMORY_COUNTERS_EX2` (Windows 10 1809 and later)."""

    _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + [
        (name, ctypes.c_size_t)
        for name in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                     "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage",
                     "PrivateUsage", "PrivateWorkingSetSize", "SharedCommitUsage")
    ]  # fmt: skip


if sys.platform == "win32":
    # LIME's own handles on the system libraries, with the prototypes set here only:
    # `ctypes.windll.kernel32` and `psapi` are shared by the whole process, and a host program's
    # own calls through them must not meet a `restype` or `argtypes` of ours (issue #147).
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _psapi = ctypes.WinDLL("psapi")
    _kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    _psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]


def register_mapping(array) -> None:
    """Note a memory-mapped file (an `np.memmap` over all of it) as a dataset's: its resident pages
    lower the reserve (`memory_reserve_bytes`), unless it lies on a network drive. Held weakly (an array is not hashable, so by id):
    it counts as long as it lives."""
    key = id(array)
    _mappings[key] = weakref.ref(array, lambda _ref, key=key: _mappings.pop(key, None))
    _is_local(array)  # the location determined (and logged) when the file is loaded


def _live_mappings() -> list:
    return [array for ref in list(_mappings.values()) if (array := ref()) is not None]


def _windows_drive_type(root: str) -> int:
    return int(_kernel32.GetDriveTypeW(ctypes.c_wchar_p(root)))


def _read_mountinfo() -> str | None:
    try:
        with open("/proc/self/mountinfo", encoding="utf-8", errors="surrogateescape") as mountinfo:
            return mountinfo.read()
    except OSError:
        return None


def _unescape_mount_point(text: str) -> str:
    """A mount point as `/proc/self/mountinfo` writes it: space, tab, newline and backslash as
    three octal digits after a backslash."""
    return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), text)


def _windows_network_reason(path: str) -> str | None:
    if path.startswith(("\\\\?\\UNC\\", "//?/UNC/")) or (
        path[:2] in ("\\\\", "//") and path[2:3] not in ("?", ".")
    ):
        return "UNC path"
    drive, _ = ntpath.splitdrive(path.removeprefix("\\\\?\\"))
    if len(drive) != 2 or drive[1] != ":":
        return "its location cannot be determined (no drive letter)"
    root = drive.upper() + "\\"
    kind = _windows_drive_type(root)
    if kind == _DRIVE_REMOTE:
        return f"drive {root} is a network drive (DRIVE_REMOTE)"
    if kind in (_DRIVE_UNKNOWN, _DRIVE_NO_ROOT_DIR):
        return f"its location cannot be determined (drive {root}: GetDriveTypeW {kind})"
    return None


def _linux_network_reason(path: str) -> str | None:
    text = _read_mountinfo()
    if not text:
        return "its location cannot be determined (/proc/self/mountinfo not readable)"
    path = posixpath.realpath(path)  # mountinfo is POSIX, whatever os.path is
    best = None  # (mount point, file system type) of the deepest mount holding the file; the last one on a point
    for line in text.splitlines():
        fields, separator, rest = line.partition(" - ")
        fields, rest = fields.split(), rest.split()
        if not separator or len(fields) < 5 or not rest:
            continue
        mount = _unescape_mount_point(fields[4])
        if not (mount == "/" or path == mount or path.startswith(mount.rstrip("/") + "/")):
            continue
        if best is None or len(mount) >= len(best[0]):
            best = (mount, rest[0])
    if best is None:
        return "its location cannot be determined (no mount found in /proc/self/mountinfo)"
    if best[1] in NETWORK_FILE_SYSTEMS:
        return f"mounted from a network drive ({best[1]} on {best[0]})"
    return None


def _network_reason(path: str | None) -> str | None:
    """Why the file at `path` counts as on a network drive (its pages then do not cover the
    reserve, module docstring), or None for a local file. A location that cannot be determined
    counts as a network drive."""
    if not path:
        return "its location cannot be determined (no file name)"
    path = os.fspath(path)
    if sys.platform == "win32":
        return _windows_network_reason(path)
    if sys.platform.startswith("linux"):
        return _linux_network_reason(path)
    return f"its location cannot be determined (not determined on {sys.platform})"


def _is_local(array) -> bool:
    """Whether a mapped file's pages cover the reserve; determined once per file name, and the
    first time a file counts as on a network drive, logged with its path and the reason."""
    name = getattr(array, "filename", None)
    name = None if name is None else os.fspath(name)
    if name not in _locations:
        reason = _locations[name] = _network_reason(name)
        if reason is not None:
            log.info("%s treated as on a network drive: %s; its pages do not cover the memory reserve", name, reason)
    return _locations[name] is None


def network_reason_of(array) -> str | None:
    """Why the mapped file behind `array` (an `np.memmap`, or a field of one) counts as on a network
    drive, or None for a local file; determined, and logged, as `register_mapping` does."""
    _is_local(array)
    name = getattr(array, "filename", None)
    return _locations[None if name is None else os.fspath(name)]


@dataclass(frozen=True)
class MemoryState:
    """The memory of the system and of this process at one moment (`memory_state`), in bytes; None
    where the system does not say. For the log (`lime_apt.app._diagnostics`), not for decisions:
    the threads go by `free_memory_bytes` and `memory_reserve_bytes`.

    `commit_left` is what can still be committed (Windows: `ullAvailPageFile`, the commit limit --
    RAM plus page file -- less what all processes have committed; Linux: `CommitLimit` less
    `Committed_AS`). An allocation beyond it fails, in Python as `MemoryError`, in native code (a
    driver, Qt) often as a crash without one. On Linux the limit binds only with strict overcommit
    (`vm.overcommit_memory` 2, `overcommit_mode`); otherwise `Committed_AS` may exceed it by far (the
    difference went negative, -4.7 GiB on an 8 GiB machine, issue #129), so `commit_limit` and
    `commit_left` are None there and `free_ram` (`MemAvailable`) is the measure (`commit_binds`).
    `private` is the process's private commit (Windows `PrivateUsage`; Linux `RssAnon`, its
    resident part)."""

    total_ram: int | None = None
    free_ram: int | None = None  # Windows ullAvailPhys, Linux MemAvailable
    commit_limit: int | None = None
    commit_left: int | None = None
    working_set: int | None = None
    private: int | None = None
    overcommit_mode: int | None = None  # Linux: vm.overcommit_memory (0 heuristic, 1 always, 2 strict); else None

    @property
    def commit_binds(self) -> bool:
        """Whether the commit limit is what an allocation fails at: Windows (no overcommit mode), and
        Linux with strict overcommit. With overcommit (Linux 0 or 1) the free memory, `MemAvailable`,
        is the measure."""
        return self.overcommit_mode not in (0, 1)


def _windows_memory_state() -> MemoryState:
    status = _MemoryStatus()
    status.dwLength = ctypes.sizeof(status)
    system = {}
    if _kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        system = {
            "total_ram": int(status.ullTotalPhys),
            "free_ram": int(status.ullAvailPhys),
            "commit_limit": int(status.ullTotalPageFile),
            "commit_left": int(status.ullAvailPageFile),
        }
    counters = _ProcessCounters()
    counters.cb = ctypes.sizeof(counters)
    process = {}
    if _psapi.GetProcessMemoryInfo(_kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        process = {"working_set": int(counters.WorkingSetSize), "private": int(counters.PrivateUsage)}
    return MemoryState(**system, **process)


def _proc_kib(path: str, names: tuple[str, ...]) -> dict[str, int]:
    found = {}
    try:
        with open(path, encoding="ascii") as text:
            for line in text:
                key, _, rest = line.partition(":")
                if key in names:
                    found[key] = int(rest.split()[0]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return found


def _overcommit_mode(path: str = "/proc/sys/vm/overcommit_memory") -> int | None:
    try:
        with open(path, encoding="ascii") as text:
            return int(text.read().strip())
    except (OSError, ValueError):
        return None


def _linux_memory_state(
    meminfo: str = "/proc/meminfo", status: str = "/proc/self/status", overcommit: str = "/proc/sys/vm/overcommit_memory"
) -> MemoryState:
    system = _proc_kib(meminfo, ("MemTotal", "MemAvailable", "CommitLimit", "Committed_AS"))
    process = _proc_kib(status, ("VmRSS", "RssAnon"))
    mode = _overcommit_mode(overcommit)
    limit = left = None
    if mode == 2 and "CommitLimit" in system and "Committed_AS" in system:  # only then it binds (`MemoryState`)
        limit, left = system["CommitLimit"], system["CommitLimit"] - system["Committed_AS"]
    return MemoryState(
        total_ram=system.get("MemTotal"),
        free_ram=system.get("MemAvailable"),
        commit_limit=limit,
        commit_left=left,
        working_set=process.get("VmRSS"),
        private=process.get("RssAnon"),
        overcommit_mode=mode,
    )


def memory_state() -> MemoryState:
    """`MemoryState` now: two system calls on Windows, two small files on Linux (microseconds; not
    for a tight loop all the same); empty elsewhere."""
    if sys.platform == "win32":
        return _windows_memory_state()
    if sys.platform.startswith("linux"):
        return _linux_memory_state()
    return MemoryState()


def _windows_available() -> int | None:
    status = _MemoryStatus()
    status.dwLength = ctypes.sizeof(status)
    if _kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return int(status.ullAvailPhys)
    return None


def _windows_shareable_working_set() -> int | None:
    """`WorkingSetSize - PrivateWorkingSetSize` of this process (mapped files and program images
    in its working set), or None where the counters are not available."""
    counters = _ProcessCounters()
    counters.cb = ctypes.sizeof(counters)
    if not _psapi.GetProcessMemoryInfo(_kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        return None
    return max(0, int(counters.WorkingSetSize) - int(counters.PrivateWorkingSetSize))


def _linux_mem_available() -> int | None:
    try:
        with open("/proc/meminfo", encoding="ascii") as meminfo:
            for line in meminfo:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None


def _linux_resident(mappings: list) -> int:
    """Bytes of the mapped files in the page cache (`mincore` over each mapping); 0 where it
    cannot be asked."""
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        mincore = libc.mincore
    except (OSError, AttributeError):
        return 0
    mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    page = os.sysconf("SC_PAGE_SIZE")
    total = 0
    for array in mappings:
        address, length = int(array.ctypes.data), int(array.nbytes)
        start = address - address % page
        length += address - start
        n_pages = -(-length // page)
        if n_pages == 0:
            continue
        vector = np.zeros(n_pages, dtype=np.uint8)
        if mincore(ctypes.c_void_p(start), ctypes.c_size_t(length), vector.ctypes.data_as(ctypes.c_void_p)) != 0:
            continue
        total += min(int((vector & 1).sum()) * page, int(array.nbytes))
    return total


def mapped_resident_bytes() -> int:
    """Bytes of the registered mapped files (`register_mapping`) on local drives resident in
    memory (see the module docstring for how each system is asked, and for the network drives);
    0 without any or where it cannot be asked."""
    mappings = _live_mappings()
    local = [array for array in mappings if _is_local(array)]
    if not local:
        return 0
    if sys.platform == "win32":
        shareable = _windows_shareable_working_set()
        if shareable is None:
            return 0
        remote = sum(int(array.nbytes) for array in mappings if not any(array is a for a in local))
        return max(0, min(sum(int(array.nbytes) for array in local), shareable - remote))
    return _linux_resident(local)


def free_memory_bytes() -> int | None:
    """Physical memory available to a new allocation without dropping the pages of the mapped
    files (Windows: `GlobalMemoryStatusEx`, `ullAvailPhys`; Linux: `MemAvailable` of
    `/proc/meminfo`, less the mapped files' pages in the page cache); None where neither is
    available."""
    if sys.platform == "win32":
        return _windows_available()
    available = _linux_mem_available()
    if available is None:
        return None
    mappings = _live_mappings()
    return max(0, available - _linux_resident(mappings)) if mappings else available


def memory_reserve_bytes(reserve_bytes: int = MEMORY_RESERVE_BYTES) -> int:
    """What a computation leaves of the free memory: `reserve_bytes`, less the resident pages of
    the mapped files (`mapped_resident_bytes`), but at least `MIN_FREE_BYTES` (module docstring)."""
    return max(min(MIN_FREE_BYTES, reserve_bytes), reserve_bytes - mapped_resident_bytes())


def max_threads_from_environment() -> int | None:
    """`LIME_MAX_THREADS` as an integer >= 1, or None (unset, or invalid: then logged once)."""
    text = os.environ.get(MAX_THREADS_VARIABLE)
    if text is None or not text.strip():
        return None
    try:
        value = int(text.strip())
    except ValueError:
        value = 0
    if value >= 1:
        return value
    if text not in _reported_invalid:
        _reported_invalid.add(text)
        log.warning("%s=%r ignored: it must be an integer of at least 1", MAX_THREADS_VARIABLE, text)
    return None


def thread_count(
    per_thread_bytes: int,
    fixed_bytes: int = 0,
    *,
    n_blocks: int | None = None,
    purpose: str = "",
    max_threads: int = MAX_THREADS,
    reserve_bytes: int = MEMORY_RESERVE_BYTES,
    log_choice: bool = True,
) -> int:
    """How many threads a block-wise computation may use: at most `max_threads` (lowered by
    `LIME_MAX_THREADS`), the number of logical processors and `n_blocks` (the blocks it has, if
    given), and only as many as leave the reserve (`memory_reserve_bytes(reserve_bytes)`) of the
    free memory (`free_memory_bytes`) untouched when every thread needs `per_thread_bytes` and
    the whole computation `fixed_bytes` on top; at least 1. Logged once per call (`purpose` names
    it), unless `log_choice` is False (a preparatory step of a computation that logs its own)."""
    cores = os.cpu_count() or 1
    limit = max_threads
    environment = max_threads_from_environment()
    if environment is not None:
        limit = min(limit, environment)
    n = max(1, min(limit, cores))
    if n_blocks is not None:
        n = max(1, min(n, n_blocks))
    free = free_memory_bytes()
    reserve = None
    if free is not None and per_thread_bytes > 0:
        reserve = memory_reserve_bytes(reserve_bytes)
        room = free - reserve - fixed_bytes
        n = max(1, min(n, room // per_thread_bytes))
    if not log_choice:
        return int(n)
    free_text = "unknown" if free is None else f"{free / 2**30:.1f} GiB"
    reserve_text = "" if reserve is None else f", reserve {reserve / 2**30:.1f} GiB"
    log.info(
        "%s: %d thread(s) (logical processors %d, limit %d, blocks %s, free memory %s%s, %.2f GiB per thread, "
        "%.2f GiB fixed)",
        purpose or "block computation", n, cores, limit, "?" if n_blocks is None else n_blocks, free_text,
        reserve_text, per_thread_bytes / 2**30, fixed_bytes / 2**30,
    )  # fmt: skip
    return int(n)


def ordered_map(
    function: Callable[[T], R],
    items: Iterable[T],
    n_threads: int,
    cancel: threading.Event | None = None,
) -> Iterator[R]:
    """`function(item)` for every item, yielded in the order of `items`.

    With `n_threads > 1` the calls run on a thread pool of `n_threads`; up to `2 * n_threads`
    items are handed to it ahead, so that a thread that is done does not wait for the oldest
    item to be collected (measured on the volume counts of 122 million ions: 6.0 instead of
    6.1 s, 4.7 instead of 4.9 s). With 1 they run one after the other on the calling thread.
    `cancel` is checked before every item starts, on whichever thread: once it is set, no
    further item starts, the ones running are waited for, and `lime_apt.core.pairs.Cancelled` is
    raised. An exception in a call is raised here (after the calls running have ended), and no
    further item starts."""
    if n_threads <= 1:
        for item in items:
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            yield function(item)
        return
    stop = threading.Event()  # set when this generator ends early: queued items do not start

    def guarded(item):
        if stop.is_set() or (cancel is not None and cancel.is_set()):
            raise Cancelled()
        return function(item)

    pending: deque = deque()
    iterator = iter(items)
    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        try:
            exhausted = False
            while True:
                while not exhausted and len(pending) < 2 * n_threads:
                    if cancel is not None and cancel.is_set():
                        raise Cancelled()
                    try:
                        item = next(iterator)
                    except StopIteration:
                        exhausted = True
                        break
                    pending.append(pool.submit(guarded, item))
                if not pending:
                    return
                yield pending.popleft().result()
        finally:
            # leaving early (cancel, an error, the consumer stopped): start nothing more, and let
            # the calls running end before the pool is shut down
            stop.set()
            for future in pending:
                future.cancel()

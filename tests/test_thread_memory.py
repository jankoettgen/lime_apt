"""Memory accounting of `core.threads.thread_count` (follow-up of issue #68), with faked operating
system values for Windows and Linux.

The memory-mapped .epos files are not free memory (the computation reads them on every pass), but
the system can drop their pages at once, so they cover the 4 GiB reserve down to 1 GiB. Windows
does not count them as available anyway (`ullAvailPhys`), Linux counts the page cache in
`MemAvailable`: the same situation must give the same number of threads on both. Never more threads
than blocks; `LIME_MAX_THREADS` lowers the bound of 8, an invalid value is ignored and logged once.

A file on a network drive (Windows `GetDriveTypeW` = `DRIVE_REMOTE` or a UNC path, Linux a network
file system type in `/proc/self/mountinfo`), or one whose location cannot be determined, does not
cover the reserve: a page the system drops would have to be read over the network again.
"""

import logging
import subprocess
import sys

import numpy as np
import pytest

from lime_apt.core import threads

GIB = 1 << 30


DRIVE_UNKNOWN, DRIVE_NO_ROOT_DIR, DRIVE_REMOVABLE, DRIVE_FIXED, DRIVE_REMOTE, DRIVE_CDROM, DRIVE_RAMDISK = range(7)

# /proc/self/mountinfo of a machine with a local root, the lab server over NFS under /mnt/lab, a
# local disk mounted inside it, and a CIFS share whose mount point holds a space (escaped \040)
MOUNTINFO = """\
22 1 8:2 / / rw,relatime shared:1 - ext4 /dev/sda2 rw
23 22 0:21 / /proc rw,nosuid,nodev,noexec,relatime shared:13 - proc proc rw
40 22 0:45 / /mnt/lab rw,relatime shared:30 - nfs4 server:/export rw,vers=4.2
41 40 8:17 / /mnt/lab/scratch rw,relatime shared:31 - xfs /dev/sdb1 rw
42 22 0:46 / /media/lab\\040share rw,relatime shared:32 - cifs //server/share rw
"""


class _FakeMapping:
    """Stands in for a registered `np.memmap` (only `nbytes`, `filename` and `ctypes.data` are read)."""

    def __init__(self, nbytes, filename):
        self.nbytes = nbytes
        self.filename = filename


def _windows(monkeypatch, *, available, shareable, mapped, remote=()):
    """`mapped` on the local drive C:, `remote` on the network drive N:."""
    monkeypatch.setattr(threads.sys, "platform", "win32")
    monkeypatch.setattr(threads, "_windows_available", lambda: available)
    monkeypatch.setattr(threads, "_windows_shareable_working_set", lambda: shareable)
    types = {"C:\\": DRIVE_FIXED, "N:\\": DRIVE_REMOTE}
    monkeypatch.setattr(threads, "_windows_drive_type", lambda root: types.get(root, DRIVE_NO_ROOT_DIR), raising=False)
    files = [_FakeMapping(m, f"C:\\data\\local{k}.epos") for k, m in enumerate(mapped)]
    files += [_FakeMapping(m, f"N:\\data\\remote{k}.epos") for k, m in enumerate(remote)]
    monkeypatch.setattr(threads, "_live_mappings", lambda: files)


def _linux(monkeypatch, *, mem_available, cached, mapped, remote=()):
    """`MemAvailable` includes the page cache, `cached` of it the mapped files' pages (filled in
    the order of the files: the local ones first). `mapped` on the local root, `remote` on NFS."""
    monkeypatch.setattr(threads.sys, "platform", "linux")
    monkeypatch.setattr(threads, "_linux_mem_available", lambda: mem_available)
    files = [_FakeMapping(m, f"/data/local{k}.epos") for k, m in enumerate(mapped)]
    files += [_FakeMapping(m, f"/mnt/lab/remote{k}.epos") for k, m in enumerate(remote)]

    def resident(mappings):
        left, total = cached, 0
        for file in files:
            part = min(left, file.nbytes)
            left -= part
            total += part if any(m is file for m in mappings) else 0
        return total

    monkeypatch.setattr(threads, "_linux_resident", resident)
    monkeypatch.setattr(threads, "_read_mountinfo", lambda: MOUNTINFO, raising=False)
    monkeypatch.setattr(threads, "_live_mappings", lambda: files)


@pytest.fixture(autouse=True)
def _sixteen_cores(monkeypatch):
    monkeypatch.setattr(threads.os, "cpu_count", lambda: 16)
    monkeypatch.delenv(threads.MAX_THREADS_VARIABLE, raising=False)
    monkeypatch.setattr(threads, "_locations", {}, raising=False)  # every test determines (and logs) afresh


def test_without_a_mapping_the_reserve_is_four_gib(monkeypatch):
    _windows(monkeypatch, available=5 * GIB, shareable=GIB // 10, mapped=[])
    assert threads.memory_reserve_bytes() == 4 * GIB
    assert threads.thread_count(GIB // 4) == 4  # 1 GiB of room


def test_windows_a_resident_mapping_lowers_the_reserve_to_one_gib(monkeypatch):
    """A dataset of 122 million ions loaded: 5.0 GiB mapped and resident, 5 GiB free (measured 2026-10-25)."""
    _windows(monkeypatch, available=5 * GIB, shareable=5 * GIB, mapped=[5 * GIB])
    assert threads.mapped_resident_bytes() == 5 * GIB
    assert threads.memory_reserve_bytes() == GIB
    assert threads.thread_count(GIB // 2) == 8  # 4 GiB of room: 8 threads of 0.5 GiB
    assert threads.thread_count(GIB) == 4


def test_windows_a_partly_resident_mapping_covers_only_its_resident_part(monkeypatch):
    _windows(monkeypatch, available=5 * GIB, shareable=GIB + GIB // 2, mapped=[5 * GIB])
    assert threads.memory_reserve_bytes() == 4 * GIB - (GIB + GIB // 2)


def test_windows_program_images_do_not_count_beyond_the_mapped_files(monkeypatch):
    """The shareable working set also holds the program's DLLs: never more than the files' size."""
    _windows(monkeypatch, available=5 * GIB, shareable=GIB, mapped=[GIB // 2])
    assert threads.mapped_resident_bytes() == GIB // 2
    _windows(monkeypatch, available=5 * GIB, shareable=None, mapped=[5 * GIB])  # counters not available
    assert threads.mapped_resident_bytes() == 0 and threads.memory_reserve_bytes() == 4 * GIB


def test_linux_the_page_cache_of_the_mapping_is_not_counted_as_free(monkeypatch):
    """`MemAvailable` holds the 5 GiB of cached file pages: taken off the free memory, and they
    cover the reserve -- the same room as on Windows with the same machine state."""
    _linux(monkeypatch, mem_available=10 * GIB, cached=5 * GIB, mapped=[5 * GIB])
    assert threads.free_memory_bytes() == 5 * GIB
    assert threads.memory_reserve_bytes() == GIB
    linux = [threads.thread_count(per) for per in (GIB // 4, GIB // 2, GIB, 3 * GIB)]
    _windows(monkeypatch, available=5 * GIB, shareable=5 * GIB, mapped=[5 * GIB])
    windows = [threads.thread_count(per) for per in (GIB // 4, GIB // 2, GIB, 3 * GIB)]
    assert linux == windows == [8, 8, 4, 1]


def test_linux_without_a_mapping_mem_available_is_the_free_memory(monkeypatch):
    _linux(monkeypatch, mem_available=10 * GIB, cached=0, mapped=[])
    assert threads.free_memory_bytes() == 10 * GIB and threads.memory_reserve_bytes() == 4 * GIB


@pytest.mark.parametrize("system", ["windows", "linux"])
def test_the_threads_never_take_the_last_gib_nor_the_files_pages(monkeypatch, system):
    """Whatever the mapping, what the threads may take leaves at least 1 GiB truly free, and at
    least 4 GiB the system can get at once (free plus the files' droppable pages)."""
    monkeypatch.setattr(threads.os, "cpu_count", lambda: 1000)
    per_thread = GIB // 8
    for free in (0, GIB, 3 * GIB, 5 * GIB, 9 * GIB):
        for resident in (0, GIB, 3 * GIB, 6 * GIB):
            mapped = [resident] if resident else []
            if system == "windows":
                _windows(monkeypatch, available=free, shareable=resident, mapped=mapped)
            else:
                _linux(monkeypatch, mem_available=free + resident, cached=resident, mapped=mapped)
            n = threads.thread_count(per_thread, max_threads=1000)
            if n > 1:  # one thread always runs
                assert free - n * per_thread >= GIB
                assert free - n * per_thread + resident >= 4 * GIB


def test_never_more_threads_than_blocks(monkeypatch):
    _windows(monkeypatch, available=64 * GIB, shareable=0, mapped=[])
    assert threads.thread_count(1 << 20, n_blocks=1) == 1
    assert threads.thread_count(1 << 20, n_blocks=3) == 3
    assert threads.thread_count(1 << 20, n_blocks=100) == 8
    assert threads.thread_count(1 << 20, n_blocks=0) == 1


def test_lime_max_threads_lowers_the_bound(monkeypatch):
    _windows(monkeypatch, available=64 * GIB, shareable=0, mapped=[])
    monkeypatch.setenv(threads.MAX_THREADS_VARIABLE, "3")
    assert threads.thread_count(1 << 20) == 3
    monkeypatch.setenv(threads.MAX_THREADS_VARIABLE, " 1 ")
    assert threads.thread_count(1 << 20) == 1
    monkeypatch.setenv(threads.MAX_THREADS_VARIABLE, "32")  # lowers only: still 8
    assert threads.thread_count(1 << 20) == 8


@pytest.mark.parametrize("value", ["0", "-2", "four", "2.5", ""])
def test_an_invalid_lime_max_threads_is_ignored_and_logged_once(monkeypatch, caplog, value):
    _windows(monkeypatch, available=64 * GIB, shareable=0, mapped=[])
    threads._reported_invalid.discard(value)
    monkeypatch.setenv(threads.MAX_THREADS_VARIABLE, value)
    with caplog.at_level(logging.WARNING, logger="lime_apt.core.threads"):
        assert threads.thread_count(1 << 20) == 8
        assert threads.thread_count(1 << 20) == 8
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING and threads.MAX_THREADS_VARIABLE in r.getMessage()]
    assert len(warnings) == (0 if value == "" else 1)


@pytest.mark.parametrize("system", ["windows", "linux"])
def test_a_file_on_a_network_drive_does_not_cover_the_reserve(monkeypatch, system):
    """The same 5 GiB resident, 5 GiB free as that dataset on the local disk: the full 4 GiB stay free."""
    if system == "windows":
        _windows(monkeypatch, available=5 * GIB, shareable=5 * GIB, mapped=[], remote=[5 * GIB])
    else:
        _linux(monkeypatch, mem_available=10 * GIB, cached=5 * GIB, mapped=[], remote=[5 * GIB])
    assert threads.free_memory_bytes() == 5 * GIB  # its pages are still not free memory
    assert threads.mapped_resident_bytes() == 0
    assert threads.memory_reserve_bytes() == 4 * GIB
    assert threads.thread_count(GIB // 2) == 2  # 1 GiB of room, where the local file gives 4 GiB


@pytest.mark.parametrize("system", ["windows", "linux"])
def test_with_a_local_and_a_network_file_only_the_local_one_covers_the_reserve(monkeypatch, system):
    if system == "windows":
        # the shareable working set cannot be split by file: the network file is taken as resident
        _windows(monkeypatch, available=5 * GIB, shareable=4 * GIB, mapped=[2 * GIB], remote=[3 * GIB])
        assert threads.mapped_resident_bytes() == GIB
        _windows(monkeypatch, available=5 * GIB, shareable=5 * GIB, mapped=[2 * GIB], remote=[3 * GIB])
        assert threads.mapped_resident_bytes() == 2 * GIB
    else:
        _linux(monkeypatch, mem_available=10 * GIB, cached=5 * GIB, mapped=[2 * GIB], remote=[3 * GIB])
        assert threads.free_memory_bytes() == 5 * GIB
        assert threads.mapped_resident_bytes() == 2 * GIB
    assert threads.memory_reserve_bytes() == 2 * GIB


@pytest.mark.parametrize(
    ("path", "types", "remote", "reason"),
    [
        ("C:\\data\\a.epos", {"C:\\": DRIVE_FIXED}, False, None),
        ("e:\\a.epos", {"E:\\": DRIVE_REMOVABLE}, False, None),
        ("R:\\a.epos", {"R:\\": DRIVE_RAMDISK}, False, None),
        ("N:\\data\\a.epos", {"N:\\": DRIVE_REMOTE}, True, "DRIVE_REMOTE"),
        ("\\\\server\\share\\a.epos", {}, True, "UNC"),
        ("//server/share/a.epos", {}, True, "UNC"),
        ("\\\\?\\UNC\\server\\share\\a.epos", {}, True, "UNC"),
        ("\\\\?\\C:\\data\\a.epos", {"C:\\": DRIVE_FIXED}, False, None),
        ("X:\\a.epos", {"X:\\": DRIVE_NO_ROOT_DIR}, True, "cannot be determined"),
        ("Y:\\a.epos", {"Y:\\": DRIVE_UNKNOWN}, True, "cannot be determined"),
        ("a.epos", {}, True, "cannot be determined"),  # no drive (never from np.memmap, whose name is absolute)
    ],
)
def test_windows_network_drive_detection(monkeypatch, path, types, remote, reason):
    monkeypatch.setattr(threads.sys, "platform", "win32")
    asked = []
    monkeypatch.setattr(threads, "_windows_drive_type", lambda root: asked.append(root) or types.get(root, DRIVE_NO_ROOT_DIR))
    got = threads._network_reason(path)
    assert (got is not None) == remote
    if reason is not None:
        assert reason in got
    if "UNC" in (reason or ""):
        assert not asked  # a UNC path needs no question to the system


@pytest.mark.parametrize(
    ("path", "remote", "reason"),
    [
        ("/opt/data/a.epos", False, None),  # on the local root file system
        ("/mnt/lab/a.epos", True, "nfs4"),
        ("/mnt/lab", True, "nfs4"),
        ("/mnt/lab/scratch/a.epos", False, None),  # a local disk mounted inside the NFS share
        ("/mnt/lab2/a.epos", False, None),  # not under /mnt/lab: a prefix of the name is not a mount
        ("/media/lab share/a.epos", True, "cifs"),
        ("/proc/x", False, None),
    ],
)
def test_linux_network_drive_detection(monkeypatch, path, remote, reason):
    monkeypatch.setattr(threads.sys, "platform", "linux")
    monkeypatch.setattr(threads, "_read_mountinfo", lambda: MOUNTINFO)
    monkeypatch.setattr(threads.os.path, "realpath", lambda p: p)
    got = threads._network_reason(path)
    assert (got is not None) == remote
    if reason is not None:
        assert reason in got and ("/media/lab share" in got or "/mnt/lab" in got)


@pytest.mark.parametrize("fs_type", ["nfs", "nfs4", "cifs", "smb3", "sshfs", "fuse.sshfs"])
def test_linux_every_network_file_system_type(monkeypatch, fs_type):
    monkeypatch.setattr(threads.sys, "platform", "linux")
    monkeypatch.setattr(threads.os.path, "realpath", lambda p: p)
    mountinfo = f"22 1 8:2 / / rw - ext4 /dev/sda2 rw\n50 22 0:50 / /srv/data rw - {fs_type} host:/x rw\n"
    monkeypatch.setattr(threads, "_read_mountinfo", lambda: mountinfo)
    assert fs_type in threads._network_reason("/srv/data/a.epos")
    assert threads._network_reason("/srv/a.epos") is None


def test_linux_the_last_mount_on_a_mount_point_counts(monkeypatch):
    """A file system mounted over another on the same point hides it."""
    monkeypatch.setattr(threads.sys, "platform", "linux")
    monkeypatch.setattr(threads.os.path, "realpath", lambda p: p)
    first = "22 1 8:2 / / rw - ext4 /dev/sda2 rw\n50 22 0:50 / /srv rw - nfs host:/x rw\n"
    second = first + "51 50 8:3 / /srv rw - ext4 /dev/sdc1 rw\n"
    monkeypatch.setattr(threads, "_read_mountinfo", lambda: first)
    assert threads._network_reason("/srv/a.epos") is not None
    monkeypatch.setattr(threads, "_read_mountinfo", lambda: second)
    assert threads._network_reason("/srv/a.epos") is None


@pytest.mark.parametrize("mountinfo", [None, "", "garbage without separator\n"])
def test_linux_an_unknown_location_counts_as_a_network_drive(monkeypatch, mountinfo):
    monkeypatch.setattr(threads.sys, "platform", "linux")
    monkeypatch.setattr(threads.os.path, "realpath", lambda p: p)
    monkeypatch.setattr(threads, "_read_mountinfo", lambda: mountinfo)
    assert "cannot be determined" in threads._network_reason("/data/a.epos")


def test_without_a_file_name_or_on_another_system_the_location_is_unknown(monkeypatch):
    monkeypatch.setattr(threads.sys, "platform", "darwin")
    assert "cannot be determined" in threads._network_reason("/Users/u/a.epos")
    assert "cannot be determined" in threads._network_reason(None)


def test_the_network_drive_is_logged_once_with_path_and_reason(monkeypatch, caplog):
    _linux(monkeypatch, mem_available=10 * GIB, cached=5 * GIB, mapped=[GIB], remote=[5 * GIB])
    with caplog.at_level(logging.INFO, logger="lime_apt.core.threads"):
        for _ in range(3):
            threads.memory_reserve_bytes()
            threads.thread_count(GIB // 2)
    records = [r.getMessage() for r in caplog.records if "network" in r.getMessage()]
    assert len(records) == 1, records
    assert "/mnt/lab/remote0.epos" in records[0] and "nfs4" in records[0]
    assert not [r for r in caplog.records if "/data/local0.epos" in r.getMessage()]  # a local file is not logged


def test_the_running_system_locates_a_local_file(tmp_path):
    """The real `/proc/self/mountinfo` (or `GetDriveTypeW`) answers for the test's own directory."""
    path = tmp_path / "a.epos"
    path.write_bytes(b"0" * 44)
    import sys

    if sys.platform not in ("win32", "linux"):
        pytest.skip("only Windows and Linux are located")
    reason = threads._network_reason(str(path))
    assert reason is None or "cannot be determined" not in reason


def test_read_epos_registers_its_mapping(tmp_path):
    from synthetic import make_epos_file

    from lime_apt.io.epos import read_epos

    path = tmp_path / "a.epos"
    make_epos_file(path, [1, 2, 3] * 100, seed=0)
    epos = read_epos(path)
    mapped = [m for m in threads._live_mappings() if isinstance(m, np.memmap) and m.filename and str(m.filename).endswith("a.epos")]
    assert len(mapped) == 1 and mapped[0].nbytes == 600 * 44
    del epos, mapped
    import gc

    gc.collect()
    assert not [m for m in threads._live_mappings() if str(getattr(m, "filename", "")).endswith("a.epos")]


def test_the_running_system_answers():
    free = threads.free_memory_bytes()
    assert free is not None and 0 < free < 1 << 50
    resident = threads.mapped_resident_bytes()
    assert 0 <= resident < 1 << 50


_PROTOTYPE_PROBE = """
import ctypes
from lime_apt.core import threads
state = threads.memory_state()
threads.free_memory_bytes()
shared_k, shared_p = ctypes.windll.kernel32, ctypes.windll.psapi
print(state.total_ram > 0, state.working_set > 0,
      shared_k.GetCurrentProcess.restype is ctypes.c_int, shared_p.GetProcessMemoryInfo.argtypes is None,
      threads._kernel32 is not shared_k, threads._psapi is not shared_p)
"""


@pytest.mark.skipif(sys.platform != "win32", reason="the Windows system calls")
def test_the_prototypes_are_set_on_the_modules_own_libraries_not_on_the_shared_ones():
    """`ctypes.windll.kernel32` and `psapi` are shared by the whole process (a host program's own
    ctypes calls use them): LIME sets `restype`/`argtypes` on its own `WinDLL` instances only."""
    done = subprocess.run([sys.executable, "-c", _PROTOTYPE_PROBE], capture_output=True, text=True, timeout=120, check=True)
    assert done.stdout.split() == ["True"] * 6

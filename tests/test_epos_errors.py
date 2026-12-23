"""Messages `read_epos` gives for an .epos file it cannot use (issue #105).

All files are synthetic, written to `tmp_path`.
"""

import numpy as np
import pytest
from synthetic import RECORD_SIZE, make_epos_file

from lime_apt.io.epos import EPOS_DTYPE, EposFormatError, read_epos

MULTIPLICITIES = [1, 2, 3, 1, 2]


def _write(path, multiplicities=MULTIPLICITIES):
    make_epos_file(path, multiplicities, seed=0)
    return path


def _zero_field(path, *fields):
    records = np.memmap(path, dtype=EPOS_DTYPE, mode="r+")
    for field in fields:
        records[field][:] = 0
    records.flush()
    del records


def test_ipp_all_zero_says_no_multi_hit_information(tmp_path):
    path = _write(tmp_path / "a.epos")
    _zero_field(path, "ipp")

    with pytest.raises(EposFormatError) as info:
        read_epos(path)

    message = str(info.value)
    assert "No multi-hit information" in message
    assert "ions-per-pulse" in message
    assert "multi-hit analysis" in message
    assert "inconsistent" not in message.lower()
    assert "truncated" not in message.lower()
    # pslep is still there, so it is not reported as missing
    assert "pulses-since-last-event" not in message


def test_ipp_and_pslep_all_zero_names_both_fields(tmp_path):
    path = _write(tmp_path / "a.epos")
    _zero_field(path, "ipp", "pslep")

    with pytest.raises(EposFormatError) as info:
        read_epos(path)

    message = str(info.value)
    assert "No multi-hit information" in message
    assert "ions-per-pulse" in message
    assert "pulses-since-last-event" in message


def test_truncated_last_event_says_inconsistent_or_truncated(tmp_path):
    path = _write(tmp_path / "a.epos")
    size = path.stat().st_size
    with open(path, "r+b") as handle:
        handle.truncate(size - RECORD_SIZE)  # the last event (2 ions) loses one

    with pytest.raises(EposFormatError) as info:
        read_epos(path)

    message = str(info.value)
    assert "truncated" in message
    assert "No multi-hit information" not in message
    assert f"{sum(MULTIPLICITIES)}" in message  # ions the ipp values announce
    assert f"{sum(MULTIPLICITIES) - 1}" in message  # records in the file


def test_first_record_without_ipp_says_inconsistent_or_truncated(tmp_path):
    path = _write(tmp_path / "a.epos")
    records = np.memmap(path, dtype=EPOS_DTYPE, mode="r+")
    records["ipp"][0] = 0  # the file does not start with an event's first ion
    records.flush()
    del records

    with pytest.raises(EposFormatError, match="truncated"):
        read_epos(path)


def test_ipp_values_that_add_up_but_do_not_describe_whole_pulses(tmp_path):
    """Issue #147: the ions-per-pulse values add up to the number of records, but a value disagrees
    with the zeros after it. The file is refused (before, it was read with a wrong grouping)."""
    path = _write(tmp_path / "a.epos")  # ipp 1 | 2 0 | 3 0 0 | 1 | 2 0
    records = np.memmap(path, dtype=EPOS_DTYPE, mode="r+")
    records["ipp"][1] = 3  # 1 | 3 0 | 2 0 0 | 1 | 2 0: still 9 in all
    records["ipp"][3] = 2
    records.flush()
    del records

    with pytest.raises(EposFormatError) as info:
        read_epos(path)

    message = str(info.value)
    assert "Inconsistent" in message and "whole pulses" in message
    assert "record 5" in message  # where the pulse after the 3 would start
    assert "the value before it disagrees" in message
    assert "No multi-hit information" not in message and "truncated" not in message


def test_ipp_values_that_add_up_but_start_inside_a_pulse(tmp_path):
    path = _write(tmp_path / "a.epos")  # ipp 1 | 2 0 | 3 0 0 | 1 | 2 0
    records = np.memmap(path, dtype=EPOS_DTYPE, mode="r+")
    records["ipp"][0] = 0  # 0 | 3 0 | 3 0 0 | 1 | 2 0: still 9 in all
    records["ipp"][1] = 3
    records.flush()
    del records

    with pytest.raises(EposFormatError) as info:
        read_epos(path)

    message = str(info.value)
    assert "record 1," in message and "does not start with the first record of a pulse" in message


def test_size_not_a_multiple_of_the_record_size(tmp_path):
    path = _write(tmp_path / "a.epos")
    with open(path, "ab") as handle:
        handle.write(b"\x00" * 5)

    with pytest.raises(EposFormatError) as info:
        read_epos(path)

    message = str(info.value)
    assert "44" in message
    assert "not a multiple" in message
    assert isinstance(info.value, ValueError)  # as numpy's error was


def test_empty_file(tmp_path):
    path = tmp_path / "empty.epos"
    path.write_bytes(b"")

    with pytest.raises(EposFormatError, match="no records"):
        read_epos(path)


def test_pslep_all_zero_with_valid_ipp_still_reads(tmp_path):
    path = _write(tmp_path / "a.epos")
    _zero_field(path, "pslep")

    data = read_epos(path)

    assert np.array_equal(data.mult, np.repeat(MULTIPLICITIES, MULTIPLICITIES))
    assert not data.pslep.any()


def test_valid_file_reads_as_before(tmp_path):
    path = _write(tmp_path / "a.epos")

    data = read_epos(path)

    assert np.array_equal(data.mult, np.repeat(MULTIPLICITIES, MULTIPLICITIES))
    assert np.array_equal(data.event, np.repeat(np.arange(len(MULTIPLICITIES)), MULTIPLICITIES))


def test_load_worker_reports_the_clear_message(tmp_path):
    pytest.importorskip("PySide6")
    from lime_apt.app.load_worker import LoadWorker

    path = _write(tmp_path / "a.epos")
    _zero_field(path, "ipp")
    worker = LoadWorker(path)
    failures = []
    worker.failed.connect(failures.append)
    try:
        worker.run()  # synchronously: no thread is started
    finally:
        worker.deleteLater()

    assert len(failures) == 1
    assert failures[0].startswith("No multi-hit information in this file")

"""Extracts every configured measurement one after the other (only the results are kept) and saves
the session; times every step. Usage: uv run python 01_extract.py [keys]"""

from __future__ import annotations

import gc
import hashlib
import sys
import time
from datetime import datetime
from pathlib import Path

import meta
from common import (
    MEASUREMENTS,
    Recorder,
    free_gib,
    min_counts,
    output_dir,
    save_json,
    session_path,
    settings,
    total_gib,
)

from lime_apt.io.epos import read_epos
from lime_apt.io.rrng import read_rrng


def file_refs(entry):
    epos, rrng = Path(entry["epos"]), Path(entry["rrng"])
    stat = epos.stat()
    modified = datetime.fromtimestamp(stat.st_mtime).astimezone()
    epos_ref = meta.FileRef(str(epos), stat.st_size, modified.isoformat(timespec="seconds"))
    rrng_ref = meta.FileRef(str(rrng), rrng.stat().st_size, sha256=hashlib.sha256(rrng.read_bytes()).hexdigest())
    return epos_ref, rrng_ref, modified.date().isoformat()


def main() -> None:
    keys = [a for a in sys.argv[1:] if not a.startswith("-")]
    chosen = [m for m in MEASUREMENTS if not keys or m["key"] in keys]
    session = meta.Session(settings=settings(), min_counts=min_counts())
    timings = {"total_gib": total_gib(), "measurements": []}
    for entry in chosen:
        epos_ref, rrng_ref, date = file_refs(entry)
        metadata = {"date": date, **entry.get("metadata", {})}  # the date proposed from the file
        measurement = meta.Measurement.new(epos_ref, rrng_ref, metadata)
        print(f"{entry['key']}: {epos_ref.size / 2**20:.0f} MiB, free {free_gib():.1f} GiB", flush=True)
        recorder = Recorder()
        steps = {}
        last = [None, 0.0]

        def progress(name, steps=steps, last=last):
            now = time.perf_counter()
            if last[0] is not None:
                steps[last[0]] = now - last[1]
            last[:] = [name, now]

        with recorder.step("read"):
            data = read_epos(entry["epos"])
            ranges = read_rrng(entry["rrng"])
        with recorder.step("extract", n_ions=int(data.m_n.size)):
            measurement.result = meta.extract(data, ranges, session.settings, progress=progress)
        means = measurement.result.means
        print(f"  ions {means['n_ions']:,}  PME {means['pme']:.4f}  PMI {means['pmi']:.4f}  "
              f"F {means['field']:.3f} ± {means['field_err']:.3f} V/nm  pixels {measurement.result.maps.shape}")  # fmt: skip
        session.measurements.append(measurement)
        timings["measurements"].append({
            "key": entry["key"], "n_ions": means["n_ions"], "epos_bytes": epos_ref.size, "recorder": recorder.steps,
            "extract_steps_s": steps, "maps_bytes": measurement.result.maps.nbytes,
        })  # fmt: skip
        del data
        gc.collect()
    path = session_path()
    meta.save_session(session, path)
    timings["session_bytes"] = path.stat().st_size
    save_json(output_dir() / "timings_series.json", timings)
    print(f"session {path} ({path.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()

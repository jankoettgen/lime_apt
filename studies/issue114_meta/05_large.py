"""Run time and memory of one extraction on the largest available dataset, at the field view's pixel
size and at 1 nm, and the size of a session of ten such measurements (file and maps in memory).
Usage: uv run python 05_large.py"""

from __future__ import annotations

import gc
import time
from dataclasses import replace

import meta
from common import (
    ANALYSIS,
    CONFIG,
    Recorder,
    free_gib,
    output_dir,
    save_json,
    settings,
    total_gib,
)

from lime_apt.io.epos import read_epos
from lime_apt.io.rrng import read_rrng


def main() -> None:
    large = CONFIG["large"]
    base = settings(large)
    report = {"epos": large["epos"], "total_gib": total_gib(), "free_gib_at_start": free_gib(), "runs": []}
    recorder = Recorder()
    with recorder.step("read"):
        data = read_epos(large["epos"])
        ranges = read_rrng(large["rrng"])
    n = int(data.m_n.size)
    print(f"{n:,} ions", flush=True)
    results = {}
    for pixel in (float(ANALYSIS["pixel_size"]), 1.0):
        steps, last = {}, [None, 0.0]

        def progress(name, steps=steps, last=last):
            now = time.perf_counter()
            if last[0] is not None:
                steps[last[0]] = now - last[1]
            last[:] = [name, now]

        with recorder.step(f"extract {pixel:g} nm", n_ions=n):
            results[pixel] = meta.extract(data, ranges, replace(base, pixel_size=pixel), progress=progress)
        report["runs"].append({"pixel_size": pixel, "steps_s": steps, "maps_shape": results[pixel].maps.shape,
                               "maps_bytes": results[pixel].maps.nbytes})  # fmt: skip
        gc.collect()
    report["recorder"] = recorder.steps
    report["means"] = results[float(ANALYSIS["pixel_size"])].means
    for pixel, result in results.items():
        session = meta.Session(settings=replace(base, pixel_size=pixel))
        for k in range(10):
            m = meta.Measurement.new(meta.FileRef(large["epos"]), meta.FileRef(large["rrng"]), {"label": f"copy {k}"})
            m.result = result
            session.measurements.append(m)
        path = output_dir() / f"ten_{pixel:g}nm.limecompare"
        start = time.perf_counter()
        meta.save_session(session, path)
        saved = time.perf_counter() - start
        start = time.perf_counter()
        meta.load_session(path)
        loaded = time.perf_counter() - start
        report[f"ten_measurements_{pixel:g}nm"] = {"file_bytes": path.stat().st_size, "maps_bytes_in_memory": 10 * result.maps.nbytes,
                                                     "save_s": saved, "load_s": loaded}  # fmt: skip
        print(f"ten measurements at {pixel:g} nm: file {path.stat().st_size / 1024:.0f} KiB, maps {10 * result.maps.nbytes / 2**20:.2f} MiB, "
              f"save {saved:.2f} s, load {loaded:.2f} s")  # fmt: skip
    report["free_gib_at_end"] = free_gib()
    save_json(output_dir() / "timings_large.json", report)


if __name__ == "__main__":
    main()

"""The session file of the meta analysis (issue #114, `lime_apt.io.compare_session`): a round trip
keeps every value and array (the field of every pair, issue #125), files are found again through
their relative path after the folder moved, a foreign, broken or newer file is refused with a
message saying which, a file of version 1 (one pair) is read, and the table. Version 3 (issue #126):
the projection of the local values, the local atoms of the decomposed composition and their minimum
occupancy; a file of version 2 is read without local atoms."""

from __future__ import annotations

import io
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pytest
from test_compare_pairs import PAIRS_RRNG, pairs_dataset
from test_issue114_meta import _dataset

from lime_apt.analysis import compare
from lime_apt.io import compare_session as cs

SETTINGS = compare.ExtractionSettings(pixel_size=10.0)
V1_SESSION = Path(__file__).parent / "reference" / "compare_session_v1.limecompare"
V2_SESSION = Path(__file__).parent / "reference" / "compare_session_v2.limecompare"
V3_SESSION = Path(__file__).parent / "reference" / "compare_session_v3.limecompare"


def _session(folder):
    """A session in `folder` (with the files of its two measurements beside it): one with a result
    and metadata, one pending."""
    data, ranges = _dataset(folder)
    (folder / "a.epos").write_bytes(b"\0" * 44)
    done = cs.Measurement.new(cs.FileRef.of(folder / "a.epos"), cs.FileRef.of(folder / "al.rrng", with_hash=True),
                              {"label": "example 30 pJ", "laser_energy_pJ": 30.0, "efficiency": 0.8})  # fmt: skip
    done.result = compare.extract(data, ranges, SETTINGS)
    (folder / "b.epos").write_bytes(b"\0" * 44)
    pending = cs.Measurement.new(cs.FileRef.of(folder / "b.epos"))
    failed = cs.Measurement.new(cs.FileRef.of(folder / "b.epos"), metadata={"label": "failed"})
    failed.failure = "The range file has no charge state pair Al ++/+."
    return cs.Session(SETTINGS, compare.MinCounts(field=50), [done, pending, failed], {"x": "field", "y": "pme"})


def _equal_results(a, b):
    assert a.means == b.means and a.composition == b.composition and a.settings == b.settings
    for name in compare.LocalMaps.ARRAYS:
        np.testing.assert_array_equal(getattr(a.maps, name), getattr(b.maps, name), err_msg=name)
    assert a.maps.elements == b.maps.elements
    if a.maps.atoms is None:
        assert b.maps.atoms is None
    else:
        assert a.maps.atoms.dtype == b.maps.atoms.dtype
        np.testing.assert_array_equal(a.maps.atoms, b.maps.atoms)
    for name in compare.Extracted.DISTRIBUTION:
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name), err_msg=name)
    assert list(a.fields) == list(b.fields)
    for key, kept in a.fields.items():
        other = b.fields[key]
        assert other.pair == kept.pair and other.requested == kept.requested and other.error == kept.error, key
        assert other.means.keys() == kept.means.keys()
        assert all(np.array_equal(other.means[k], kept.means[k], equal_nan=True) for k in kept.means), key
        for name in compare.PairField.ARRAYS:
            np.testing.assert_array_equal(getattr(other, name), getattr(kept, name), err_msg=f"{key} {name}")


def test_a_session_round_trips_with_every_value(tmp_path):
    session = _session(tmp_path)
    path = tmp_path / f"s{cs.SUFFIX}"
    cs.save_session(session, path)
    loaded = cs.load_session(path)
    assert loaded.settings == session.settings and loaded.min_counts == session.min_counts and loaded.view == session.view
    assert [m.id for m in loaded.measurements] == [m.id for m in session.measurements]
    assert [m.status for m in loaded.measurements] == [cs.DONE, cs.PENDING, cs.FAILED]
    for a, b in zip(session.measurements, loaded.measurements, strict=True):
        assert b.metadata == a.metadata and b.failure == a.failure
        assert b.epos.path == a.epos.path and b.epos.size == a.epos.size and b.epos.modified == a.epos.modified
    assert loaded.measurements[0].rrng.sha256 == session.measurements[0].rrng.sha256
    _equal_results(session.measurements[0].result, loaded.measurements[0].result)
    assert loaded.measurements[0].result.statistics().pme == session.measurements[0].result.means["pme"]


def test_the_file_is_a_zip_of_strict_json_and_npz_with_format_version_and_relative_paths(tmp_path):
    session = _session(tmp_path)
    session.measurements[0].result.fields["Al:1"].means["csr_err"] = float("nan")
    path = tmp_path / f"s{cs.SUFFIX}"
    cs.save_session(session, path)
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        text = archive.read("session.json")
    header = json.loads(text)
    assert header["format"] == cs.FORMAT and header["version"] == cs.VERSION and header["lime_version"]
    assert b"NaN" not in text and header["measurements"][0]["result"]["fields"]["Al:1"]["means"]["csr_err"] is None
    assert names.count(f"measurements/{session.measurements[0].id}.npz") == 1 and len(names) == 2
    assert header["measurements"][0]["epos"]["relative"] == "a.epos"
    assert np.isnan(cs.load_session(path).measurements[0].result.fields["Al:1"].means["csr_err"])
    assert not (tmp_path / f"s{cs.SUFFIX}.tmp").exists()


def test_files_are_found_through_their_relative_path_after_the_folder_moved(tmp_path):
    folder = tmp_path / "first"
    folder.mkdir()
    cs.save_session(_session(folder), folder / f"s{cs.SUFFIX}")
    moved = tmp_path / "second"
    shutil.move(folder, moved)
    loaded = cs.load_session(moved / f"s{cs.SUFFIX}")
    assert loaded.measurements[0].epos.path == str((moved / "a.epos").resolve())
    assert loaded.measurements[0].rrng.path == str((moved / "al.rrng").resolve())
    (moved / "b.epos").unlink()  # missing everywhere: the absolute path stays
    again = cs.load_session(moved / f"s{cs.SUFFIX}")
    assert again.measurements[1].epos.path == str((folder / "b.epos").resolve())


def _rewrite(path, target, change):
    with zipfile.ZipFile(path) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    header = json.loads(members["session.json"])
    header.update(change)
    with zipfile.ZipFile(target, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, json.dumps(header) if name == "session.json" else content)


def test_a_foreign_broken_or_newer_file_is_refused_with_its_reason(tmp_path):
    path = tmp_path / f"s{cs.SUFFIX}"
    cs.save_session(_session(tmp_path), path)
    _rewrite(path, tmp_path / "newer.limecompare", {"version": cs.VERSION + 1})
    with pytest.raises(ValueError, match="newer LIME"):
        cs.load_session(tmp_path / "newer.limecompare")
    _rewrite(path, tmp_path / "other.limecompare", {"format": "something else"})
    with pytest.raises(ValueError, match="not a LIME meta analysis session"):
        cs.load_session(tmp_path / "other.limecompare")
    (tmp_path / "text.limecompare").write_text("hello")
    with pytest.raises(ValueError, match="not a ZIP"):
        cs.load_session(tmp_path / "text.limecompare")
    with zipfile.ZipFile(tmp_path / "empty.limecompare", "w") as archive:
        archive.writestr("other.txt", "x")
    with pytest.raises(ValueError, match="no session.json"):
        cs.load_session(tmp_path / "empty.limecompare")


def test_a_failed_save_leaves_the_old_file(tmp_path, monkeypatch):
    path = tmp_path / f"s{cs.SUFFIX}"
    session = _session(tmp_path)
    cs.save_session(session, path)
    before = path.read_bytes()

    def broken(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(cs.np, "savez_compressed", broken)
    with pytest.raises(OSError):
        cs.save_session(session, path)
    assert path.read_bytes() == before and not (tmp_path / f"s{cs.SUFFIX}.tmp").exists()


def test_a_new_measurement_proposes_its_label_and_date_from_the_file(tmp_path):
    (tmp_path / "R5_01234.epos").write_bytes(b"\0" * 44)
    ref = cs.FileRef.of(tmp_path / "R5_01234.epos")
    m = cs.Measurement.new(ref)
    assert m.metadata["label"] == "R5_01234" and m.metadata["date"] == ref.modified[:10] and m.status == cs.PENDING


def test_the_table_has_a_row_per_measurement(tmp_path):
    session = _session(tmp_path)
    columns = cs.measurement_table(session)
    assert list(columns)[: len(cs.METADATA_KEYS)] == [cs._METADATA_COLUMNS[key] for key in cs.METADATA_KEYS]
    assert columns["Label"][0] == "example 30 pJ" and columns["Laser energy [pJ]"] == [30.0, None, None]
    assert columns["Status"] == [cs.DONE, cs.PENDING, cs.FAILED]
    # PME and PMI in % as everywhere they are shown (the session keeps the fractions)
    assert "pme" not in columns and "pmi_err" not in columns
    assert columns["PME [%]"][0] == 100.0 * session.measurements[0].result.means["pme"] == pytest.approx(20.0)
    assert columns["PME [%]"][1] is None and columns["PMI error [%]"][0] is not None
    assert columns["Al ++/+ isotopes"][0] == "27" and "Atom fraction O error" in columns
    assert columns["Al ++/+ field [V/nm]"][0] == session.measurements[0].result.fields["Al:1"].means["field"]
    assert columns["Al ++/+ field [V/nm]"][1] is None and "field" not in columns
    path = tmp_path / "t.csv"
    cs.write_table_csv(columns, path)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("Label,Date,Laser energy [pJ]") and len(lines) == 4


def test_every_pair_round_trips_with_a_custom_choice_and_a_failed_pair(tmp_path):
    (tmp_path / "pairs.rrng").write_text(PAIRS_RRNG)
    from lime_apt.io.rrng import read_rrng

    ranges = read_rrng(tmp_path / "pairs.rrng")
    settings = compare.ExtractionSettings(pixel_size=10.0, isotopes=(("Al:2", (99,)), ("Si:1", (28,))))
    (tmp_path / "p.epos").write_bytes(b"\0" * 44)
    m = cs.Measurement.new(cs.FileRef.of(tmp_path / "p.epos"), cs.FileRef.of(tmp_path / "pairs.rrng"))
    m.result = compare.extract(pairs_dataset(), ranges, settings)
    assert m.result.fields["Al:2"].error and m.result.fields["Si:1"].requested == (28,)
    session = cs.Session(settings, measurements=[m], view={"pairs": ["Al:1", "Si:1"]})
    path = tmp_path / f"p{cs.SUFFIX}"
    cs.save_session(session, path)
    loaded = cs.load_session(path)
    assert loaded.settings == settings and loaded.view == {"pairs": ["Al:1", "Si:1"]}
    _equal_results(m.result, loaded.measurements[0].result)


def test_the_projection_the_local_atoms_and_their_minimum_round_trip(tmp_path):
    """Version 3 (issue #126): a side view at an angle, the local atoms of every element and the
    minimum occupancy of a local atom fraction."""
    from lime_apt.core.projection import Projection

    assert cs.VERSION == 3
    data, ranges = _dataset(tmp_path)
    settings = compare.ExtractionSettings(pixel_size=10.0, projection=Projection("side", 37.0))
    (tmp_path / "a.epos").write_bytes(b"\0" * 44)
    m = cs.Measurement.new(cs.FileRef.of(tmp_path / "a.epos"), cs.FileRef.of(tmp_path / "al.rrng"))
    m.result = compare.extract(data, ranges, settings)
    assert m.result.maps.elements == ("Al", "O")
    session = cs.Session(settings, compare.MinCounts(composition=7), [m], {"x": "atom_fraction", "element": "O"})
    path = tmp_path / f"s{cs.SUFFIX}"
    cs.save_session(session, path)
    with zipfile.ZipFile(path) as archive:
        header = json.loads(archive.read("session.json"))
    assert header["settings"]["projection"] == {"view": "side", "theta": 37.0} and header["min_counts"]["composition"] == 7
    assert header["measurements"][0]["result"]["elements"] == ["Al", "O"]
    loaded = cs.load_session(path)
    assert loaded.settings == settings and loaded.min_counts == session.min_counts and loaded.view == session.view
    _equal_results(m.result, loaded.measurements[0].result)


def test_a_session_of_version_2_is_read_without_local_atoms(tmp_path):
    """The file was written by the code of #125 (measurement script outside the repository): its
    results are those of the top view and have every mean, but no local atoms (None, not computed);
    written again it is the current version."""
    with zipfile.ZipFile(V2_SESSION) as archive:
        header = json.loads(archive.read("session.json"))
    assert header["version"] == 2 and "composition" not in header["min_counts"]
    session = cs.load_session(V2_SESSION)
    assert session.settings == compare.ExtractionSettings(pixel_size=10.0) and session.min_counts == compare.MinCounts()
    result = session.measurements[0].result
    assert result.maps.elements is None and result.maps.atoms is None
    assert "projection_view" not in result.settings  # extracted before #126: the top view
    data, ranges = _dataset(tmp_path)
    fresh = compare.extract(data, ranges, compare.ExtractionSettings(pixel_size=10.0))
    assert result.means == fresh.means and result.composition == fresh.composition
    for name in compare.LocalMaps.ARRAYS:
        np.testing.assert_array_equal(getattr(result.maps, name), getattr(fresh.maps, name), err_msg=name)
    assert np.all(np.isnan(compare.local_values(result, "composition:Al", compare.MinCounts(composition=1))))
    np.testing.assert_array_equal(compare.local_values(result, "pme", compare.MinCounts()), compare.local_values(fresh, "pme", compare.MinCounts()))
    cs.save_session(session, tmp_path / f"again{cs.SUFFIX}")
    with zipfile.ZipFile(tmp_path / f"again{cs.SUFFIX}") as archive:
        assert json.loads(archive.read("session.json"))["version"] == cs.VERSION
    _equal_results(result, cs.load_session(tmp_path / f"again{cs.SUFFIX}").measurements[0].result)


def test_a_session_of_version_1_is_read_with_its_one_pair(tmp_path):
    """The file was written by the code of #114 (one pair, its field among the means and maps; see
    (measurement script outside the repository)). Its pair becomes the result's only field, selected
    in the plot; the other pairs of the range file are missing until the measurement is computed
    again."""
    with zipfile.ZipFile(V1_SESSION) as archive:
        header = json.loads(archive.read("session.json"))
        stored = header["measurements"][0]["result"]
        with np.load(__import__("io").BytesIO(archive.read(stored["arrays"]))) as z:
            old = {k: z[k] for k in z.files}
    assert header["version"] == 1
    session = cs.load_session(V1_SESSION)
    assert session.settings == compare.ExtractionSettings(pixel_size=10.0)
    assert session.view["pairs"] == ["Al:1"] and session.view["x"] == "field"
    done, pending = session.measurements
    assert pending.result is None and done.metadata["label"] == "v1 done"
    result = done.result
    assert list(result.fields) == ["Al:1"] and "field" not in result.means and "pair" not in result.settings
    kept = result.fields["Al:1"]
    assert kept.requested is None and kept.pair["isotopes"] == [27] and kept.error is None
    for name in compare.FIELD_KEYS:
        assert kept.means[name] == stored["means"][name], name
    for new, old_name in (("high", "field_high"), ("low", "field_low"), ("field", "field"), ("field_err", "field_err")):
        np.testing.assert_array_equal(getattr(kept, new), old[old_name])
    assert result.settings["requested"] == compare.ExtractionSettings(pixel_size=10.0).to_json()
    assert result.means["pme"] == stored["means"]["pme"]
    cs.save_session(session, tmp_path / f"again{cs.SUFFIX}")  # written as the current version
    again = cs.load_session(tmp_path / f"again{cs.SUFFIX}")
    _equal_results(result, again.measurements[0].result)


# -- prototype and damaged files (issue #132) -----------------------------------------------------


def prototype_session(path):
    """A file as the study prototype before version 1 wrote it (`studies/issue114_meta/meta.py`,
    issue #114): "version": 1 as well, but the arrays of a result under "maps" in `maps/<id>.npz`,
    without the multiplicity distribution. Synthetic values."""
    epos = {"path": str(path.parent / "synthetic.epos"), "relative": None, "size": 44, "modified": None, "sha256": None}
    result = {
        "settings": {"pair": {"element": "Al", "n_low": 1, "isotopes": None}, "pixel_size": 5.0, "tolerance": 0.4},
        "means": {"pme": 0.5, "field": 20.0},
        "composition": {"Al": [1.0, 0.0]},
        "maps": "maps/abc.npz",
    }
    header = {
        "format": cs.FORMAT,
        "version": 1,
        "lime_version": "0.22.0.dev0",
        "saved": "2026-11-24T15:00:00+01:00",
        "settings": {"pair": {"element": "Al", "n_low": 1, "isotopes": None}, "pixel_size": 5.0, "tolerance": 0.4},
        "min_counts": {"field": 50, "pme": 100, "pmi": 100},
        "view": {},
        "measurements": [{"id": "abc", "epos": epos, "rrng": None, "metadata": {}, "failure": None, "result": result}],
    }
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **{name: np.zeros((2, 2)) for name in (*compare.LocalMaps.ARRAYS, "field")})
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("session.json", json.dumps(header))
        archive.writestr("maps/abc.npz", buffer.getvalue())


def test_a_file_of_the_prototype_before_version_1_is_refused_saying_so(tmp_path):
    prototype_session(tmp_path / f"old{cs.SUFFIX}")
    with pytest.raises(ValueError, match="development version of LIME before the session format was fixed"):
        cs.load_session(tmp_path / f"old{cs.SUFFIX}")


def _damaged(source, target, header=None, members=None):
    """`source` with `header(h)` applied to its session.json and `members` replacing (None: removing)
    archive members."""
    with zipfile.ZipFile(source) as archive:
        content = {name: archive.read(name) for name in archive.namelist()}
    if header is not None:
        value = json.loads(content["session.json"])
        content["session.json"] = json.dumps(header(value)).encode()
    content.update(members or {})
    with zipfile.ZipFile(target, "w") as archive:
        for name, data in content.items():
            if data is not None:
                archive.writestr(name, data)


def _without(*keys):
    def change(header):
        target = header
        for key in keys[:-1]:
            target = target[key]
        del target[keys[-1]]
        return header

    return change


def _with(value, *keys):
    def change(header):
        target = header
        for key in keys[:-1]:
            target = target[key]
        target[keys[-1]] = value
        return header

    return change


DAMAGE = {
    "no measurements": {"header": _without("measurements")},
    "no settings": {"header": _without("settings")},
    "no pixel size": {"header": _without("settings", "pixel_size")},
    "no min_counts": {"header": _without("min_counts")},
    "unknown min_counts": {"header": _with(1, "min_counts", "surprise")},
    "min_counts as text": {"header": _with("many", "min_counts", "pme")},
    "view is a list": {"header": _with([1], "view")},
    "pairs is a number": {"header": _with(3, "view", "pairs")},
    "measurement without id": {"header": _without("measurements", 0, "id")},
    "measurement without epos": {"header": _with(None, "measurements", 0, "epos")},
    "result without arrays": {"header": _without("measurements", 0, "result", "arrays")},
    "result without means": {"header": _without("measurements", 0, "result", "means")},
    "measurements is text": {"header": _with("abc", "measurements")},
    "header is a list": {"header": lambda h: [h]},
    "session.json is no JSON": {"members": {"session.json": b"{not json"}},
}


@pytest.mark.parametrize("damage", [*DAMAGE, "arrays missing", "arrays are garbage", "an array missing", "truncated"])
def test_a_damaged_session_gives_a_message_not_an_exception(tmp_path, damage):
    path = tmp_path / f"s{cs.SUFFIX}"
    cs.save_session(_session(tmp_path), path)
    broken = tmp_path / f"broken{cs.SUFFIX}"
    with zipfile.ZipFile(path) as archive:
        member = next(n for n in archive.namelist() if n.endswith(".npz"))
    if damage == "truncated":
        broken.write_bytes(path.read_bytes()[: path.stat().st_size // 2])
    elif damage == "arrays missing":
        _damaged(path, broken, members={member: None})
    elif damage == "arrays are garbage":
        _damaged(path, broken, members={member: b"PK\x03\x04 nonsense"})
    elif damage == "an array missing":
        buffer = io.BytesIO()
        np.savez_compressed(buffer, h_edges=np.zeros(2))
        _damaged(path, broken, members={member: buffer.getvalue()})
    else:
        _damaged(path, broken, **DAMAGE[damage])
    with pytest.raises(ValueError, match=r"^broken\.limecompare .*(damaged|not a LIME meta analysis session)"):
        cs.load_session(broken)


@pytest.mark.parametrize("version", [0, -1, "three", None])
def test_a_version_that_does_not_exist_is_refused(tmp_path, version):
    path = tmp_path / f"s{cs.SUFFIX}"
    cs.save_session(_session(tmp_path), path)
    _damaged(path, tmp_path / f"v{cs.SUFFIX}", header=_with(version, "version"))
    with pytest.raises(ValueError, match="unknown session version"):
        cs.load_session(tmp_path / f"v{cs.SUFFIX}")


# -- the commit (issue #139) ------------------------------------------------------------------------


def test_a_session_records_the_commit_of_lime_beside_its_version(tmp_path):
    from lime_apt.build_info import lime_commit, lime_version

    path = tmp_path / f"s{cs.SUFFIX}"
    cs.save_session(_session(tmp_path), path)
    with zipfile.ZipFile(path) as archive:
        header = json.loads(archive.read("session.json"))
    assert header["lime_version"] == lime_version() and header["lime_commit"] == lime_commit()
    assert header["lime_commit"] and header["version"] == 3  # a new key: the version stays


def test_a_session_of_version_3_without_a_commit_is_read(tmp_path):
    """Written by the code before issue #139 (measurement script outside the repository): no
    `lime_commit` in its header. Read as it is; written again, it has one."""
    with zipfile.ZipFile(V3_SESSION) as archive:
        header = json.loads(archive.read("session.json"))
    assert header["version"] == 3 and "lime_commit" not in header
    session = cs.load_session(V3_SESSION)
    (done,) = session.measurements
    assert done.metadata["label"] == "v3 example" and done.result is not None
    data, ranges = _dataset(tmp_path)
    fresh = compare.extract(data, ranges, compare.ExtractionSettings(pixel_size=10.0))
    assert done.result.means == fresh.means
    cs.save_session(session, tmp_path / f"again{cs.SUFFIX}")
    with zipfile.ZipFile(tmp_path / f"again{cs.SUFFIX}") as archive:
        assert "lime_commit" in json.loads(archive.read("session.json"))


@pytest.mark.parametrize("reference", [V1_SESSION, V2_SESSION, V3_SESSION], ids=["v1", "v2", "v3"])
def test_older_sessions_without_a_commit_still_load(reference):
    with zipfile.ZipFile(reference) as archive:
        assert "lime_commit" not in json.loads(archive.read("session.json"))
    assert cs.load_session(reference).measurements

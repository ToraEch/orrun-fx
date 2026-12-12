# SPDX-License-Identifier: GPL-3.0-or-later
"""The RealImpact tuning pipeline on a small synthetic object laid out like the real zips."""

import io
import json
import zipfile

import numpy as np
import pytest

from orrunfx.audio.modal import materials, objectfolder, realimpact

RATE = 48_000


def ring(mat, freqs, seed, n=RATE):
    m = materials.acoustic(mat)
    t = np.arange(n) / RATE
    rng = np.random.default_rng(seed)
    x = sum((0.5 / (k + 1)) * np.exp(-m.damping_ratio(2 * np.pi * f) * 2 * np.pi * f * t)
            * np.sin(2 * np.pi * f * t + rng.random()) for k, f in enumerate(freqs))  # fmt: skip
    return (x + 1e-5 * rng.standard_normal(n)).astype(np.float32)


def object_zip(path, name, mat, freqs, vertices=2, mics=4):
    ir, vid, xyz = [], [], []
    for v in range(vertices):
        for i in range(mics):
            ir.append(ring(mat, freqs, 10 * v + i))
            vid.append(v)
            xyz.append((0.3 + 0.2 * i, 0.0, 0.1))
    with zipfile.ZipFile(path, "w") as z:
        for fname, arr in (("deconvolved_0db.npy", np.array(ir)), ("vertexID.npy", np.array(vid)),
                           ("listenerXYZ.npy", np.array(xyz)), ("sounds.npy", np.zeros(3))):  # fmt: skip
            buf = io.BytesIO()
            np.save(buf, arr)
            z.writestr(f"{name}/preprocessed/{fname}", buf.getvalue())
    return path


def test_object_list_matches_materials_we_have():
    assert len(realimpact.OBJECTS) == 50 == len(set(realimpact.OBJECTS))
    mats = {realimpact.material(n) for n in realimpact.OBJECTS} - {""}
    assert mats <= set(materials.MATERIALS) and {"wood", "steel", "glass", "ceramic", "plastic", "iron"} <= mats
    assert realimpact.material("31_WoodSlab") == "wood" and realimpact.material("91_MetalSpoon") == "steel"
    assert realimpact.material("22_Cup") == "" and realimpact.object_id("100_Frisbee") == 100


def test_choose_takes_the_smallest_per_material_within_the_budget():
    size = {"27_WoodPlate": 5, "31_WoodSlab": 2, "68_WoodBoard": 9, "89_MetalSpatula": 4, "91_MetalSpoon": 1,
            "94_GlassGoblet": 3, "22_Cup": 1, "93_GreenGoblet": -1}  # fmt: skip
    assert set(realimpact.choose(size, 1, 100)) == {"94_GlassGoblet", "91_MetalSpoon", "31_WoodSlab"}
    two = realimpact.choose(size, 2, 100)  # 22_Cup's name gives no material: never picked
    assert set(two) == {"94_GlassGoblet", "91_MetalSpoon", "31_WoodSlab", "89_MetalSpatula", "27_WoodPlate"}
    # a tight budget keeps one of each material before any second
    assert set(realimpact.choose(size, 2, 7)) == {"94_GlassGoblet", "91_MetalSpoon", "31_WoodSlab"}
    assert realimpact.choose({"94_GlassGoblet": -1}, 2, 100) == []


def test_rows_use_the_nearest_microphones_and_fit_recovers_the_library_damping(tmp_path):
    z = object_zip(tmp_path / "31_WoodSlab.zip", "31_WoodSlab", "wood", [400.0, 1100.0, 2300.0, 4200.0])
    files = realimpact.unpack(z, tmp_path / "31_WoodSlab")
    assert sorted(p.name for p in (tmp_path / "31_WoodSlab").iterdir()) == sorted(realimpact.NEEDED)
    ir = np.load(files["deconvolved_0db.npy"], mmap_mode="r")
    rows = realimpact.rows_from_arrays(31, "wood", ir, np.load(files["vertexID.npy"]), np.load(files["listenerXYZ.npy"]),
                                       mics_per_vertex=2)  # fmt: skip
    assert {r["point"] % 1000 for r in rows} == {0, 1, 4, 5}  # the two nearest mics of each vertex
    result = objectfolder.fit(rows)
    assert result["wood"]["library_decay_ratio"] == pytest.approx(1.0, rel=0.25)
    # unpacking again reuses the files
    mtime = files["vertexID.npy"].stat().st_mtime_ns
    realimpact.unpack(z, tmp_path / "31_WoodSlab")
    assert files["vertexID.npy"].stat().st_mtime_ns == mtime


def test_unpack_refuses_a_zip_without_the_recordings(tmp_path):
    p = tmp_path / "x.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("x/readme.txt", "nothing")
    with pytest.raises(ValueError, match="deconvolved"):
        realimpact.unpack(p, tmp_path / "x")


def test_run_downloads_once_measures_and_fits(tmp_path, monkeypatch, capsys):
    src = tmp_path / "server"
    src.mkdir()
    object_zip(src / "89_MetalSpatula.zip", "89_MetalSpatula", "steel", [700.0, 1900.0, 3700.0])
    object_zip(src / "31_WoodSlab.zip", "31_WoodSlab", "wood", [400.0, 1100.0, 2300.0])
    monkeypatch.setattr(realimpact, "BASE", src.as_uri())
    keep, out = tmp_path / "datasets", tmp_path / "rows.json"
    args = ["run", "--keep", str(keep), "--out", str(out), "--objects", "89_MetalSpatula", "31_WoodSlab", "--notices"]
    assert realimpact.main(args) == 0
    assert "::notice title=RealImpact wood::" in capsys.readouterr().out
    assert (keep / "89_MetalSpatula.zip.complete").is_file() and (keep / "31_WoodSlab" / "vertexID.npy").is_file()
    rows = json.loads(out.read_text())
    assert {r["material"] for r in rows} == {"steel", "wood"}
    (src / "89_MetalSpatula.zip").unlink()  # kept: no second download
    (src / "31_WoodSlab.zip").unlink()
    monkeypatch.setattr(realimpact, "sizes", lambda names=None, **k: {n: 1 for n in names})
    assert realimpact.main(args) == 0


def test_sizes_reads_content_length_without_downloading(tmp_path, monkeypatch):
    (tmp_path / "22_Cup.zip").write_bytes(b"x" * 1234)
    monkeypatch.setattr(realimpact, "BASE", tmp_path.as_uri())
    got = realimpact.sizes(["22_Cup", "94_GlassGoblet"])
    assert got == {"22_Cup": 1234, "94_GlassGoblet": -1}

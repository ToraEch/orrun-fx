# SPDX-License-Identifier: GPL-3.0-or-later
"""Mesh colliders and InsideOut characters (USD) as bodies the cloth collides with.

The fixture tests/data/insideout/TestBody is a real InsideOut package (written by InsideOut's own
publisher): a 32 x 20 x 60 cm torso skinned to "hips" and "spine", with its collision proxy.
shot_lean.usda sublayers it and animates it: the hips walk 10 cm along x and the spine leans 20 degrees
about y over one second (time codes 1 to 25 at 24 per second).
"""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from orrunfx.core.commands import CommandError, Engine
from orrunfx.core.simulation import Simulation
from orrunfx.scene.scene import Attachment, MeshCollider, Scene, Strap
from orrunfx.solvers import cloth_zozo as Z

DATA = Path(__file__).parents[1] / "data" / "insideout"
PACKAGE = DATA / "TestBody" / "test_body_v001" / "test_body.usda"
SHOT = DATA / "shot_lean.usda"
HAVE_ZOZO = Z.available()[0]
needs_zozo = pytest.mark.skipif(not HAVE_ZOZO, reason="ZOZO contact solver not installed (set ORRUNFX_ZOZO_ROOT)")


def usd():
    pytest.importorskip("pxr")
    from orrunfx.scene import usd_character

    return usd_character


# -- reading (needs usd-core) ---------------------------------------------------------------------
def test_triangulate_fans_every_polygon():
    from orrunfx.scene.usd_character import USDError, triangulate

    tris = triangulate([3, 4, 5], [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])
    assert tris.tolist() == [[0, 1, 2], [3, 4, 5], [3, 5, 6], [7, 8, 9], [7, 9, 10], [7, 10, 11]]
    with pytest.raises(USDError, match="add up"):
        triangulate([4], [0, 1, 2])
    with pytest.raises(USDError, match="fewer than three"):
        triangulate([2, 3], [0, 1, 0, 1, 2])


def test_a_package_reads_as_a_still_body_with_its_measurements():
    b = usd().read_body(PACKAGE)
    assert b.name == "TestBody" and b.prim == "/TestBody/Geo/Body_Proxy" and b.version == "test_body_v001"
    assert b.measurements == {"height_cm": 170.0, "mass_kg": 62.0}
    assert b.skinned and b.frames.shape == (1, 90, 3) and b.times.tolist() == [0.0]
    assert len(b.triangles) == 176  # 88 quads
    assert np.allclose(b.frames[0].min(0), (-0.16, -0.10, 0.9), atol=1e-6)
    assert np.allclose(b.frames[0].max(0), (0.16, 0.10, 1.5), atol=1e-6)


def test_the_proxy_is_closed_and_faces_out():
    b = usd().read_body(PACKAGE)
    v, f = b.frames[0], b.triangles
    edges = {}
    for t in f:
        for a, c in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            edges[(a, c)] = edges.get((a, c), 0) + 1
    assert all(n == 1 and edges.get((c, a)) == 1 for (a, c), n in edges.items())
    vol = sum(np.dot(v[a], np.cross(v[b_], v[c])) for a, b_, c in f) / 6.0
    assert vol == pytest.approx(0.32 * 0.20 * 0.60, rel=1e-5)  # positive: outward


def test_a_shot_skins_the_body_at_every_time_code():
    b = usd().read_body(SHOT)
    assert b.frames.shape == (25, 90, 3)
    assert np.allclose(b.times, np.arange(25) / 24.0)
    rest = usd().read_body(PACKAGE).frames[0]
    assert np.allclose(b.frames[0], rest, atol=1e-6)  # the first frame is the rest pose
    end = b.frames[-1]
    hips = rest[:, 2] < 0.9 + 1e-6
    assert np.allclose(end[hips] - rest[hips], (0.1, 0, 0), atol=1e-6)  # the hips walked 10 cm
    top = rest[:, 2] > 1.5 - 1e-6
    # the chest leans forward (+x) about the spine joint at 1.2 m: 20 degrees over 0.3 m is 10 cm, plus the walk
    assert end[top, 0].mean() == pytest.approx(0.1 + 0.3 * np.sin(np.radians(20)), abs=0.005)


def test_start_shifts_the_shot():
    b = usd().read_body(SHOT, start=13)
    assert b.frames.shape[0] == 13 and b.times[-1] == pytest.approx(0.5)


def test_a_shot_that_moves_the_whole_body_is_read_at_every_time_code(tmp_path):
    shot = tmp_path / "carry.usda"
    rel = PACKAGE.resolve().as_posix()
    shot.write_text(f"""#usda 1.0
(
    defaultPrim = "TestBody"
    upAxis = "Z"
    metersPerUnit = 1
    startTimeCode = 0
    endTimeCode = 4
    timeCodesPerSecond = 4
    subLayers = [@{rel}@]
)
over "TestBody"
{{
    double3 xformOp:translate.timeSamples = {{ 0: (0, 0, 0), 4: (2, 0, 0) }}
    uniform token[] xformOpOrder = ["xformOp:translate"]
}}
""")
    still = usd().read_body(PACKAGE)
    b = usd().read_body(shot)
    assert b.frames.shape[0] == 5 and b.times[-1] == pytest.approx(1.0)
    assert b.frames[-1] - still.frames[0] == pytest.approx(np.tile([2.0, 0.0, 0.0], (still.frames.shape[1], 1)), abs=1e-5)


def test_bad_files_are_reported(tmp_path):
    U = usd()
    with pytest.raises(U.USDError, match="no such"):
        U.read_body(tmp_path / "missing.usda")
    plain = tmp_path / "plain.usda"
    plain.write_text('#usda 1.0\n(\n    upAxis = "Z"\n)\ndef Mesh "M"\n{\n    int[] faceVertexCounts = [3]\n'
                     '    int[] faceVertexIndices = [0, 1, 2]\n    point3f[] points = [(0,0,0), (1,0,0), (0,1,0)]\n}\n')  # fmt: skip
    with pytest.raises(U.USDError, match="no mesh marked"):
        U.read_body(plain)
    assert U.read_body(plain, prim="/M").frames.shape == (1, 3, 3)  # named, any mesh will do
    with pytest.raises(U.USDError, match="not a mesh"):
        U.read_body(plain, prim="/Nope")
    yup = tmp_path / "yup.usda"
    yup.write_text(plain.read_text().replace('"Z"', '"Y"'))
    with pytest.raises(U.USDError, match="Y-up"):
        U.read_body(yup, prim="/M")


def test_the_newest_version_is_picked(tmp_path):
    U = usd()
    char = tmp_path / "TestBody"
    shutil.copytree(DATA / "TestBody", char)
    shutil.copytree(char / "test_body_v001", char / "test_body_v002")
    meta = json.loads((char / "versions.json").read_text())
    meta["versions"].append({**meta["versions"][0], "number": 2, "version": "test_body_v002"})
    (char / "versions.json").write_text(json.dumps(meta))
    assert U.newest_package(char) == char / "test_body_v002" / "test_body.usda"
    with pytest.raises(U.USDError, match="versions.json"):
        U.newest_package(tmp_path)


# -- engine ---------------------------------------------------------------------------------------
def test_import_character_adds_a_body_and_reports_its_measurements():
    usd()
    e = Engine()
    r = e.import_character(str(DATA / "TestBody"))
    assert r["name"] == "TestBody" and r["version"] == "test_body_v001" and r["frames"] == 1
    assert r["measurements"]["height_cm"] == 170.0 and r["points"] == 90
    assert e.get_object("TestBody")["kind"] == "mesh_collider"
    assert r["body"]["chest"] == pytest.approx(2 * (0.32 + 0.20), rel=1e-3)  # a box torso: the tape reads its perimeter
    r = e.import_character(str(SHOT), name="leaning", position=[1, 0, 0])
    assert r["frames"] == 25 and r["seconds"] == pytest.approx(1.0)
    assert r["bounds"][0][0] == pytest.approx(1 - 0.16, abs=1e-6)
    with pytest.raises(CommandError, match="no such"):
        e.import_character("/no/such/file.usda")
    with pytest.raises(CommandError, match="already exists"):
        e.import_character(str(PACKAGE))


def test_mesh_colliders_survive_save_and_load():
    s = Scene()
    s.mesh_colliders.append(MeshCollider("body", source=str(SHOT), start=5.0, position=(0, 1, 0)))
    s.mesh_colliders.append(MeshCollider("table", points=((0, 0, 0), (1, 0, 0), (0, 1, 0)), triangles=((0, 1, 2),)))
    back = Scene.from_dict(json.loads(json.dumps(s.to_dict())))
    assert back.mesh_colliders == s.mesh_colliders


def test_a_mesh_collider_needs_geometry():
    with pytest.raises(ValueError, match="needs a USD source"):
        Z.body_frames(MeshCollider("empty"))
    with pytest.raises(ValueError, match="does not have"):
        Z.body_frames(MeshCollider("bad", points=((0, 0, 0),), triangles=((0, 1, 2),)))
    e = Engine()
    with pytest.raises(CommandError, match="needs a USD source"):
        e.create_object("mesh_collider", "empty")


def table() -> MeshCollider:
    v, f, _ = Z.box_mesh((0.2, 0.2, 0.1))
    return MeshCollider("table", points=tuple(map(tuple, v + (0, 0, 0.5))), triangles=tuple(map(tuple, f)))


def test_cloth_rests_on_a_still_mesh_on_vbd():
    pytest.importorskip("newton")
    s = Scene()
    s.settings.cloth_backend = "vbd"
    s.mesh_colliders.append(table())
    s.straps.append(Strap("cloth", (-0.15, 0, 0.65), (0.15, 0, 0.65), width=0.2, material="cotton", resolution=0.02))
    sim = Simulation(s)
    try:
        for _ in range(24):
            sim.step(1)
        z = sim.solvers["cloth"].positions("cloth")[:, 2]
        assert 0.6 < z.min() and z.max() < 0.61  # lying on the table top (0.6 m), not through it
    finally:
        sim.close()


def test_vbd_refuses_a_moving_body():
    usd()
    pytest.importorskip("newton")
    s = Scene()
    s.settings.cloth_backend = "vbd"
    s.mesh_colliders.append(MeshCollider("body", source=str(SHOT)))
    s.straps.append(Strap("s", (0, 0, 1.8), (0.3, 0, 1.8)))
    with pytest.raises(ValueError, match="zozo"):
        Simulation(s)


# -- ZOZO -----------------------------------------------------------------------------------------
def scarf_on(source: Path) -> Scene:
    """A cotton scarf laid over the body's shoulders, hanging front and back."""
    s = Scene()
    s.settings.cloth_backend = "zozo"
    s.mesh_colliders.append(MeshCollider("body", source=str(source)))
    path = ((0, -0.12, 1.4), (0, -0.11, 1.51), (0, 0.11, 1.51), (0, 0.12, 1.4))
    s.straps.append(Strap("scarf", (0, -0.3, 1.2), (0, 0.3, 1.2), width=0.2, material="cotton", across=(1, 0, 0),
                          resolution=0.02, path=path))  # fmt: skip
    return s


def run_scarf(source: Path) -> np.ndarray:
    sim = Simulation(scarf_on(source))
    try:
        for _ in range(30):
            sim.step(1)
        return sim.solvers["cloth"].positions("scarf").copy()
    finally:
        sim.close()


@needs_zozo
@pytest.mark.zozo
def test_a_scarf_hangs_on_a_still_character():
    usd()
    p = run_scarf(PACKAGE)
    assert 1.5 < p[:, 2].max() < 1.53  # resting on the shoulders (1.5 m)
    assert abs(p[:, 0].mean()) < 0.01
    inside = (np.abs(p[:, 0]) < 0.155) & (np.abs(p[:, 1]) < 0.095) & (p[:, 2] < 1.495) & (p[:, 2] > 0.905)
    assert not inside.any()


@needs_zozo
@pytest.mark.zozo
def test_a_scarf_rides_along_with_an_animated_character():
    usd()
    p = run_scarf(SHOT)
    # the body walked 10 cm and leaned its chest 10 cm further: the scarf on its shoulders went with it
    assert p[:, 0].mean() > 0.1
    assert p[:, 2].max() > 1.45


def tag_on(source: Path, backend: str = "zozo") -> Scene:
    """A leather tag riveted to the side of the body's chest (2 cm patch), hanging down beside it."""
    s = Scene()
    s.settings.cloth_backend = backend
    s.mesh_colliders.append(MeshCollider("body", source=str(source)))
    s.straps.append(Strap("tag", (0.166, 0, 1.45), (0.166, 0, 1.25), width=0.03, material="leather",
                          resolution=0.01, across=(0, 1, 0)))  # fmt: skip
    s.attachments.append(Attachment("tag", "start", "body", length=0.02))
    return s


def test_vbd_pins_to_a_still_body():
    usd()
    pytest.importorskip("newton")
    sim = Simulation(tag_on(PACKAGE, "vbd"))
    try:
        c = sim.solvers["cloth"]
        for _ in range(6):
            sim.step(1)
        top = c.positions("tag")[:, 2].max()
        assert top == pytest.approx(1.45, abs=0.002)  # held at the rivet, not fallen
    finally:
        sim.close()


@needs_zozo
@pytest.mark.zozo
def test_an_attachment_rides_a_skinned_body():
    usd()
    sim = Simulation(tag_on(SHOT))
    try:
        c = sim.solvers["cloth"]
        start = [i - c.objects["tag"]["start"] for i in c.select("tag", "start")]
        for _ in range(30):
            sim.step(1)
            assert c.attachment_error() < 1e-3
        p = c.positions("tag")[start].mean(axis=0)
        # the rivet point (0.16, 0, 1.45) leans 20 degrees about the spine joint (0, 0, 1.2) and walks 10 cm
        a = np.radians(20)
        want = (0.1 + 0.166 * np.cos(a) + 0.25 * np.sin(a), 0.0, 1.2 + 0.25 * np.cos(a) - 0.166 * np.sin(a))
        assert np.allclose(p, want, atol=0.01)
    finally:
        sim.close()

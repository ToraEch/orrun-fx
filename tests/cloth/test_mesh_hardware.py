# SPDX-License-Identifier: GPL-3.0-or-later
"""Modeled hardware: rings, clasps and plates read from OBJ or USD files, filled, and riding on straps."""

import math

from pathlib import Path

import numpy as np
import pytest

from orrunfx.cloth import hardware as H
from orrunfx.core.commands import CommandError, Engine
from orrunfx.core.simulation import Simulation
from orrunfx.scene.scene import Attachment, Hardware, Scene, Strap, hardware_from_dict
from orrunfx.solvers import cloth_zozo as Z

HAVE_ZOZO = Z.available()[0]


def _have_tetwild():
    try:
        H._ftetwild()
    except ImportError:
        return False
    return True


needs_tetwild = pytest.mark.skipif(not _have_tetwild(), reason="pytetwild not installed")
needs_zozo = pytest.mark.skipif(not HAVE_ZOZO, reason="ZOZO contact solver not installed (set ORRUNFX_ZOZO_ROOT)")
CUBE_V = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]  # corner (x, y, z) is 4x + 2y + z
CUBE_QUADS = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]  # outward


def cube_tris(quads=CUBE_QUADS):
    return [t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))]


def ring(R=0.02, r=0.004, nu=32, nv=12):
    """A torus around z: a steel ring 2R across with a round bar 2r thick."""
    v, f = [], []
    for i in range(nu):
        for j in range(nv):
            u, w = 2 * math.pi * i / nu, 2 * math.pi * j / nv
            v.append(((R + r * math.cos(w)) * math.cos(u), (R + r * math.cos(w)) * math.sin(u), r * math.sin(w)))
    for i in range(nu):
        for j in range(nv):
            a, b = i * nv + j, ((i + 1) % nu) * nv + j
            c, d = ((i + 1) % nu) * nv + (j + 1) % nv, i * nv + (j + 1) % nv
            f += [(a, b, c), (a, c, d)]
    return v, f


def write_obj(path, verts, quads, extras=True):
    lines = ["# a cube", "o cube"]
    lines += [f"v {x} {y} {z}" for x, y, z in verts]
    if extras:
        lines += ["vt 0 0", "vn 0 0 1"]
        lines += ["f " + " ".join(f"{i + 1}/1/1" for i in q) for q in quads[:-1]]
        lines += ["f " + " ".join(str(i - len(verts)) for i in quads[-1])]  # negative indices count back
    else:
        lines += ["f " + " ".join(str(i + 1) for i in q) for q in quads]
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def test_an_obj_cube_reads_closed_with_its_volume(tmp_path):
    src = write_obj(tmp_path / "cube.obj", [(2 * x, 2 * y, 2 * z) for x, y, z in CUBE_V], CUBE_QUADS)
    h = Hardware("plate", (0, 0, 1), shape="mesh", source=src, scale=0.01)
    v, f = H.mesh_surface(h)
    assert len(v) == 8 and len(f) == 12
    assert H.volume(h) == pytest.approx(0.02**3)
    c, he = H.mesh_bounds(h)
    assert np.allclose(c, 0.01) and np.allclose(he, 0.01)
    assert H.hardware_boxes(h) == [((0.01, 0.01, 0.01), (0.01, 0.01, 0.01))]


def write_gltf(path, verts, tris, binary=False, node=None):
    """A one-mesh glTF (or .glb) holding ``verts`` (float32) and ``tris`` (uint16 indices)."""
    import base64
    import json
    import struct

    v = np.asarray(verts, np.float32)
    i = np.asarray(tris, np.uint16).ravel()
    pad = (-i.nbytes) % 4
    data = i.tobytes() + b"\0" * pad + v.tobytes()
    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [node or {"name": "root", "children": [1]}, {"name": "buckle", "mesh": 0}],
        "meshes": [{"name": "buckle_mesh", "primitives": [{"attributes": {"POSITION": 1}, "indices": 0}]}],
        "buffers": [{"byteLength": len(data)}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": i.nbytes},
                        {"buffer": 0, "byteOffset": i.nbytes + pad, "byteLength": v.nbytes}],
        "accessors": [{"bufferView": 0, "componentType": 5123, "count": len(i), "type": "SCALAR"},
                      {"bufferView": 1, "componentType": 5126, "count": len(v), "type": "VEC3",
                       "min": v.min(0).tolist(), "max": v.max(0).tolist()}],
    }  # fmt: skip
    if binary:
        text = json.dumps(doc).encode()
        text += b" " * ((-len(text)) % 4)
        data += b"\0" * ((-len(data)) % 4)
        body = struct.pack("<II", len(text), 0x4E4F534A) + text + struct.pack("<II", len(data), 0x004E4942) + data
        path.write_bytes(b"glTF" + struct.pack("<II", 2, 12 + len(body)) + body)
    else:
        doc["buffers"][0]["uri"] = "data:application/octet-stream;base64," + base64.b64encode(data).decode()
        path.write_text(json.dumps(doc))
    return str(path)


@pytest.mark.parametrize("binary", [False, True])
def test_a_gltf_cube_reads_z_up_with_its_node_transform(tmp_path, binary):
    # glTF is Y up: a cube lifted 3 along glTF's +Y sits 3 up in Orrun FX's Z; its node scales it by 2
    node = {"name": "root", "translation": [0, 3, 0], "scale": [2, 2, 2], "children": [1]}
    src = write_gltf(tmp_path / ("cube.glb" if binary else "cube.gltf"), CUBE_V, cube_tris(), binary, node)
    v, f = H.read_mesh(src)
    assert len(v) == 8 and len(f) == 12
    assert np.allclose(v.min(0), (0, -2, 3)) and np.allclose(v.max(0), (2, 0, 5))
    h = Hardware("plate", (0, 0, 1), shape="mesh", source=src, scale=0.01)
    assert H.volume(h) == pytest.approx(0.02**3)  # closed and turned outward (the quarter turn keeps handedness)
    assert len(H.read_mesh(src, "buckle")[0]) == 8 and len(H.read_mesh(src, "buckle_mesh")[0]) == 8
    with pytest.raises(ValueError, match="no mesh named 'strap'"):
        H.read_mesh(src, "strap")


def test_an_inside_out_mesh_is_turned_outward():
    flipped = [(a, c, b) for a, b, c in cube_tris()]
    v, f = H.closed_surface(CUBE_V, flipped)
    assert H._signed_volume(v, f) == pytest.approx(1.0)


def test_split_points_along_texture_seams_are_merged():
    # each face with its own four corners, as exporters write a cube with per-face normals
    verts, tris = [], []
    for q in CUBE_QUADS:
        k = len(verts)
        verts += [CUBE_V[i] for i in q]
        tris += [(k, k + 1, k + 2), (k, k + 2, k + 3)]
    v, f = H.closed_surface(verts, tris)
    assert len(v) == 8 and H._signed_volume(v, f) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "tris, words",
    [
        (cube_tris()[:-2], "not closed (4 open edges"),
        (cube_tris()[:-1] + [(cube_tris()[-1][0], cube_tris()[-1][2], cube_tris()[-1][1])], "not wound consistently"),
        (cube_tris(CUBE_QUADS[:-1] + [tuple(reversed(CUBE_QUADS[-1]))]), "not wound consistently"),
        (cube_tris() + [(0, 1, 2), (0, 2, 1)], "shared by more than two"),
    ],
)
def test_surfaces_that_are_not_closed_solids_are_refused(tris, words):
    with pytest.raises(ValueError, match=words.replace("(", r"\(")):
        H.closed_surface(CUBE_V, tris)


def test_mesh_pieces_are_checked_when_made():
    with pytest.raises(ValueError, match="needs a source file, or points and triangles"):
        H.check(Hardware("x", (0, 0, 0), shape="mesh"))
    with pytest.raises(ValueError, match="set shape 'mesh'"):
        H.check(Hardware("x", (0, 0, 0), (0.01, 0.01, 0.01), points=tuple(CUBE_V), triangles=tuple(cube_tris())))
    with pytest.raises(ValueError, match="no such file"):
        H.check(Hardware("x", (0, 0, 0), shape="mesh", source="nowhere.obj"))
    with pytest.raises(ValueError, match="read OBJ, USD or glTF"):
        H.check(Hardware("x", (0, 0, 0), shape="mesh", source="ring.stl"))
    with pytest.raises(ValueError, match="scale must be positive"):
        H.check(Hardware("x", (0, 0, 0), shape="mesh", points=tuple(CUBE_V), triangles=tuple(cube_tris()), scale=0))


def test_a_usd_mesh_is_read_in_metres_with_its_transform(tmp_path):
    pytest.importorskip("pxr.Usd")
    from pxr import Gf, Usd, UsdGeom
    path = str(tmp_path / "clasp.usda")
    stage = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageMetersPerUnit(stage, 0.01)  # centimetres
    UsdGeom.Xform.Define(stage, "/hw")
    UsdGeom.Mesh.Define(stage, "/hw/decoy")  # not the one asked for
    m = UsdGeom.Mesh.Define(stage, "/hw/clasp")
    m.CreatePointsAttr([Gf.Vec3f(*p) for p in CUBE_V])
    m.CreateFaceVertexCountsAttr([4] * 6)
    m.CreateFaceVertexIndicesAttr([i for q in CUBE_QUADS for i in q])
    UsdGeom.Xformable(m).AddTranslateOp().Set(Gf.Vec3d(10, 0, 0))
    stage.Save()
    h = Hardware("clasp", (0, 0, 1), shape="mesh", source=path, prim="/hw/clasp")
    v, _ = H.mesh_surface(h)
    assert np.allclose(v.min(axis=0), (0.1, 0, 0)) and np.allclose(v.max(axis=0), (0.11, 0.01, 0.01))
    assert H.volume(h) == pytest.approx(1e-6)
    with pytest.raises(ValueError, match="no mesh at /hw/none"):
        H.check(Hardware("clasp", (0, 0, 1), shape="mesh", source=path, prim="/hw/none"))


def test_mesh_pieces_survive_save_and_load_and_the_engine_makes_them():
    v, f = ring()
    h = Hardware("ring", (0, 0, 1), shape="mesh", points=tuple(v), triangles=tuple(f))
    d = {k: (list(map(list, x)) if k in ("points", "triangles") else x) for k, x in h.__dict__.items()}
    back = hardware_from_dict(d)
    assert back == h
    e = Engine()
    e.create_object("hardware", "ring", position=[0, 0, 1], shape="mesh", points=v, triangles=f, material="steel")
    assert H.volume(e.scene.hardware[0]) == pytest.approx(2 * math.pi**2 * 0.02 * 0.004**2, rel=0.06)  # 32 x 12 facets
    with pytest.raises(CommandError, match="not closed"):
        e.create_object("hardware", "torn", position=[0, 0, 1], shape="mesh", points=v, triangles=f[:-1])


@needs_tetwild
def test_a_ring_fills_with_tetrahedra_that_keep_its_volume_and_hole(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ORRUNFX_TET_CACHE", str(tmp_path.parent / "tets"))
    v, f = H.closed_surface(*ring(nu=30))
    pts, surface, tets = H.fill_tets(v, f)
    assert list(tmp_path.iterdir()) == []  # the mesher leaves nothing behind
    p = pts[tets]
    vol = np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0]) / 6
    assert (vol > 0).all()
    assert vol.sum() == pytest.approx(H._signed_volume(v, f), rel=0.02)
    assert H._signed_volume(pts, surface) == pytest.approx(vol.sum(), rel=1e-6)  # surface wound outward
    assert np.linalg.norm(pts[:, :2], axis=1).min() > 0.015  # the hole stays open
    assert H.fill_tets(v, f)[0] is pts  # meshed once


@needs_tetwild
def test_a_piece_is_meshed_the_same_way_on_every_run(tmp_path, monkeypatch):
    """fTetWild meshes a piece differently each time; the cached result keeps the sim repeatable."""
    import subprocess
    import sys

    monkeypatch.setenv("ORRUNFX_TET_CACHE", str(tmp_path))
    code = (
        "import hashlib, numpy as np, sys; sys.path.insert(0, {tests!r}); import test_mesh_hardware as T; "
        "from orrunfx.cloth import hardware as H; v, f = H.closed_surface(*T.ring(nu=24)); "
        "print(hashlib.sha256(b''.join(np.ascontiguousarray(a).tobytes() for a in H.fill_tets(v, f))).hexdigest())"
    ).format(tests=str(Path(__file__).parent))
    runs = [subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=tmp_path)
            for _ in range(2)]  # fmt: skip
    assert runs[0].stdout.strip() == runs[1].stdout.strip() != ""
    assert len(list(tmp_path.glob("*.npz"))) == 1


def test_vbd_collides_with_a_mesh_piece_as_a_solid():
    pytest.importorskip("newton")
    v, f = ring()
    s = Scene()
    s.settings.cloth_backend = "vbd"
    s.hardware.append(Hardware("ring", (0, 0, 1.0), shape="mesh", points=tuple(v), triangles=tuple(f)))
    sim = Simulation(s)
    try:
        c = sim.solvers["cloth"]
        assert c.hardware_mass("ring") == pytest.approx(7850 * H.volume(s.hardware[0]), rel=1e-3)
    finally:
        sim.close()


@needs_zozo
@pytest.mark.zozo
@pytest.mark.slow
def test_a_dropped_buckle_falls_freely():
    # a regression: overly stiff hardware made ZOZO's solve under-converge, and pieces sank as if through syrup
    s = Scene()
    s.settings.cloth_backend = "zozo"
    s.straps.append(Strap("p", (-0.15, 0.3, 0.3), (0.15, 0.3, 0.3), width=0.02, material="nylon_webbing", resolution=0.02))
    s.attachments.append(Attachment("p", "start", "world"))
    s.hardware.append(Hardware("b", (0.0, 0.1, 0.296), (0.02, 0.004, 0.004), material="steel"))
    sim = Simulation(s)
    try:
        sim.step(4)
        dropped = 0.296 - sim.solvers["cloth"].hardware_transform("b")[2]
        assert dropped == pytest.approx(0.5 * 9.81 * (4 / 24) ** 2, rel=0.1)
    finally:
        sim.close()


@needs_zozo
@pytest.mark.zozo
@pytest.mark.slow
@needs_tetwild
def test_a_modeled_ring_hangs_on_a_strap_through_its_hole():
    v, f = ring()
    s = Scene()
    s.settings.cloth_backend = "zozo"
    s.straps.append(Strap("s", (-0.15, 0, 0.3), (0.15, 0, 0.3), width=0.02, material="nylon_webbing", resolution=0.01))
    # the ring stands across the strap, which passes through it; it drops until its top rests on the strap
    s.hardware.append(Hardware("ring", (0.0, 0.0, 0.296), rotation=(0, 90, 0), shape="mesh", material="steel",
                               points=tuple(v), triangles=tuple(f)))  # fmt: skip
    s.attachments += [Attachment("s", "start", "world"), Attachment("s", "end", "world")]
    sim = Simulation(s)
    try:
        c = sim.solvers["cloth"]
        sim.step(24)
        x, y, z = c.hardware_transform("ring")[:3]
        strap_mid = c.positions("s")[np.abs(c.positions("s")[:, 0]) < 0.012, 2].mean()
        # hung by its inner top edge: centre one inner radius (16 mm) below the strap, give or take contact gap
        assert strap_mid - z == pytest.approx(0.0145, abs=0.004)  # fTetWild meshes the ring a little differently each time
        assert abs(x) < 0.01 and abs(y) < 0.005
        assert 0.25 < z < 0.3
    finally:
        sim.close()

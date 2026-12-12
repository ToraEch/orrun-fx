# SPDX-License-Identifier: GPL-3.0-or-later
"""Mesh painting (UDIM texels) on the same layer stack as splats, EXR maps, and the
mesh <-> splat link that keeps both painted alike."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from splatchar.paint import Layer, Mask, PaintLink, PaintScene, TexelScene, evaluate
from splatchar.paint.exr import read_exr, read_rgb, write_exr
from splatchar.paint.texels import read_obj, udim_tile

_spec = importlib.util.spec_from_file_location(
    "paint_parity_demo", Path(__file__).resolve().parents[2] / "scripts" / "paint_parity_demo.py"
)
demo = importlib.util.module_from_spec(_spec)
sys.modules["paint_parity_demo"] = demo
_spec.loader.exec_module(demo)


@pytest.fixture(scope="module")
def crate():
    V, F, UV = demo.crate_mesh(n=10)
    return V, F, UV


@pytest.fixture()
def tx(crate):
    V, F, UV = crate
    return TexelScene.from_mesh(V, F, UV, resolution=128, name="crate")


@pytest.fixture()
def sp():
    return demo.crate_surfels(m=40)


# ---------------------------------------------------------------- EXR
@pytest.mark.parametrize("comp", ["none", "zips", "zip"])
@pytest.mark.parametrize("half", [True, False])
def test_exr_round_trip(tmp_path, comp, half):
    y, x = np.mgrid[0:37, 0:53]
    img = np.stack([x / 53, y / 37, (x + y) % 7 / 7], -1).astype(np.float32)
    p = write_exr(tmp_path / "a.exr", img, half=half, compression=comp)
    back = read_rgb(p)
    assert back.shape == img.shape
    assert np.abs(back - img).max() < (1e-3 if half else 1e-7)


def test_exr_grey_and_names(tmp_path):
    g = np.linspace(0, 4, 64, dtype=np.float32).reshape(8, 8)  # HDR values survive
    write_exr(tmp_path / "g.exr", g, half=False)
    img, names = read_exr(tmp_path / "g.exr")
    assert names == ["Y"] and np.allclose(img[..., 0], g)


def test_exr_matches_openexr_when_installed(tmp_path):
    OpenEXR = pytest.importorskip("OpenEXR")
    y, x = np.mgrid[0:20, 0:30]
    img = np.stack([x / 30, y / 20, np.full(x.shape, 0.25)], -1).astype(np.float32)
    write_exr(tmp_path / "o.exr", img, compression="zip")
    with OpenEXR.File(str(tmp_path / "o.exr")) as f:
        theirs = np.asarray(f.channels()["RGB"].pixels, np.float32)
    assert np.abs(theirs - img).max() < 1e-3


# ---------------------------------------------------------------- texels
def test_texels_cover_the_islands_on_the_surface(tx, crate):
    V, F, UV = crate
    assert set(tx.tiles) == {1001, 1002}
    # each face island is 0.45 x 0.45 of a 128 tile: about (0.45 * 128)^2 texels, 6 islands
    expect = 6 * (0.45 * 128) ** 2
    assert 0.9 * expect < len(tx) < 1.1 * expect
    assert (udim_tile(tx.uv[:, 0], tx.uv[:, 1]) == tx.texel_tile).all()
    # texels sit on the rounded box and their normals point out
    assert np.abs(tx.positions).max() <= 0.15 + 1e-6
    assert ((tx.normals * tx.positions).sum(1) > 0).all()
    # tangent frames are orthonormal with z = normal
    R = tx.frames
    assert np.allclose(np.einsum("nij,nik->njk", R, R), np.eye(3), atol=1e-6)
    # footprints about one texel: 0.3 m face edge over ~57.6 texels
    assert 0.5 * 0.3 / 57.6 < 2 * np.median(tx.radius) < 2.0 * 0.3 / 57.6


def test_same_stack_evaluates_on_texels_and_surfels(tx, sp):
    from splatchar.paint.smart import smart_material_layers

    for sc in (tx, sp):
        sc.layers = smart_material_layers("painted_metal_worn") + smart_material_layers("dust")
        ch = evaluate(sc)
        assert set(ch) >= {"albedo", "roughness", "specular", "normal"}
        assert np.isfinite(ch["albedo"]).all()


def test_mesh_bakes(tx):
    for name in ("curvature", "ao", "cavity", "thickness", "position", "world_normal"):
        v = tx.make_bake(name)
        assert v.shape == (len(tx),) and np.isfinite(v).all(), name
    curv = tx.make_bake("curvature")
    # rounded edges are convex, face middles flat
    on_edge = np.sum(np.abs(tx.positions) > 0.15 - 0.03 + 1e-3, axis=1) >= 2
    mid = np.sum(np.abs(tx.positions) < 0.08, axis=1) == 2
    assert curv[on_edge].mean() > curv[mid].mean() + 0.1


def test_maps_round_trip_and_padding(tx, tmp_path):
    tx.layers = [Layer("red", channels={"albedo": {"value": [0.6, 0.1, 0.05]}, "roughness": {"value": 0.3}})]
    written = tx.write_maps(tmp_path, fmt="exr", pad=4)
    assert set(written["albedo"]) == {1001, 1002}
    img = read_rgb(written["albedo"][1001])
    assert img.shape == (128, 128, 3)
    # islands are padded outward: texels just outside an island carry its colour
    row = 128 - 1 - int(0.03 * 128) + 2  # 2 texels below island (0.03, 0.03)'s bottom edge
    assert np.allclose(img[row, 20], [0.6, 0.1, 0.05], atol=2e-3)
    back = tx.from_images({t: read_rgb(p) for t, p in written["albedo"].items()})
    assert np.abs(back - evaluate(tx)["albedo"]).max() < 2e-3
    # tangent-space normal map of an unpainted mesh is flat (0.5, 0.5, 1)
    nm = read_rgb(written["normal"][1002])
    covered = tx.to_images(np.ones(len(tx)), pad=0)[1002] > 0
    assert np.allclose(nm[covered], [0.5, 0.5, 1.0], atol=2e-3)
    png = tx.write_maps(tmp_path / "png", fmt="png")
    assert Path(png["albedo"][1001]).exists() and Path(png["roughness"][1002]).exists()


def test_texel_project_file_round_trip(tx, tmp_path):
    tx.layers = [Layer("p", kind="paint", meta={"uid": "abc", "made_by": "ai", "recipe": {"model": "x"}})]
    tx.layers[0].ensure_paint_channel("albedo", len(tx), 3)
    tx.layers[0].painted["albedo"][:10] = 1.0
    tx.layers[0].alpha["albedo"][:10] = 1.0
    p = tx.save(tmp_path / "m.splatpaint.npz")
    back = PaintScene.load(p)
    assert isinstance(back, TexelScene) and back.domain == "texels"
    assert back.tiles == tx.tiles and len(back) == len(tx)
    assert back.layers[0].meta == {"uid": "abc", "made_by": "ai", "recipe": {"model": "x"}}
    assert np.allclose(evaluate(back)["albedo"], evaluate(tx)["albedo"], atol=1e-5)
    assert (back.texel_row == tx.texel_row).all()


# ---------------------------------------------------------------- UDIM source and mask (AI layers)
def test_udim_fill_source_and_mask(tx, sp, tmp_path):
    maps, conf = {}, {}
    y, x = np.mgrid[0:128, 0:128] / 128.0
    for t in (1001, 1002):
        smooth = np.stack([x, y, np.full(x.shape, 0.2 * (t - 1000))], -1).astype(np.float32)
        maps[t] = str(write_exr(tmp_path / f"alb.{t}.exr", smooth))
        c = np.zeros((128, 128), np.float32)
        c[:, :64] = 1.0  # confident on the left half of each tile
        conf[t] = str(write_exr(tmp_path / f"conf.{t}.exr", c))
    ai = Layer(
        "AI skin",
        channels={"albedo": {"udim": {"maps": {"albedo": maps}}}},
        masks=[Mask("udim", {"maps": conf})],
        meta={"made_by": "ai"},
    )
    tx.layers = [ai]
    ch = evaluate(tx)
    left = (tx.uv[:, 0] % 1.0) < 0.49
    right = (tx.uv[:, 0] % 1.0) > 0.51
    # texels read their own pixel where the mask is 1, and keep the base where it is 0
    want = tx.from_images({t: read_rgb(p) for t, p in maps.items()})
    assert np.abs(ch["albedo"][left] - want[left]).max() < 1e-3
    assert np.allclose(ch["albedo"][right], 0.5, atol=1e-6)
    # surfels without uvs say why; once linked to the mesh they read the same maps
    sp.layers = []
    with pytest.raises(ValueError, match="no uvs"):
        from splatchar.paint.layers import sample_udim

        sample_udim(sp, maps)
    link = PaintLink(tx, sp)
    assert len(sp.layers) == 1 and sp.layers[0].meta["made_by"] == "ai"
    assert link.parity()["albedo"]["mean"] < 0.03


# ---------------------------------------------------------------- the link
def test_link_strokes_and_projection_land_on_both(tx, sp):
    link = PaintLink(tx, sp)
    link.share_bakes(("curvature",))
    uid = link.add_layer(Layer("Stroke", kind="paint"))
    cam = demo.look_at([0.0, -0.6, 0.0], w=256, h=256, fov=40)
    hits = link.stroke(uid, cam, [[128, 128], [140, 130]], "albedo", (0.9, 0.05, 0.05), radius_px=12)
    assert hits["texels"] > 0 and hits["surfels"] > 0
    for d in ("texels", "surfels"):
        sc = link.scene(d)
        a = sc.layers[-1].alpha["albedo"]
        # only the front face (-y) got paint
        assert (sc.positions[a > 0.5, 1] < -0.14).all()
    assert link.parity()["albedo"]["p95"] < 0.15
    # fill layers and generator masks match with nothing copied
    fill = link.add_layer(Layer("Edge", channels={"albedo": {"value": [0.8, 0.8, 0.8]}}, masks=[Mask("curvature")]))
    link.set_layer(fill, opacity=0.5, name="Edge wear")
    assert link.layer(fill, "surfels").name == "Edge wear" and link.layer(fill, "surfels").opacity == 0.5
    link.move_layer(fill, 0)
    assert tx.layers[0].meta["uid"] == fill == sp.layers[0].meta["uid"]
    # painting the mask of a fill layer works on both
    link.stroke(fill, cam, [[128, 128]], mask=True, radius_px=20)
    assert link.layer(fill, "texels").paint_mask().values.max() > 0.5
    assert link.layer(fill, "surfels").paint_mask().values.max() > 0.5
    with pytest.raises(ValueError, match="fill layer"):
        link.stroke(fill, cam, [[128, 128]], "albedo", (1, 1, 1))
    link.remove_layer(fill)
    assert fill not in link.uids() and len(tx.layers) == len(sp.layers)


def test_link_push_carries_one_sided_paint(tx, sp):
    link = PaintLink(tx, sp)
    uid = link.add_layer(Layer("Import", kind="paint"))
    ly = link.layer(uid, "texels")
    ly.ensure_paint_channel("roughness", len(tx), 1)
    top = tx.positions[:, 2] > 0.14
    ly.painted["roughness"][top] = 0.9
    ly.alpha["roughness"][top] = 1.0
    link.push(uid, "texels")
    s = link.layer(uid, "surfels")
    s_top = sp.positions[:, 2] > 0.145
    s_bottom = sp.positions[:, 2] < 0.0
    assert s.alpha["roughness"][s_top].mean() > 0.9
    assert s.alpha["roughness"][s_bottom].max() < 1e-9  # no bleed through to the other side


# ---------------------------------------------------------------- commands
def _write_obj(path, V, F, UV):
    with open(path, "w") as f:
        for v in V:
            f.write(f"v {v[0]} {v[1]} {v[2]}\n")
        for t in UV:
            f.write(f"vt {t[0]} {t[1]}\n")
        for a, b, c in F + 1:
            f.write(f"f {a}/{a} {b}/{b} {c}/{c}\n")


def test_mesh_commands(crate, sp, tmp_path):
    from splatchar.commands import run

    V, F, UV = crate
    obj = tmp_path / "crate.obj"
    _write_obj(obj, V, F, UV)
    V2, F2, UV2, UVF2 = read_obj(obj)
    assert np.allclose(V2, V) and (F2 == F).all() and np.allclose(UV2[UVF2], UV[F])
    proj = str(tmp_path / "crate.splatpaint.npz")
    info = run("paint_new_mesh", source=str(obj), out=proj, resolution="64", bake="curvature,ao")
    assert info["domain"] == "texels" and set(info["tiles"]) == {"1001", "1002"}
    run("paint_smart_material", project=proj, name="painted_metal_worn")
    maps = run("paint_export_maps", project=proj, out_dir=str(tmp_path / "maps"), fmt="exr")
    assert Path(maps["maps"]["albedo"]["1002"]).exists()
    r = run("paint_render", project=proj, out_png=str(tmp_path / "r.png"), size=96, supersample=1)
    from PIL import Image

    a = np.asarray(Image.open(r["image"]))
    assert r["domain"] == "texels" and a[..., 3].mean() > 20
    sp_proj = str(tmp_path / "s.splatpaint.npz")
    sp.save(sp_proj)
    out = run("paint_sync", mesh_project=proj, splat_project=sp_proj)
    assert len(out["layers"]) == 4
    assert len(PaintScene.load(sp_proj).layers) == 4

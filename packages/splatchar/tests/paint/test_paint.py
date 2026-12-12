# SPDX-License-Identifier: GPL-3.0-or-later
"""Splat Painter engine and commands (numpy, CPU)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from splatchar.paint import brush as BR
from splatchar.paint import layers as L
from splatchar.paint.bake import bake_ao, bake_curvature
from splatchar.paint.colors import acescg_to_srgb, srgb_to_acescg
from splatchar.paint.demo import demo_prop, frames_from_normals, matrix_to_quat
from splatchar.paint.scene import PaintScene
from splatchar.paint.smart import SMART_MATERIALS, save_smart_material, smart_material_layers


def sphere_scene(n=4000, r=0.1, inward=False):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5**0.5) * i
    nrm = np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)
    pos = r * nrm
    if inward:
        nrm = -nrm
    spacing = np.sqrt(4 * np.pi * r * r / n)
    scl = np.column_stack([np.full(n, 0.6 * spacing)] * 2 + [np.zeros(n)])
    return PaintScene(pos, matrix_to_quat(frames_from_normals(nrm)), scl, np.ones(n))


def front_cam(center, dist=1.0, f=800.0, w=640, h=480):
    eye = np.asarray(center) + np.array([0.0, -dist, 0.0])
    R = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
    w2c = np.eye(4)
    w2c[:3, :3] = R
    w2c[:3, 3] = -R @ eye
    return BR.ViewCam.from_opencv([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], w2c, w, h)


@pytest.fixture(scope="module")
def prop():
    sc = demo_prop(0.005)
    sc.bakes["curvature"] = bake_curvature(sc.positions, sc.normals, edge_width=0.01, radius=sc.radius)
    sc.bakes["ao"] = bake_ao(sc.positions, sc.normals, radius=sc.radius, rays=12)
    return sc


def test_normals_and_quaternions():
    sc = sphere_scene(500)
    radial = sc.positions / np.linalg.norm(sc.positions, axis=1, keepdims=True)
    assert np.allclose(sc.normals, radial, atol=1e-6)
    assert np.allclose(sc.base["normal"], radial, atol=1e-6)


def test_curvature_sign_and_size():
    r, e = 0.1, 0.02
    out = bake_curvature(sphere_scene(r=r).positions, sphere_scene(r=r).normals, edge_width=e)
    want = np.tanh(2 / r * e / 2)
    assert abs(np.median(out) - want) < 0.08
    inside = sphere_scene(r=r, inward=True)
    assert np.median(bake_curvature(inside.positions, inside.normals, edge_width=e)) < -0.5 * want


def test_ao_open_sphere_and_crease(prop):
    sc = sphere_scene(2000)
    assert bake_ao(sc.positions, sc.normals, radius=sc.radius, rays=16).mean() > 0.95
    ao = prop.bakes["ao"]
    # the underside of the receiver between grip and magazine is more occluded than the top rail
    under = (
        (prop.positions[:, 2] < -0.039) & (prop.positions[:, 2] > -0.041) & (np.abs(prop.positions[:, 0] + 0.02) < 0.03)
    )
    top = prop.positions[:, 2] > 0.054
    assert ao[under].mean() < ao[top].mean() - 0.1


def test_fill_blends_masks_and_cache(prop):
    sc = PaintScene(prop.positions, prop.rotations, prop.scales, prop.opacity, bakes=dict(prop.bakes))
    red = [0.6, 0.05, 0.02]
    sc.layers.append(L.Layer("Red", channels={"albedo": {"value": red}, "roughness": {"value": 0.9}}))
    out = L.evaluate(sc)
    assert np.allclose(out["albedo"], red) and np.allclose(out["roughness"], 0.9)
    sc.layers.append(
        L.Layer("Half", opacity=0.5, channels={"albedo": {"value": [0.0, 0.0, 0.0]}}, blend={"albedo": "multiply"})
    )
    assert np.allclose(L.evaluate(sc)["albedo"], np.array(red) * 0.5)
    # a convex-curvature mask hits edges, not flat faces
    sc.layers.append(
        L.Layer("Edges", channels={"albedo": {"value": [1, 1, 1]}}, masks=[L.Mask("curvature", lo=0.1, hi=0.3)])
    )
    m = L.layer_mask(sc, sc.layers[-1])
    c = sc.bakes["curvature"]
    assert m[c > 0.35].mean() > 0.9 and m[np.abs(c) < 0.05].max() == 0
    # mask ops and levels
    mk = L.Mask("noise", {"scale": 0.02}, lo=0.4, hi=0.6, invert=True)
    v = mk.evaluate(sc)
    assert v.min() >= 0 and v.max() <= 1 and 0.1 < v.mean() < 0.9
    stack = L.mask_stack(sc, [L.Mask("constant", {"value": 1.0}), L.Mask("facing", op="subtract")])
    up = sc.base["normal"][:, 2] > 0.99
    assert np.allclose(stack[up], 0, atol=0.02)
    cache = {}
    a, b = L.evaluate(sc, cache=cache), L.evaluate(sc, cache=cache)
    assert cache and all(np.allclose(a[k], b[k]) for k in a)
    assert all(np.allclose(a[k], L.evaluate(sc)[k]) for k in a)


def test_bump_normals_stay_unit(prop):
    sc = PaintScene(prop.positions, prop.rotations, prop.scales, prop.opacity)
    sc.layers.append(L.Layer("Bump", channels={"normal": {"bump": {"scale": 0.01, "strength": 0.8}}}))
    n = L.evaluate(sc)["normal"]
    assert np.allclose(np.linalg.norm(n, axis=1), 1, atol=1e-6)
    tilt = np.degrees(np.arccos(np.clip((n * sc.normals).sum(1), -1, 1)))
    assert 0.5 < np.median(tilt) < 45


def test_smart_materials_evaluate(prop):
    for name in SMART_MATERIALS:
        sc = PaintScene(prop.positions, prop.rotations, prop.scales, prop.opacity, bakes=dict(prop.bakes))
        sc.layers = smart_material_layers(name)
        out = L.evaluate(sc)
        assert np.isfinite(out["albedo"]).all() and (out["albedo"] >= 0).all(), name
        assert (out["roughness"] >= 0).all() and (out["roughness"] <= 1).all(), name
    # worn metal: edges end up shinier (steel) than flat paint
    sc = PaintScene(prop.positions, prop.rotations, prop.scales, prop.opacity, bakes=dict(prop.bakes))
    sc.layers = smart_material_layers("painted_metal_worn")
    rough = L.evaluate(sc)["roughness"]
    c = sc.bakes["curvature"]
    assert rough[c > 0.4].mean() < rough[np.abs(c) < 0.02].mean() - 0.05


def test_save_load_round_trip(tmp_path, prop):
    sc = PaintScene(
        prop.positions, prop.rotations, prop.scales, prop.opacity, bakes=dict(prop.bakes), meta={"name": "x"}
    )
    sc.layers = smart_material_layers("painted_metal_worn")
    paint = L.Layer("Paint", "paint")
    paint.ensure_paint_channel("albedo", len(sc), 3)
    paint.painted["albedo"][:10] = [1, 0, 0]
    paint.alpha["albedo"][:10] = 1
    paint.paint_mask().values = np.linspace(0, 1, len(sc))
    tri = np.random.default_rng(0).random((8, 8, 3))
    sc.layers += [paint, L.Layer("Tri", channels={"albedo": {"triplanar": {"scale": 0.05}, "image": tri}})]
    p = sc.save(tmp_path / "p.splatpaint.npz")
    back = PaintScene.load(p)
    assert len(back.layers) == len(sc.layers) and back.meta == {"name": "x"}
    a, b = L.evaluate(sc), L.evaluate(back)
    assert all(np.allclose(a[k], b[k], atol=1e-5) for k in a)
    out = save_smart_material(sc.layers, tmp_path / "sm.json", "test")
    again = smart_material_layers(str(out))
    assert [x.name for x in again] == [x.name for x in sc.layers if x.kind == "fill"]


def test_ply_round_trip(tmp_path, prop):
    sc = PaintScene(prop.positions, prop.rotations, prop.scales, prop.opacity)
    sc.base["albedo"] = srgb_to_acescg(np.random.default_rng(1).random((len(sc), 3)))
    sc.base["roughness"] = np.full(len(sc), 0.3)
    p = sc.to_ply(tmp_path / "x.ply")
    back = PaintScene.from_ply(p)
    assert np.allclose(back.positions, sc.positions, atol=1e-6)
    assert np.abs(acescg_to_srgb(back.base["albedo"]) - acescg_to_srgb(sc.base["albedo"])).max() < 1e-3
    assert np.allclose(back.base["roughness"], 0.3)
    assert (np.einsum("ni,ni->n", back.normals, sc.normals) > 0.99).mean() > 0.97


def test_brush_visibility_and_dab():
    sc = sphere_scene(6000)
    cam = front_cam([0, 0, 0])
    vis = BR.visible_splats(sc, cam)
    facing_cam = sc.positions[:, 1] < -0.02
    behind = sc.positions[:, 1] > 0.02
    assert vis[facing_cam].mean() > 0.95 and not vis[behind].any()
    lay = L.Layer("P", "paint")
    idx, w = BR.brush_weights(sc, cam, (320, 240), 40, 1.0, 0.5, visible=vis)
    assert len(idx) > 20 and w.max() > 0.9
    BR.paint_dab(lay, sc, "albedo", [1.0, 0.0, 0.0], idx, w)
    BR.paint_dab(lay, sc, "roughness", 0.1, idx, w)
    sc.layers.append(lay)
    out = L.evaluate(sc)
    hit = lay.alpha["albedo"] > 0.99
    assert hit.any() and np.allclose(out["albedo"][hit], [1, 0, 0], atol=0.02)
    assert np.allclose(out["roughness"][hit], 0.1, atol=0.02)
    BR.paint_dab(lay, sc, "albedo", 0, idx, np.ones(len(idx)), erase=True)
    assert lay.alpha["albedo"].max() == 0


def test_project_image_from_view():
    sc = sphere_scene(6000)
    cam = front_cam([0, 0, 0])
    img = np.zeros((480, 640, 3))
    img[:, :320] = [1, 0, 0]  # left half red
    img[:, 320:] = [0, 0, 1]  # right half blue
    lay = L.Layer("Proj", "paint")
    n = BR.project_image(sc, cam, img, lay)
    sc.layers.append(lay)
    out = L.evaluate(sc)
    strong = lay.alpha["albedo"] > 0.8
    assert n > 500
    left = strong & (sc.positions[:, 0] < -0.02)
    right = strong & (sc.positions[:, 0] > 0.02)
    assert out["albedo"][left, 0].mean() > 0.8 and out["albedo"][right, 2].mean() > 0.8


def test_commands_on_stub_package(tmp_path):
    from splatchar.commands import run
    from splatchar.package import read_character

    pkg = run("create_stub_character", out_dir=str(tmp_path / "chars"))["path"]
    proj = str(tmp_path / "arm.splatpaint.npz")
    info = run("paint_new", source=pkg, out=proj)
    assert info["splats"] > 100 and set(info["bakes"]) == {"ao", "curvature"}
    run("paint_smart_material", project=proj, name="skin_base")
    run(
        "paint_add_layer",
        project=proj,
        layer=json.dumps(
            {
                "name": "Freckles",
                "channels": {"albedo": {"value": [0.3, 0.12, 0.06]}},
                "masks": [{"kind": "noise", "params": {"scale": 0.01}, "lo": 0.6, "hi": 0.7}],
            }
        ),
    )
    run("paint_add_mask", project=proj, layer=0, mask='{"kind": "facing", "params": {"direction": [0, -1, 0]}}')
    run("paint_remove_mask", project=proj, layer=0, index=0)
    s = run("paint_stroke", project=proj, points="[[200, 256], [320, 256]]", value="[0.5, 0.0, 0.0]", radius_px=25)
    assert s["splats_touched"] > 5
    r = run("paint_render", project=proj, out_png=str(tmp_path / "a.png"), size=128)
    assert (tmp_path / "a.png").exists() and r["channel"] == "albedo"
    run("paint_render", project=proj, out_png=str(tmp_path / "m.png"), channel="mask", mask_layer=1, size=64)
    run("paint_export_ply", project=proj, out=str(tmp_path / "a.ply"))
    assert (tmp_path / "a.ply").exists()
    info = run("paint_info", project=proj)
    assert [x["name"] for x in info["layers"]][-2:] == ["Freckles", "Paint"]
    pub = run("paint_apply", project=proj)
    assert pub["version"].endswith("v002")
    before, after = read_character(pkg), read_character(pub["path"])
    assert not np.allclose(before.splats.albedo, after.splats.albedo)
    assert after.splats.normal is not None and after.splats.roughness is not None
    # re-opening the published version gives back the painted material as the new base
    proj2 = str(tmp_path / "arm2.splatpaint.npz")
    run("paint_new", source=pub["path"], out=proj2, bake="")
    sc1, sc2 = PaintScene.load(proj), PaintScene.load(proj2)
    ev = L.evaluate(sc1)
    assert np.abs(sc2.base["albedo"] - ev["albedo"]).max() < 1e-4
    assert np.abs(sc2.base["normal"] - ev["normal"]).max() < 1e-4

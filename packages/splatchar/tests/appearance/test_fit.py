# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np

from splatchar.appearance import lighting as LT
from splatchar.appearance.fit import Capture, FitOptions, fit_appearance, shading_leak
from splatchar.appearance.render import render, splat_view
from splatchar.splats import SplatSet


def test_known_flat_light_recovers_albedo(scene, flat_caps):
    ch, s, gt, _ = scene
    fs, rep = fit_appearance(ch.body.points, s, flat_caps, FitOptions(fit_material=False))
    assert np.abs(fs.albedo - gt.albedo).mean() < 0.03
    assert rep["splats_seen"] > 0.95 * len(s)
    assert rep["shading_leak"] < 0.2
    assert min(rep["psnr_db"]) > 35


def test_light_stage_recovers_roughness(scene, make_captures):
    ch, s, gt, _ = scene
    caps = make_captures(
        [LT.flat(), LT.light_stage([1, -1, 1]), LT.light_stage([-1, -1, 0.3]), LT.light_stage([0, 1, 0.5])]
    )
    fs, rep = fit_appearance(ch.body.points, s, caps, FitOptions(fit_normals=False, iterations=3))
    assert rep["material_fitted"] > 0.9 * len(s)
    assert np.abs(fs.roughness - gt.roughness).mean() < 0.1
    assert np.abs(fs.albedo - gt.albedo).mean() < 0.035


def test_unknown_lighting_is_estimated_and_removed(scene):
    ch, s, gt, cams = scene
    sv = splat_view(ch.body.points, None, gt)
    lt = LT.overcast()
    caps = [Capture(render(c, sv, gt, lt)[0], c, None) for c in cams[:6]]
    fs, rep = fit_appearance(
        ch.body.points, s, caps, FitOptions(fit_material=False, albedo_reference=gt.albedo.mean(0), sun_candidates=24)
    )
    assert rep["unknown_lighting"] == 6
    assert np.abs(fs.albedo - gt.albedo).mean() < 0.06
    est = LT.Lighting.from_spec(rep["estimated_lighting"][0])
    up, down = est.irradiance(np.array([[0, 0, 1.0], [0, 0, -1.0]]))
    assert up.mean() > down.mean()  # it found the sky above


def test_unseen_splats_are_filled_from_neighbours(scene, flat_caps):
    ch, s, gt, _ = scene
    caps = [c for c in flat_caps if c.camera.center[1] < 0]  # front half only
    fs, rep = fit_appearance(ch.body.points, s, caps, FitOptions(fit_material=False, iterations=1))
    assert np.isfinite(fs.albedo).all() and (fs.albedo >= 0).all() and (fs.albedo <= 1).all()


def test_shading_leak_detects_baked_light(scene):
    ch, s, gt, _ = scene
    baked = SplatSet(**gt.__dict__)
    sv = splat_view(ch.body.points, None, gt)
    lt = LT.light_stage([0, -1, 1])
    baked.albedo = np.clip(gt.albedo * (0.3 + np.maximum(sv.normals @ lt.dominant_direction(), 0))[:, None], 0, 1)
    assert shading_leak(ch.body.points, baked, [lt]) > 0.5
    assert shading_leak(ch.body.points, gt, [lt]) < 0.2


def test_fit_takes_any_binding_through_view_fn(scene, flat_caps):
    from splatchar.appearance.fit import binding_view

    ch, s, gt, _ = scene
    calls = []

    def view_fn(posed, posed_normals, splats):
        calls.append(posed is None)
        return binding_view(ch.body.points, posed, splats)

    fs, _ = fit_appearance(ch.body.points, s, flat_caps, FitOptions(fit_material=False, iterations=1), view_fn=view_fn)
    assert calls and all(calls)
    assert np.abs(fs.albedo - gt.albedo).mean() < 0.04

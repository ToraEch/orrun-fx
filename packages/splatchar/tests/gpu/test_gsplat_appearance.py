# SPDX-License-Identifier: GPL-3.0-or-later
"""GPU checks of the appearance path: gsplat renders what the numpy reference renders,
and the gsplat fit recovers material. Skipped without CUDA and gsplat."""

import json
import os
import time

import numpy as np
import pytest

from splatchar.appearance import gsplat_backend as G

pytestmark = pytest.mark.skipif(not G.available(), reason="needs torch with CUDA and gsplat")


@pytest.fixture(scope="module")
def scene():
    from splatchar.appearance import lighting as LT
    from splatchar.appearance.camera import orbit
    from splatchar.appearance.render import splat_view
    from splatchar.appearance.stretch import densify
    from splatchar.splats import SplatSet, rest_world
    from splatchar.stub import stub_arm

    ch = stub_arm(rings=61, segments=32)
    s, _ = densify(ch.splats, np.full(len(ch.splats), 4))
    P = ch.body.points
    pos, _, _ = rest_world(P, s)
    gt = SplatSet(**s.__dict__)
    gt.albedo = np.tile([0.45, 0.31, 0.25], (len(s), 1))
    gt.albedo[np.sin(pos[:, 1] * 300) * np.sin(pos[:, 2] * 250) > 0.6] = [0.25, 0.12, 0.08]
    gt.roughness = np.full(len(s), 0.35)
    gt.specular = np.full(len(s), 0.5)
    cams = orbit(P, 8, 384, 384, elevations=(10, -30, 50))
    return ch, s, gt, cams, splat_view(P, None, gt), LT


def test_gsplat_matches_numpy_reference(scene):
    from splatchar.appearance.render import render, splat_radiance

    ch, s, gt, cams, sv, LT = scene
    for cam in cams[:3]:
        ref, ref_a = render(cam, sv, gt, LT.studio())
        img, a = G.render_gsplat(cam, sv, splat_radiance(cam, sv, gt, LT.studio()))
        inside = (ref_a > 0.99) & (a > 0.99)
        assert inside.sum() > 1000
        # EWA (numpy) and exact ray-surfel (gsplat) agree away from silhouettes
        assert np.abs(img[inside] - ref[inside]).mean() < 0.01
        assert np.abs((a > 0.5).mean() - (ref_a > 0.5).mean()) < 0.01


def test_gsplat_fit_recovers_albedo_and_reports(scene, tmp_path):
    from splatchar.appearance.fit import Capture
    from splatchar.appearance.render import render

    ch, s, gt, cams, sv, LT = scene
    caps = []
    for i, c in enumerate(cams):
        lt = LT.flat() if i % 2 == 0 else LT.light_stage(np.r_[np.cos(i), np.sin(i), 0.7])
        caps.append(Capture(render(c, sv, gt, lt)[0], c, lt))
    t = time.time()
    fs, rep = G.fit_appearance_gsplat(ch.body.points, s, caps, steps=1500, lr=0.02)
    seconds = time.time() - t
    err = float(np.abs(fs.albedo - gt.albedo).mean())
    out = os.environ.get("SPLATCHAR_BENCH_OUT")
    if out:
        with open(out, "a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "test": "gsplat_fit",
                        "splats": len(s),
                        "captures": len(caps),
                        "seconds": seconds,
                        "albedo_mae": err,
                        "rough_mae": float(np.abs(fs.roughness - gt.roughness).mean()),
                    }
                )
                + "\n"
            )
    assert err < 0.04

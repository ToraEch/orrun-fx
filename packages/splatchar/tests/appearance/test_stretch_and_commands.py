# SPDX-License-Identifier: GPL-3.0-or-later
import json

import numpy as np
import pytest

from splatchar.appearance.concept import albedo_from_uv_texture
from splatchar.appearance.gate import default_poses, relight_check
from splatchar.appearance.render import pose_points, splat_view
from splatchar.appearance.stretch import compression_wrinkles, densify, in_plane_stretch, plan_density, stretch_opacity
from splatchar.cli import main as cli_main
from splatchar.commands import run
from splatchar.package import fingerprint, publish, read_character
from splatchar.stub import stub_arm


def test_stretch_opacity_keeps_coverage_per_area():
    a = np.array([0.5, 0.5, 0.9])
    st = np.array([1.0, 1.5, 0.5])
    out = stretch_opacity(a, st)
    assert out[0] == pytest.approx(0.5) and out[1] == pytest.approx(0.5)
    # two compressed splats over the same area cover what one did at rest
    assert 1 - (1 - out[2]) ** (1 / 0.25) == pytest.approx(0.9, rel=1e-6)


def test_uniform_stretch_is_measured_and_planned():
    ch = stub_arm(rings=9, segments=8)
    P, s = ch.body.points, ch.splats
    c = P.mean(0)
    smin, smax, _, _ = in_plane_stretch(P, c + 1.5 * (P - c), s.triangle)
    assert np.allclose(smin, 1.5) and np.allclose(smax, 1.5)
    f = plan_density(P, s, [c + 1.5 * (P - c)])
    assert (f == 3).all()  # ceil(1.5^2)
    d, parent = densify(s, f)
    assert len(d) == 3 * len(s)
    assert np.allclose(d.local_scale[:, :2], s.local_scale[parent, :2] / np.sqrt(3))
    assert np.allclose(d.barycentric.sum(1), 1) and (d.barycentric >= 0).all()
    assert np.allclose(d.albedo, s.albedo[parent])


def test_wrinkles_only_where_compressed():
    ch = stub_arm()
    P, s = ch.body.points, ch.splats
    n = splat_view(P, None, s).normals
    assert np.allclose(compression_wrinkles(P, P, s, n), n)
    posed = pose_points(ch, default_poses(ch)["elbow_flexed_120"])
    sv = splat_view(P, posed, s, wrinkles=False)
    w = compression_wrinkles(P, posed, s, sv.normals, wavelength=0.02)
    tilt = np.degrees(np.arccos(np.clip(np.einsum("ni,ni->n", w, sv.normals), -1, 1)))
    smin, *_ = in_plane_stretch(P, posed, s.triangle)
    assert tilt[smin >= 1 - 1e-9].max() < 1e-3
    assert tilt[smin < 0.8].max() > 5


def test_read_character_round_trip(tmp_path):
    ch = stub_arm()
    pub = publish(ch, tmp_path)
    back = read_character(pub.path)
    assert fingerprint(back) == fingerprint(ch)
    assert np.allclose(back.body.points, ch.body.points, atol=1e-6)
    assert np.allclose(back.skeleton.bind, ch.skeleton.bind)
    assert set(back.splats.extra) == {"melanin", "hemoglobin"}
    assert back.muscles[0].group == "flexor" and back.body_model == "stub"


def test_uv_texture_to_splats():
    ch = stub_arm(rings=5, segments=4)
    b = ch.body
    # face-varying uvs: u along the ring index, v along the segment index
    pts_uv = np.stack([(np.arange(len(b.points)) // 4) / 4, (np.arange(len(b.points)) % 4) / 4], 1)
    uvs = pts_uv[b.face_indices]
    tex = np.zeros((8, 8, 3))
    tex[:, :4] = [1.0, 0, 0]
    tex[:, 4:] = [0, 0, 1.0]
    a = albedo_from_uv_texture(
        b.face_counts, b.face_indices, uvs, tex, ch.splats.triangle, ch.splats.barycentric, "linear_rec709"
    )
    u = (ch.splats.barycentric[:, :, None] * pts_uv[ch.splats.triangle]).sum(1)[:, 0]
    assert (a[u < 0.4, 0] > a[u < 0.4, 2]).all() and (a[u > 0.6, 2] > a[u > 0.6, 0]).all()


def test_appearance_commands_end_to_end(tmp_path):
    pk = run("create_stub_character", out_dir=str(tmp_path / "pk"))
    caps = run(
        "render_captures",
        path=pk["path"],
        out_dir=str(tmp_path / "caps"),
        views=4,
        elevations="[10, 45]",
        light_stage=2,
        size=64,
    )
    assert caps["captures"] == 4 * 2 * 3
    fit = run("fit_appearance", path=pk["path"], captures=caps["folder"], iterations=2)
    assert fit["version"] == "stub_arm_v002" and fit["material_fitted"] > 0
    assert run("validate", path=fit["path"])["ok"]
    dense = run("densify_for_stretch", path=fit["path"], max_factor=4)
    assert dense["splats_after"] > dense["splats_before"] and run("validate", path=dense["path"])["ok"]
    img = run(
        "render_character",
        path=dense["path"],
        out_png=str(tmp_path / "r.png"),
        size=64,
        lighting='{"preset": "sunset", "rotate_deg": 45}',
        pose='{"lowerarm01.L": [0, -90, 0]}',
    )
    assert img["coverage"] > 0.02
    gate = run("relight_check", path=dense["path"], out_dir=str(tmp_path / "gate"), size=96)
    assert gate["shading_leak"] < 0.3 and (tmp_path / "gate" / "relight_check.png").exists()
    # 3 poses + 2 close-ups of the bent elbow, x 2 views x 3 lightings
    assert len(gate["renders"]) == 5 * 2 * 3
    assert gate["splat_growth"]["elbow_flexed_120_closeup"] < 1.5  # densified for stretch above
    kit = run("make_concept_kit", path=pk["path"], out_dir=str(tmp_path / "kit"), views=2, size=64)
    doc = json.loads((tmp_path / "kit" / "captures.json").read_text())
    assert kit["views"] == 2 and doc["captures"][0]["lighting"] is None
    assert (tmp_path / "kit" / "view_00_normal.png").exists()


def test_relight_check_on_stub(tmp_path):
    ch = stub_arm()
    r = relight_check(ch, tmp_path, size=96)
    assert set(r) >= {"ok", "worst_holes", "shading_leak", "stretch_range", "sheet"}
    assert r["stretch_range"][0] < 1 < r["stretch_range"][1]


def test_cli_parses_booleans(tmp_path, capsys):
    pk = run("create_stub_character", out_dir=str(tmp_path / "pk"))
    caps = run("render_captures", path=pk["path"], out_dir=str(tmp_path / "caps"), views=2, elevations="[10]", size=48)
    code = cli_main(
        [
            "fit-appearance",
            "--path",
            pk["path"],
            "--captures",
            caps["folder"],
            "--fit-material",
            "false",
            "--iterations",
            "1",
        ]
    )
    out = json.loads(capsys.readouterr().out)
    assert code == 0 and out["material_fitted"] == 0

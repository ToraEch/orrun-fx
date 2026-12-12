# SPDX-License-Identifier: GPL-3.0-or-later
import json
import subprocess
import sys

import numpy as np
import pytest

from splatchar.flesh import field as F
from splatchar.stub import stub_arm

wp = pytest.importorskip("warp")

from splatchar.flesh.gate import pose_at, run_gate  # noqa: E402
from splatchar.flesh.solver import FleshSettings, FleshSolver, field_eval  # noqa: E402


def test_round_cone_distance():
    one = np.array([0.1])
    p = F.Primitives(np.zeros((1, 3)), np.array([[0, 0, 1.0]]), one, one, np.array([1e-6]), ["x"])
    d, g = F.sdf(p, np.array([[0.3, 0, 0.5], [0, 0, 1.5]]))
    assert np.allclose(d, [0.2, 0.4])
    assert np.allclose(g, [[1, 0, 0], [0, 0, 1]])


def test_numpy_reference_matches_muscle_field():
    from splatchar.muscles import MuscleField

    ch = stub_arm(splats=False)
    world = pose_at(ch, 1.0, 90.0, 20.0, 0.5)
    pf = MuscleField(ch).at_pose(world)
    p = F.Primitives.from_rows(pf.primitives())
    x = ch.body.points + np.random.default_rng(2).normal(0, 0.01, ch.body.points.shape)
    d, g = F.sdf(p, x)
    assert np.abs(d - pf.sdf(x)).max() < 1e-9
    assert np.abs(g - pf.gradient(x, eps=1e-6)).max() < 2e-3


def test_shortening_muscle_bulges():
    ch = stub_arm(splats=False)
    rest = F.posed_primitives(ch)
    flexed = F.posed_primitives(ch, pose_at(ch, 1.0, 110.0, 0.0, 0.5))
    b = np.array([o.startswith("biceps") for o in rest.owner])
    assert flexed.ra[b].max() > rest.ra[b].max() * 1.1
    # bones keep their radius
    bone = np.array([o == "bone:upperarm01.L" for o in rest.owner])
    assert bone.any()
    assert np.allclose(flexed.ra[bone], rest.ra[bone])


@wp.kernel
def _eval(x: wp.array(dtype=wp.vec3), a: wp.array(dtype=wp.vec3), b: wp.array(dtype=wp.vec3),
          ra: wp.array(dtype=float), rb: wp.array(dtype=float), k: wp.array(dtype=float),
          d: wp.array(dtype=float), g: wp.array(dtype=wp.vec3), kn: float,
          rows: wp.array(dtype=int)):  # fmt: skip
    i = wp.tid()
    di, gi = field_eval(x[i], a, b, ra, rb, a, b, ra, rb, k, 0.0, kn, rows, 0, rows.shape[0])
    d[i] = di
    g[i] = gi


@pytest.mark.parametrize("normal_blend", [0.0, 0.01])
def test_warp_field_matches_numpy_reference(normal_blend):
    ch = stub_arm(splats=False)
    p = F.posed_primitives(ch, pose_at(ch, 1.0, 90.0, 20.0, 0.5))
    rng = np.random.default_rng(1)
    x = ch.body.points + rng.normal(0, 0.01, ch.body.points.shape)
    v3 = lambda a: wp.array(np.asarray(a, np.float32), dtype=wp.vec3, device="cpu")  # noqa: E731
    f = lambda a: wp.array(np.asarray(a, np.float32), dtype=float, device="cpu")  # noqa: E731
    d = wp.zeros(len(x), dtype=float, device="cpu")
    g = wp.zeros(len(x), dtype=wp.vec3, device="cpu")
    wp.launch(
        _eval,
        len(x),
        [
            v3(x),
            v3(p.a),
            v3(p.b),
            f(p.ra),
            f(p.rb),
            f(p.k),
            d,
            g,
            normal_blend,
            wp.array(np.arange(len(p.ra), dtype=np.int32), dtype=int, device="cpu"),
        ],
        device="cpu",
    )
    dn, gn = F.sdf(p, x, normal_blend)
    assert np.abs(d.numpy() - dn).max() < 1e-5
    assert np.abs(g.numpy() - gn).max() < 1e-3


def _solver(**kw):
    ch = stub_arm(splats=False)
    sol = FleshSolver(FleshSettings(**kw))
    sol.build(ch, "cpu")
    return ch, sol


def test_rest_pose_stays_put():
    ch, sol = _solver()
    for _ in range(24):
        sol.set_pose(ch.skeleton.bind)
        sol.step_frame()
    assert np.abs(sol.points() - ch.body.points).max() < 1e-6


def test_moving_at_constant_speed_has_no_lag():
    """Damping acts relative to the anchors, so a steadily moving arm drags no skin behind."""
    ch, sol = _solver()
    for f in range(48):
        world = ch.skeleton.bind.copy()
        world[:, :3, 3] += np.array([0.5, 0.0, 0.0]) * f / 24  # 0.5 m/s sideways
        sol.set_pose(world)
        if f:
            sol.step_frame()
    expected = ch.body.points + np.array([0.5, 0.0, 0.0]) * 47 / 24
    assert np.abs(sol.points() - expected).max() < 2e-4


def test_phase3_gate_passes():
    r = run_gate(device="cpu")
    assert r["passed"], r["metrics"]
    m = r["metrics"]
    assert m["stretch_ratio"] < 0.6 and m["mean_slide_mm"] > 1.0
    assert m["jiggle_mm"] > 1.0 and m["settle_s"] < 1.0


def test_flesh_gate_command_is_json(tmp_path):
    from splatchar import commands

    r = commands.run("run_flesh_gate", hold_s=1.0, cache_path=str(tmp_path / "arm.usda"))
    json.dumps(r)
    assert (tmp_path / "arm.usda").exists()
    assert "settings" in commands.run("flesh_settings")


def test_cli_stdout_is_pure_json():
    out = subprocess.run(
        [sys.executable, "-m", "splatchar.cli", "flesh-settings"], capture_output=True, text=True, check=True
    ).stdout
    json.loads(out)


def test_gate_on_meshless_skin_sheet():
    """Phase 1's SkinSheet (particles + kNN edges, no faces) rides the field like the mesh does."""
    r = run_gate(device="cpu", sheet_spacing=0.01)
    assert r["passed"], r["metrics"]
    assert r["particles"] > 1000


def test_solver_normals_are_unit():
    ch, sol = _solver()
    sol.set_pose(pose_at(ch, 1.0, 90.0, 0.0, 0.5))
    sol.step_frame()
    n = sol.normals()
    assert n.shape == (len(ch.body.points), 3)
    assert np.allclose(np.linalg.norm(n, axis=1), 1.0, atol=1e-4)


def test_device_skinning_matches_numpy_lbs():
    from splatchar.skinning import lbs

    ch, sol = _solver()
    world = pose_at(ch, 1.0, 100.0, 30.0, 0.5)
    sol.set_pose(world)
    b = ch.body
    ref = lbs(b.points, ch.skeleton, b.joint_indices, b.joint_weights, world)
    assert np.abs(sol.anchors() - ref).max() < 1e-5


def test_row_culling_matches_all_rows():
    """Each particle evaluates only nearby field rows; the result matches evaluating every row."""
    ch = stub_arm(splats=False)
    out = []
    for margin in (0.03, 10.0):  # 10 m keeps every row
        sol = FleshSolver(FleshSettings(cull_margin=margin))
        sol.build(ch, "cpu")
        for f in range(12):
            sol.set_pose(pose_at(ch, f / 24, 110.0, 35.0, 0.35))
            if f:
                sol.step_frame()
        out.append((sol.points(), sol.candidates_mean))
    assert out[0][1] < out[1][1]
    assert np.abs(out[0][0] - out[1][0]).max() < 5e-5  # float32 differences over 12 frames


def test_full_body_builds_with_few_rows_per_particle():
    full_body = pytest.importorskip("splatchar.full_body")
    ch = full_body.zanatomy_body()
    sol = FleshSolver(FleshSettings())
    sol.build(ch, "cpu")
    assert sol._M > 5000
    assert sol.candidates_mean < 0.05 * sol._M
    sol.set_pose(ch.skeleton.bind)
    sol.step_frame()
    assert np.abs(sol.points() - ch.body.points).max() < 1e-4


def _sheet_arm():
    from splatchar.muscles import triangles
    from splatchar.sheet import seed_sheet

    ch = stub_arm(splats=False)
    ch.sheet = seed_sheet(ch.body.points, triangles(ch.body), 0.01, ch.body.joint_indices, ch.body.joint_weights)
    return ch


def test_pose_skin_settles_on_the_sheet():
    from splatchar.flesh.pose import pose_skin

    ch = _sheet_arm()
    elbow = ch.skeleton.joints[2]
    rest = pose_skin(ch, {}, device="cpu")
    assert rest.points.shape == ch.sheet.rest.shape
    assert np.abs(rest.points - ch.sheet.rest).max() < 1e-4
    bent = pose_skin(ch, {elbow: [90, 0, 0]}, device="cpu")
    assert bent.settled and bent.points.shape == ch.sheet.rest.shape
    assert np.isfinite(bent.points).all()
    assert np.allclose(np.linalg.norm(bent.normals, axis=1), 1, atol=1e-4)
    assert np.abs(bent.points - rest.points).max() > 0.05  # the forearm moved


def test_simulate_skin_yields_each_frame():
    from splatchar.flesh.pose import simulate_skin

    ch = _sheet_arm()
    elbow = ch.skeleton.joints[2]
    frames = list(simulate_skin(ch, [{elbow: [10.0 * f, 0, 0]} for f in range(6)], device="cpu"))
    assert len(frames) == 6 and frames[-1].frames == 6
    assert np.abs(frames[-1].points - frames[0].points).max() > 0.01

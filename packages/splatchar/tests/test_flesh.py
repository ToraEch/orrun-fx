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
        sol = FleshSolver(FleshSettings(cull_margin=margin, max_slack=1.0))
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


@pytest.mark.parametrize("level", ["hero", "background", "crowd", "far"])
def test_lod_presets_follow_the_arm(level):
    from splatchar.flesh.pose import pose_skin

    ch = _sheet_arm()
    elbow = ch.skeleton.joints[2]
    rest = pose_skin(ch, {}, device="cpu", settings=FleshSettings.preset(level))
    assert np.abs(rest.points - ch.sheet.rest).max() < 1e-4
    bent = pose_skin(ch, {elbow: [90, 0, 0]}, device="cpu", settings=FleshSettings.preset(level))
    assert np.isfinite(bent.points).all() and np.abs(bent.points - rest.points).max() > 0.05
    assert np.allclose(np.linalg.norm(bent.normals, axis=1), 1, atol=1e-4)


def test_background_preset_passes_the_gate():
    r = run_gate(FleshSettings.preset("background"), "cpu")
    assert r["passed"], r["metrics"]


def test_joint_slack_unfolds_with_age():
    from splatchar.flesh.slack import SLACK_LIMIT, sheet_slack, slack_for_age

    assert slack_for_age(20) < slack_for_age(50) < slack_for_age(80) == SLACK_LIMIT == slack_for_age(120)
    ch = _sheet_arm()
    young, old = sheet_slack(ch, ch.sheet, age=20), sheet_slack(ch, ch.sheet, age=80)
    assert (young > 1.05).any() and old.max() >= young.max() and old.max() <= SLACK_LIMIT
    sol = FleshSolver(FleshSettings(max_slack=1.0))  # off
    sol.build(ch, "cpu", sheet=ch.sheet)
    assert np.all(sol.particle_slack() == 1.0)
    sol = FleshSolver(FleshSettings(skin_age=50))
    sol.build(ch, "cpu", sheet=ch.sheet)
    loose = sol.particle_slack() > 1.05
    assert np.allclose(sol.particle_slack(), sheet_slack(ch, ch.sheet, age=50))
    sol.set_pose(pose_at(ch, 0.0, 110, 35, 0.35))
    sol.step_frame()
    straight = sol.particle_strain()[loose].mean()
    for f in range(24):
        sol.set_pose(pose_at(ch, f / 24, 110, 35, 0.35))
        sol.step_frame()
    assert straight < 0.97 < sol.particle_strain()[loose].mean() + 0.05  # folds when straight, unfold when bent
    assert sol.particle_strain()[loose].mean() > straight


def _post_in_the_way(ch):
    """A rigid post (on the static root joint) that the forearm's skin swings into."""
    from splatchar.flesh.gate import FLEX_AXIS
    from splatchar.flesh.implants import Implant
    from splatchar.skinning import axis_angle

    sk = ch.skeleton
    lo, wr = sk.bind[sk.index("lowerarm01.L")][:3, 3], sk.bind[sk.index("wrist.L")][:3, 3]
    c = lo + axis_angle(FLEX_AXIS, np.radians(55.0))[:3, :3] @ ((lo + wr) / 2 - lo)
    B = sk.bind[sk.index("root")]
    to_local = lambda p: np.linalg.inv(B)[:3, :3] @ p + np.linalg.inv(B)[:3, 3]  # noqa: E731
    a, b = to_local(c - 0.08 * FLEX_AXIS), to_local(c + 0.08 * FLEX_AXIS)
    return Implant("post", "root", [(a, b, 0.015)]), c


@pytest.mark.parametrize("collide", [False, True])
def test_skin_cannot_pass_through_an_implant(collide):

    from splatchar.flesh.implants import capped_cylinder_np

    ch = _sheet_arm()
    imp, _ = _post_in_the_way(ch)
    sol = FleshSolver()
    sol.build(ch, "cpu", sheet=ch.sheet, implants=[imp])
    if not collide:
        sol.implant_collide = False
    w = sol.implants[0].world_cylinders(ch.skeleton.bind[0])[0]
    deepest = 0.0
    for f in range(24):
        sol.set_pose(pose_at(ch, f / 24, 110.0, 0.0, 0.5))
        sol.step_frame()
        free = sol.inv_mass.numpy() > 0
        deepest = min(deepest, capped_cylinder_np(sol.points()[free], w[:3], w[3:6], w[6]).min())
    if collide:
        assert deepest > -0.001  # skin stops at the post (gap 0.5 mm, a little give per substep)
    else:
        assert deepest < -0.01  # without it the forearm skin goes straight through


def test_neck_plug_holds_its_rim_on_the_full_body():
    """The field-modeling thread's neck plug on the full body: its rim and the skin under
    it move rigidly with the neck, and no other skin ends up inside it."""
    import math
    from pathlib import Path

    from splatchar.bench import skin_triangles
    from splatchar.flesh.implants import Implant, capped_cylinder_np
    from splatchar.full_body import zanatomy_body
    from splatchar.sheet import seed_sheet
    from splatchar.skinning import axis_angle, rotate_about_joint, world_transforms
    from splatchar.surfels import triangle_areas

    imp = Implant.load(Path(__file__).parent / "data" / "neck_plug_implant.json")
    ch = zanatomy_body()
    b = ch.body
    tris = skin_triangles(ch)
    sp = math.sqrt(triangle_areas(b.points, tris).sum() / 8000)
    sheet = seed_sheet(b.points, tris, sp, b.joint_indices, b.joint_weights)
    sol = FleshSolver(FleshSettings.preset("background"))
    sol.build(ch, "cpu", sheet=sheet, implants=[imp])
    sk = ch.skeleton
    j = sk.index("c_neck")
    held = sol.inv_mass.numpy() == 0
    assert held.sum() >= 3
    local = (sol.rest_points[held] - sk.bind[j][:3, 3]) @ sk.bind[j][:3, :3]
    for f in range(12):
        u = min(f / 8, 1.0)
        rot = {"c_neck": axis_angle([0, 0, 1], math.radians(-35) * u) @ axis_angle([1, 0, 0], math.radians(-30) * u)}
        W = world_transforms(sk, rotate_about_joint(sk, rot))
        sol.set_pose(W)
        sol.step_frame()
    x = sol.points()
    assert np.abs(x[held] - (local @ W[j][:3, :3].T + W[j][:3, 3])).max() < 1e-4
    cyl = sol.implants[0].world_cylinders(W[j])
    d = np.min([capped_cylinder_np(x[~held], c[:3], c[3:6], c[6]) for c in cyl], axis=0)
    assert d.min() > -0.001

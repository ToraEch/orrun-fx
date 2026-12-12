# SPDX-License-Identifier: GPL-3.0-or-later
"""Anatomy core: distance-field muscles, skin bulge and the anatomy validator."""

import copy

import numpy as np
import pytest

from splatchar import commands
from splatchar.anatomy_rules import check_character, crossed_joints, moment_arm
from splatchar.arm import anatomy_arm, limbed_creature
from splatchar.muscles import MuscleField, deform_skin, pose_world, round_cone_sdf, smin
from splatchar.package import publish, read_character
from splatchar.stub import stub_arm


@pytest.fixture(scope="module")
def arm():
    return anatomy_arm(splats=False)


def errors(ch):
    return {i.code for i in check_character(ch) if i.severity == "error"}


def flexed(ch, deg=130.0, active=True):
    act = {"biceps_brachii.L": 1.0, "brachialis.L": 1.0} if active else None
    return pose_world(ch, {"lowerarm01.L": {"flexion": deg}}), act


# ---------------------------------------------------------------- the field
def test_round_cone_is_exact_for_capsules_and_spheres():
    p = np.array([[0.0, 0.3, 0.5], [0.0, 0.0, 2.0], [0.1, 0.0, 0.5]])
    a, b = np.zeros(3), np.array([0.0, 0.0, 1.0])
    d = round_cone_sdf(p, a, b, 0.2, 0.2)
    assert np.allclose(d, [0.1, 0.8, -0.1])
    d = round_cone_sdf(p, a, a, 0.5, 0.1)  # degenerate: a sphere
    assert np.allclose(d, np.linalg.norm(p, axis=1) - 0.5)


def test_smooth_union_blends_and_bounds():
    d1, d2 = np.array([0.0, 0.1, -0.1]), np.array([0.0, 0.5, 0.2])
    u = smin(d1, d2, 0.05)
    assert (u <= np.minimum(d1, d2) + 1e-12).all()
    assert u[0] == pytest.approx(-0.0125)  # equal distances blend by k/4
    assert np.allclose(u[1:], np.minimum(d1, d2)[1:])  # far apart: plain min


def test_primitives_reproduce_the_field(arm):
    f = MuscleField(arm).at_pose()
    prim = f.primitives()
    assert len(prim["a"]) == len(prim["owner"]) == len(f.k)
    pts = np.random.default_rng(1).uniform([0.0, -0.15, 1.0], [0.6, 0.15, 1.55], (500, 3))
    d = np.full(len(pts), np.inf)
    for r in range(len(prim["ra"])):
        di = round_cone_sdf(pts, prim["a"][r], prim["b"][r], prim["ra"][r], prim["rb"][r])
        d = di if r == 0 else smin(d, di, prim["k"][r])
    assert np.allclose(d, f.sdf(pts))


def test_contraction_keeps_volume_and_bulges(arm):
    field = MuscleField(arm)
    world, act = flexed(arm)
    st = field.at_pose(world, act).muscles
    for name, s in st.items():
        assert s.volume == pytest.approx(field.rest_volume[name], rel=1e-6)
    assert st["biceps_brachii.L"].belly_ratio < 0.8
    assert st["biceps_brachii.L"].radius_scale > 1.25  # shorter and active: the belly rounds out
    assert st["triceps_brachii.L"].radius_scale < 1.0  # stretched over the elbow: thinner
    passive = field.at_pose(world).muscles["biceps_brachii.L"].radius_scale
    assert st["biceps_brachii.L"].radius_scale > passive  # activation alone adds bulge


def test_skin_bulges_over_the_biceps_and_rests_unchanged(arm):
    field = MuscleField(arm)
    _, off = deform_skin(arm, arm.skeleton.bind, None, field)
    assert np.abs(off).max() == 0.0
    world, act = flexed(arm)
    posed, off = deform_skin(arm, world, act, field)
    from splatchar.arm import ARM_DIR, FRONT, SHOULDER

    t = (arm.body.points - SHOULDER) @ ARM_DIR
    front = arm.body.points @ FRONT
    upper_front = (t > 0.1) & (t < 0.22) & (front > 0.03)
    assert off[upper_front].max() > 0.003  # visible bulge on the front of the upper arm
    assert off.max() < 0.03  # nothing explodes
    assert np.isfinite(posed).all()


# ---------------------------------------------------------------- reference bodies pass
def test_stand_in_arm_is_anatomically_valid(arm):
    assert errors(arm) == set()


def test_stub_arm_has_no_anatomy_errors():
    assert errors(stub_arm()) == set()


def test_four_armed_creature_is_plausibly_built():
    ch = limbed_creature(2)
    assert len(ch.muscles) == 56
    assert errors(ch) == set()


def test_actions_are_measured_not_labelled(arm):
    biceps = next(m for m in arm.muscles if m.name == "biceps_brachii.L")
    assert crossed_joints(arm.skeleton, "clavicle.L", "lowerarm01.L") == ["lowerarm01.L", "upperarm01.L"]
    assert moment_arm(arm, biceps, "lowerarm01.L", "flexion") > 0.01
    assert moment_arm(arm, biceps, "lowerarm01.L", "pronation") < 0  # biceps supinates


# ---------------------------------------------------------------- broken bodies are rejected
def broken(arm, fn):
    ch = copy.deepcopy(arm)
    fn(ch)
    return errors(ch)


def muscle(ch, name):
    return next(m for m in ch.muscles if m.name == name)


def test_rejects_joint_with_no_antagonist(arm):
    assert "dof_unactuated" in broken(arm, lambda ch: ch.muscles.remove(muscle(ch, "triceps_brachii.L")))


def test_rejects_biceps_behind_the_elbow(arm):
    def flip(ch):
        m = muscle(ch, "biceps_brachii.L")
        m.via = [(j, (o[0], -o[1], o[2])) for j, o in m.via]  # bellies now run behind the humerus
        m.insertion_offset = (m.insertion_offset[0], 0.03, m.insertion_offset[2] - 0.05)

    assert "muscle_action_mismatch" in broken(arm, flip)


def test_rejects_superhuman_elbow(arm):
    def bend(ch):
        ch.joint_spec("lowerarm01.L").dofs[0].max_deg = 220.0

    assert "joint_limit_beyond_human" in broken(arm, bend)


def test_creature_may_bend_further_than_a_human(arm):
    def bend(ch):
        ch.body_plan = "creature"
        ch.joint_spec("lowerarm01.L").dofs[0].max_deg = 170.0

    assert "joint_limit_beyond_human" not in broken(arm, bend)


def test_rejects_muscle_bigger_than_the_arm(arm):
    def bloat(ch):
        m = muscle(ch, "brachioradialis.L")
        m.radii = m.radii * 4

    assert "muscle_outside_skin" in broken(arm, bloat)


def test_rejects_floating_attachment(arm):
    def float_off(ch):
        m = muscle(ch, "brachialis.L")
        m.origin_offset = (m.origin_offset[0], m.origin_offset[1] - 0.12, m.origin_offset[2])

    assert "muscle_unanchored" in broken(arm, float_off)


def test_rejects_giant_forearm(arm):
    def stretch(ch):
        i = ch.skeleton.index("wrist.L")
        e = ch.skeleton.bind[ch.skeleton.index("lowerarm01.L"), :3, 3]
        ch.skeleton.bind[i, :3, 3] = e + 2.6 * (ch.skeleton.bind[i, :3, 3] - e)

    assert "segment_proportion" in broken(arm, stretch)


def test_rejects_muscle_spanning_nothing(arm):
    def same(ch):
        m = muscle(ch, "brachialis.L")
        m.insertion_joint = "upperarm01.L"
        m.via = []

    assert "muscle_crosses_nothing" in broken(arm, same)


def test_rejects_muscle_through_bone(arm):
    def skewer(ch):
        m = muscle(ch, "brachialis.L")
        m.origin_offset = tuple(np.array(m.origin_offset) * [1, 0, 1])  # onto the humerus axis
        m.via = [(j, tuple(np.array(o) * [1, 0, 1])) for j, o in m.via]

    assert "muscle_through_bone" in broken(arm, skewer)


def test_rejects_tendon_too_long_to_reach(arm):
    def tendon(ch):
        muscle(ch, "triceps_brachii.L").tendon_fraction = 0.9

    assert "muscle_overstretch" in broken(arm, tendon)


def test_rejects_alien_limb_without_muscles():
    ch = limbed_creature(2)
    ch.muscles = [m for m in ch.muscles if not m.name.endswith("_2.R")]
    issues = [i for i in check_character(ch) if i.code == "dof_unactuated"]
    assert issues and all(i.path.endswith("_2.R") for i in issues)


def test_rejects_inside_out_skin(arm):
    def flip(ch):
        idx, at, out = ch.body.face_indices, 0, []
        for c in ch.body.face_counts:
            out.extend(idx[at : at + c][::-1])
            at += c
        ch.body.face_indices = np.array(out)

    assert "skin_inside_out" in broken(arm, flip)


# ---------------------------------------------------------------- files and commands
def test_anatomy_round_trips_through_the_package(arm, tmp_path):
    pub = publish(arm, tmp_path)
    back = read_character(pub.path)
    assert back.body_plan == "human"
    assert [m.name for m in back.muscles] == [m.name for m in arm.muscles]
    for a, b in zip(arm.muscles, back.muscles, strict=True):
        assert np.allclose(a.radii, b.radii, atol=1e-7)
        assert a.tendon_fraction == pytest.approx(b.tendon_fraction)
        assert [j for j, _ in a.via] == [j for j, _ in b.via]
        assert np.allclose([o for _, o in a.via] or 0, [o for _, o in b.via] or 0, atol=1e-6)
    for a, b in zip(arm.joint_specs, back.joint_specs, strict=True):
        assert (a.joint, a.role, [d.name for d in a.dofs]) == (b.joint, b.role, [d.name for d in b.dofs])
        assert np.allclose([d.axis for d in a.dofs] or 0, [d.axis for d in b.dofs] or 0, atol=1e-6)
    assert errors(back) == set()


def test_validate_runs_the_anatomy_rules(tmp_path):
    r = commands.run("create_anatomy_character", out_dir=str(tmp_path))
    assert r["anatomy"]["ok"]
    v = commands.run("validate", path=r["path"])
    assert v["ok"]
    r2 = commands.run("remove_muscle", path=r["path"], name="triceps_brachii.L")
    assert r2["version"].endswith("_v002") and r2["breaking"]
    v2 = commands.run("validate", path=r2["path"])
    assert not v2["ok"] and "dof_unactuated" in {i["code"] for i in v2["issues"]}


def test_agent_can_add_a_muscle_and_read_its_action(tmp_path):
    r = commands.run("create_anatomy_character", out_dir=str(tmp_path))
    # anconeus: lateral epicondyle to the olecranon, a small elbow extensor
    added = commands.run(
        "add_muscle",
        path=r["path"],
        name="anconeus.L",
        origin_joint="upperarm01.L",
        insertion_joint="lowerarm01.L",
        origin_offset="[0.21, 0.012, -0.19]",
        insertion_offset="[0.02, 0.012, -0.01]",
        peak_radius=0.005,
    )
    assert added["version"].endswith("_v002")
    arms = commands.run("moment_arms", path=added["path"], joint="lowerarm01.L", dof="flexion")
    assert "anconeus.L" in arms["moment_arms_mm"]
    rep = commands.run("muscle_report", path=added["path"], pose='{"lowerarm01.L": {"flexion": 90}}')
    assert rep["muscles"]["biceps_brachii.L"]["belly_ratio"] < 1


def test_render_writes_a_png(tmp_path):
    r = commands.run("create_anatomy_character", out_dir=str(tmp_path))
    out = commands.run(
        "render_anatomy",
        path=r["path"],
        out_png=str(tmp_path / "a.png"),
        poses='[{}, {"angles": {"lowerarm01.L": {"flexion": 90}}}]',
        size=96,
    )
    data = open(out["png"], "rb").read()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"

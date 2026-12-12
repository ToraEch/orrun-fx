# SPDX-License-Identifier: GPL-3.0-or-later
"""Dressing an outfit on a real character's mesh (cloth/fit.mesh_frame, outfit.character)."""

import math
import os
from dataclasses import replace

import numpy as np
import pytest
from figures import figure, tube

from orrunfx.cloth.fit import in_hull, mesh_frame, sections, trace_limb
from orrunfx.cloth.outfit import Outfit, OutfitError, dress
from orrunfx.cloth.pattern import build_garment, spine_points
from orrunfx.scene.scene import MeshCollider, Scene
from orrunfx.solvers import cloth_zozo as Z

HAVE_ZOZO = Z.available()[0] if os.environ.get("ORRUNFX_ZOZO_ROOT") else False
needs_zozo = pytest.mark.skipif(not HAVE_ZOZO, reason="ZOZO contact solver not installed (set ORRUNFX_ZOZO_ROOT)")


@pytest.fixture(scope="module")
def body():
    return figure(stance=0.06)


def on_figure(pieces, body, resolution=0.04) -> Scene:
    p, t = body
    s = Scene()
    s.add(MeshCollider("hero", points=[tuple(map(float, x)) for x in p], triangles=[tuple(map(int, x)) for x in t]))
    dress(s, Outfit.from_dict({"name": "m", "character": "hero", "resolution": resolution, "pieces": pieces}))
    return s


def inside_body(x: np.ndarray, body, step=0.01) -> int:
    """How many points lie inside the figure: inside a loop of the cut through the mesh at their height."""
    p, t = body
    n = 0
    for z in np.unique(np.round(x[:, 2] / step) * step):
        sel = np.abs(x[:, 2] - z) <= step / 2
        for lp in sections(p, t, float(z)):
            if len(lp) >= 3:
                n += int(in_hull(lp, x[sel, :2]).sum())  # (the figure is made of tubes: its cuts are convex)
    return n


def test_the_anchors_sit_inside_the_body(body):
    p, t = body
    f, m = mesh_frame(p, t)
    assert m["chest"] == pytest.approx(0.92, rel=0.03)
    assert f.z_crotch == pytest.approx(0.47 * 1.7, abs=0.02)
    built = [part for part in f.parts if part[0] not in f.layout_only]
    assert sorted(part[0] for part in built) == ["neck", "pelvis", "torso", "waist"]
    for name, c, he, _ in built:
        for z in (c[2] - he[2], c[2] + he[2]):
            corners = [(c[0] + sx * he[0], c[1] + sy * he[1]) for sx in (-1, 1) for sy in (-1, 1)]
            assert any(in_hull(lp, corners).all() for lp in sections(p, t, z) if len(lp) >= 3), name


def test_the_legs_are_followed_down_to_the_feet(body):
    p, t = body
    f, _ = mesh_frame(p, t)
    low, high = f.leg_at(0.1), f.leg_at(0.7)
    assert low[0] > high[0] + 0.04  # the feet stand wider than the hips
    assert low[0] == pytest.approx(0.09 + 0.06 * (1 - 0.1 / (0.49 * 1.7)), abs=0.01)


@pytest.mark.parametrize(
    "pieces",
    [
        [{"kind": "top", "sleeves": "none", "length": "hip"}],
        [{"kind": "top", "sleeves": "short", "length": "hip"}],
        [{"kind": "top", "sleeves": "long", "length": "hip"}],
        [{"kind": "skirt", "length": "knee"}],
        [{"kind": "pants", "length": "ankle"}],
        [{"kind": "top", "sleeves": "short"}, {"kind": "pants"}, {"kind": "belt"}],
    ],
    ids=["sleeveless", "short-sleeves", "long-sleeves", "skirt", "trousers", "belted"],
)
def test_garments_start_clear_of_the_body(pieces, body):
    s = on_figure(pieces, body)
    assert {b.name for b in s.animated_boxes} == {"m_torso", "m_waist", "m_pelvis", "m_neck"}
    for g in s.garments:
        gm = build_garment(g.panels, g.seams, g.resolution)
        assert inside_body(gm.positions, body) == 0, g.name


def test_the_waistband_slides_onto_the_body_itself(body):
    s = on_figure([{"kind": "skirt"}], body)
    targets = np.array([a.slide_to for a in s.attachments if a.slide_to is not None])
    waist = next(b for b in s.animated_boxes if b.name == "m_waist")
    r = np.hypot(targets[:, 0], targets[:, 1])
    # on the body's own waist (girth 0.74 m, so about 0.12 m out), not on the small anchor box inside it
    assert r.min() > max(waist.half_extents[:2]) + 0.03
    assert 2 * np.pi * np.median(r) == pytest.approx(0.74 + 2 * np.pi * 0.012, rel=0.12)


def bent_arm(bend_deg=50.0):
    """An upper arm hanging 40 degrees out and a forearm turned forward at the elbow, as one mesh."""
    a = np.array([0.0, 0.0, 1.4])
    d1 = np.array([math.cos(math.radians(50)), 0.0, -math.sin(math.radians(50))])
    e = a + 0.30 * d1
    b = math.radians(bend_deg)
    d2 = math.cos(b) * d1 + math.sin(b) * np.array([0.0, -1.0, 0.0])
    p1, t1 = tube(a, e + 0.02 * d1, lambda t: (0.045, 0.045))
    p2, t2 = tube(e - 0.02 * d2, e + 0.27 * d2, lambda t: (0.04 - 0.012 * t, 0.04 - 0.012 * t))
    return np.concatenate([p1, p2]), np.concatenate([t1, t2 + len(p1)]), a, d1, e, d2


def test_a_limb_is_followed_round_its_elbow():
    p, t, a, d1, e, d2 = bent_arm()
    rows = trace_limb(p, t, a + 0.1 * d1, d1)
    c = np.array([r[0] for r in rows])
    assert len(rows) > 40  # down the upper arm and on along the forearm
    upper = c[np.linalg.norm(c - a, axis=1) < 0.22]
    assert np.abs(np.cross(upper - a, d1)).max() < 0.004  # on the upper arm's axis
    fore = c[(c - e) @ d2 > 0.08]
    assert len(fore) > 10 and np.linalg.norm(np.cross(fore - e, d2), axis=1).max() < 0.006  # and the forearm's
    assert rows[5][1] == pytest.approx(0.045, abs=0.004) and rows[5][2] == pytest.approx(2 * math.pi * 0.045, rel=0.03)
    assert rows[-1][1] < 0.036  # the forearm thins towards the wrist


def test_a_panel_goes_round_a_bent_tube_without_crossing_itself():
    # a tube 5 cm in radius that turns 60 degrees: rows stay 5 cm from the (rounded) line and in order
    spine = [(0.0, 0.0, 0.0, 0.0), (0.3, 0.0, 0.0, 0.3), (0.6, 0.26, 0.0, 0.45)]
    u, v = np.meshgrid(np.linspace(-0.14, 0.14, 15), np.linspace(0.0, 0.6, 61))
    uv = np.column_stack([u.ravel(), v.ravel()])
    x = spine_points(uv, spine, 0.05, (0.0, 0.0, 0.0)).reshape(61, 15, 3)
    straight = x[:20]  # well below the bend: a plain cylinder about the z axis
    assert np.allclose(np.hypot(straight[..., 0], straight[..., 1]), 0.05, atol=1e-3)
    assert np.allclose(straight[..., 2], v.reshape(61, 15)[:20], atol=2e-3)
    step = np.linalg.norm(np.diff(x, axis=0), axis=2)  # rows never bunch up or cross inside the bend
    assert step.min() > 0.2 * 0.01 and step.max() < 2.0 * 0.01
    across = np.linalg.norm(np.diff(x, axis=1), axis=2)
    assert np.allclose(across, 0.02, rtol=0.03)  # laid by arc length: no stretch round the tube
    with pytest.raises(ValueError, match="spine"):
        spine_points(uv, spine[:1], 0.05, (0, 0, 0))


def test_sleeves_follow_the_arm(body):
    p, t = body
    f, _ = mesh_frame(p, t)
    path = f.arm_path("l")
    assert path is not None and path[0, 0] == 0.0 and np.all(np.diff(path[:, 0]) > 0)
    assert f.arm_len == pytest.approx(path[-1, 0], abs=0.03)  # a tube has no hand: its end is the wrist
    assert 8 * f.arm_r == pytest.approx(2 * math.pi * 0.035, rel=0.05)  # the arm's own girth
    s = on_figure([{"kind": "top", "sleeves": "long"}], body)
    sleeve = next(pn for pn in s.garments[0].panels if pn.name == "sleeve_l")
    assert sleeve.spine and Scene.from_dict(s.to_dict()).garments[0].panels[-2].spine  # kept through save and load


def test_bad_characters_are_refused():
    with pytest.raises(OutfitError, match="no mesh body"):
        s = Scene()
        dress(s, Outfit.from_dict({"name": "m", "character": "nobody", "pieces": [{"kind": "skirt"}]}))


def test_zero_area_collider_triangles_are_dropped():
    pts = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (2, 0, 0)]
    _, _, tris, _ = Z.body_frames(MeshCollider("m", points=pts, triangles=[(0, 1, 2), (0, 1, 3)]))
    assert tris.tolist() == [[0, 1, 2]]
    with pytest.raises(ValueError, match="no triangle"):
        Z.body_frames(MeshCollider("m", points=pts, triangles=[(0, 1, 3)]))


@needs_zozo
@pytest.mark.zozo
def test_an_outfit_sews_shut_on_a_character():
    from orrunfx.core.simulation import Simulation

    body = figure(stance=0.06)
    s = on_figure([{"kind": "top", "sleeves": "none", "length": "hip"}, {"kind": "skirt", "length": "knee"}], body)
    s.settings.cloth_backend = "zozo"
    sim = Simulation(s)
    try:
        sim.step(30)
        c = sim.solvers["cloth"]
        for g in s.garments:
            assert c.seam_gap(g.name) < 0.02, g.name  # as on the mannequin (tests/cloth/test_outfit_zozo.py)
            assert inside_body(c.positions(g.name), body, step=0.002) <= 2, g.name
    finally:
        sim.close()


def test_an_animated_character_holds_its_first_pose_while_the_outfit_is_sewn(body):
    from orrunfx.cloth.outfit import follow_body

    p, t = body
    s = on_figure([{"kind": "skirt"}], body)
    boxes = [b for b in s.animated_boxes if b.name.startswith("m_")]
    mc = s.mesh_colliders[0]
    # the figure walks 10 cm along x and turns 20 degrees about z over one second
    times = np.linspace(0.0, 1.0, 5)
    frames = []
    for k in times:
        a = math.radians(20 * k)
        rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
        frames.append(p @ rz.T + (0.1 * k, 0.0, 0.0))
    frames = np.array(frames)
    follow_body(boxes, mc, times, frames, hold=1.2)
    assert mc.hold == 1.2
    tz, fz, _, _ = Z.body_frames(replace(mc, points=[tuple(x) for x in frames[0]]))
    assert len(tz) == 1  # an inline body is still: hold only delays a moving one
    for b in boxes:
        k = b.keys
        assert [x.time for x in k] == pytest.approx([0.0, *(1.2 + times)])
        assert k[1].position == pytest.approx(k[0].position, abs=1e-6)  # still at the start of the shot
        c0 = np.array(k[0].position)
        a = math.radians(20)
        rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
        assert k[-1].position == pytest.approx(rz @ c0 + (0.1, 0, 0), abs=2e-3)  # carried with the body
        assert k[-1].rotation[2] == pytest.approx(20.0, abs=0.5)


def test_a_moving_body_is_held_and_the_floor_sits_under_its_feet():
    pts = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    mc = MeshCollider("m", points=pts, triangles=[(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)], hold=0.5)
    with pytest.raises(ValueError, match="hold"):
        Z.body_frames(replace(mc, hold=-1.0))
    solver = Z.ZozoClothSolver.__new__(Z.ZozoClothSolver)
    frames = np.array(pts, float)[None].repeat(3, axis=0) + np.array([0, 0, -0.002])[None, None]
    solver.bodies = {"m": (np.array([0.0, 0.5, 1.0]), frames, None, 0.5)}
    assert solver._floor_drop(0.0) == pytest.approx(0.007)  # 5 mm under the lowest foot
    solver.bodies = {"m": (np.array([0.0]), frames[:1], None, 0.5)}
    assert solver._floor_drop(0.0) == 0.0  # a still body stands on the floor itself


def test_the_floor_sits_under_keyed_debris_that_lands_on_it():
    from orrunfx.scene.scene import AnimatedBox, Keyframe

    solver = Z.ZozoClothSolver.__new__(Z.ZozoClothSolver)
    solver.bodies = {}
    falling = AnimatedBox("plate", (0.2, 0.2, 0.02), [Keyframe(0.0, (0, 0, 1.0)), Keyframe(1.0, (0, 0, 0.017))])
    solver.colliders = {"plate": falling}
    assert solver._floor_drop(0.0) == pytest.approx(0.008, abs=1e-6)  # it ends 3 mm into the ground
    solver.colliders = {"plate": AnimatedBox("plate", (0.2, 0.2, 0.02), [Keyframe(0.0, (0, 0, 0.5))])}
    assert solver._floor_drop(0.0) == 0.0  # still boxes are not driven along the floor

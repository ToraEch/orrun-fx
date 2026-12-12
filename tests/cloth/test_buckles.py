# SPDX-License-Identifier: GPL-3.0-or-later
"""Buckle frames and straps threaded through them: shapes and laying everywhere, sliding where ZOZO is installed."""

import json

import numpy as np
import pytest

from orrunfx.cloth import hardware as H
from orrunfx.cloth.pattern import lay_strap, strap_length, strip_mesh
from orrunfx.core.commands import CommandError, Engine
from orrunfx.core.simulation import Simulation
from orrunfx.scene.scene import AnimatedBox, Attachment, Hardware, Keyframe, Scene, Strap
from orrunfx.solvers import cloth_zozo as Z

HAVE_ZOZO = Z.available()[0]
needs_zozo = pytest.mark.skipif(not HAVE_ZOZO, reason="ZOZO contact solver not installed (set ORRUNFX_ZOZO_ROOT)")


def frame(**kw):
    args = dict(shape="frame", bar=0.005, fixed=True)
    args.update(kw)
    return Hardware("buckle", (0, 0, 1.0), (0.022, 0.01, 0.003), **args)


def closed_volume(v, f):
    """Volume enclosed by a triangle surface, and whether every edge is shared by exactly two faces."""
    edges = {}
    for tri in f:
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            edges[(a, b)] = edges.get((a, b), 0) + 1
    closed = all(edges.get((b, a), 0) == 1 and n == 1 for (a, b), n in edges.items())
    vol = sum(np.dot(v[a], np.cross(v[b], v[c])) for a, b, c in f) / 6.0
    return vol, closed


# -- shapes (run everywhere) ----------------------------------------------------------------------
@pytest.mark.parametrize("slots", [1, 2])
def test_frame_mesh_is_a_closed_solid_with_the_frames_volume(slots):
    h = frame(slots=slots)
    v, f, t = Z.hardware_mesh(h)
    vol, closed = closed_volume(v, f)
    assert closed
    assert vol == pytest.approx(H.volume(h), rel=1e-9)
    tet_vol = sum(abs(np.linalg.det(np.stack([v[a] - v[d], v[b] - v[d], v[c] - v[d]]))) / 6 for a, b, c, d in t)
    assert tet_vol == pytest.approx(H.volume(h), rel=1e-9)


@pytest.mark.parametrize("slots", [1, 2])
def test_frame_leaves_its_slots_open(slots):
    h = frame(slots=slots)
    v, f, _ = Z.hardware_mesh(h)
    boxes = H.hardware_boxes(h)
    for (x0, x1), (y0, y1) in H.opening(h):
        c = np.array([(x0 + x1) / 2, (y0 + y1) / 2, 0.0])
        # the slot's centre is outside every bar, and no mesh vertex sits inside the slot
        assert all(np.any(np.abs(c - np.array(bc)) > np.array(he)) for bc, he in boxes)
        inside = (v[:, 0] > x0 + 1e-9) & (v[:, 0] < x1 - 1e-9) & (v[:, 1] > y0 + 1e-9) & (v[:, 1] < y1 - 1e-9)
        assert not inside.any()
    assert len(H.opening(h)) == slots


def test_box_hardware_is_one_box_with_its_own_volume():
    h = Hardware("weight", (0, 0, 0), (0.02, 0.03, 0.01))
    assert H.hardware_boxes(h) == [((0.0, 0.0, 0.0), (0.02, 0.03, 0.01))]
    assert H.volume(h) == pytest.approx(8 * 0.02 * 0.03 * 0.01)


@pytest.mark.parametrize(
    "kw, words",
    [
        (dict(shape="ring"), "unknown shape"),
        (dict(slots=3), "one or two slots"),
        (dict(bar=0.03), "no opening"),
        (dict(bar=0.0), "no opening"),
        (dict(slots=2, bar=0.007), "no opening"),
    ],
)
def test_bad_frames_are_refused(kw, words):
    with pytest.raises(ValueError, match=words):
        H.check(frame(**kw))


def test_engine_reports_a_bad_frame_as_a_command_error():
    e = Engine()
    with pytest.raises(CommandError, match="no opening"):
        e.create_object("hardware", "buckle", position=[0, 0, 1], half_extents=[0.02, 0.01, 0.003], shape="frame", bar=0.05)
    e.create_object("hardware", "buckle", position=[0, 0, 1], half_extents=[0.02, 0.01, 0.003], shape="frame", bar=0.004)
    assert e.scene.find("buckle").shape == "frame"


# -- laying a strap through a path ---------------------------------------------------------------
PATH = ((0, -0.05, 0.95), (0, -0.05, 0.80), (0, 0.05, 0.80), (0, 0.05, 0.95), (0, 0, 0.985), (0, 0, 1.03))


def test_a_straight_strap_lays_as_before():
    s = Strap("s", (0, 0, 0), (0.3, 0, 0), width=0.02, resolution=0.01)
    m = strip_mesh(s.width, strap_length(s), s.resolution)
    pos = lay_strap(s, m.uv)
    assert np.allclose(pos[:, 0], m.uv[:, 1]) and np.allclose(pos[:, 1], -m.uv[:, 0]) and np.allclose(pos[:, 2], 0)


def test_a_strap_laid_through_a_path_follows_it_unstretched():
    s = Strap("s", (0, -0.02, 1.0), (0, 0, 1.15), width=0.025, across=(1, 0, 0), resolution=0.01, path=PATH)
    pts = np.array([s.start, *PATH, s.end])
    assert strap_length(s) == pytest.approx(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
    m = strip_mesh(s.width, strap_length(s), s.resolution)
    pos = lay_strap(s, m.uv)
    # the width faces x everywhere, and the centre line runs through every path point
    assert np.allclose(pos[:, 0], m.uv[:, 0])
    assert np.allclose(pos[m.edges[0]][:, 1:], [s.start[1:]] * len(m.edges[0]))
    assert np.allclose(pos[m.edges[2]][:, 1:], [s.end[1:]] * len(m.edges[2]))
    # no mesh edge is stretched or compressed by more than the corners' chord shortening
    for tri in m.triangles:
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2])):
            rest = np.linalg.norm(m.uv[a] - m.uv[b])
            assert np.linalg.norm(pos[a] - pos[b]) <= rest + 1e-9


def test_a_bad_path_is_refused():
    with pytest.raises(ValueError, match="coincide"):
        lay_strap(Strap("s", (0, 0, 0), (0, 0, 1), path=((0, 0, 0),)), np.zeros((1, 2)))
    with pytest.raises(ValueError, match="along the strap"):
        lay_strap(Strap("s", (0, 0, 0), (0, 0, 1), across=(0, 0, 1)), np.zeros((1, 2)))


def test_frames_and_paths_survive_save_and_load():
    s = Scene()
    s.hardware.append(frame(slots=2))
    s.straps.append(Strap("s", (0, -0.02, 1.0), (0, 0, 1.15), across=(1, 0, 0), path=PATH))
    back = Scene.from_dict(json.loads(json.dumps(s.to_dict())))
    assert back.hardware == s.hardware and back.straps == s.straps


def test_vbd_builds_a_frame_from_its_bars():
    pytest.importorskip("newton")
    s = Scene()
    s.settings.cloth_backend = "vbd"
    s.hardware.append(frame(fixed=False))
    s.straps.append(Strap("s", (0, 0, 1.2), (0, 0, 0.8), width=0.025, across=(1, 0, 0)))
    sim = Simulation(s)
    try:
        c = sim.solvers["cloth"]
        steel = 7850.0
        assert c.hardware_mass("buckle") == pytest.approx(steel * H.volume(frame()), rel=1e-3)
    finally:
        sim.close()


def test_vbd_holds_fixed_hardware_still():
    pytest.importorskip("newton")
    s = Scene()
    s.settings.cloth_backend = "vbd"
    s.hardware.append(frame())
    s.hardware.append(Hardware("weight", (0.2, 0, 1.0), (0.01, 0.01, 0.01)))
    sim = Simulation(s)
    try:
        c = sim.solvers["cloth"]
        for _ in range(6):
            sim.step(1)
        assert np.allclose(c.hardware_transform("buckle")[:3], (0, 0, 1.0), atol=1e-6)
        assert c.hardware_transform("weight")[2] < 0.99  # a free piece beside it falls
    finally:
        sim.close()


# -- sliding through a buckle (ZOZO) -------------------------------------------------------------
def pulled_strap(side: float = 0.0) -> Scene:
    """A strap through a fixed buckle frame: a hand pulls its top end up 10 cm, a weight hangs on the bottom."""
    s = Scene()
    s.settings.cloth_backend = "zozo"
    s.hardware.append(frame())
    s.straps.append(Strap("strap", (0, 0, 1.24), (0, 0, 0.815), width=0.025, across=(1, 0, 0), resolution=0.01))
    s.hardware.append(Hardware("weight", (0, 0, 0.79), (0.02, 0.02, 0.01)))
    keys = [Keyframe(0.0, (0, 0, 1.27)), Keyframe(0.5, (0, 0, 1.27)), Keyframe(1.5, (0, side, 1.37))]
    s.animated_boxes.append(AnimatedBox("hand", (0.02, 0.02, 0.02), keys))
    s.attachments += [Attachment("strap", "start", "hand"), Attachment("strap", "end", "weight")]
    s.coupling.append({"source": "anim", "target": "cloth", "mode": "one_way"})
    return s


def run(scene: Scene, seconds: float):
    sim = Simulation(scene)
    try:
        c = sim.solvers["cloth"]
        for _ in range(int(seconds * 24)):
            sim.step(1)
        return {n: c.hardware_transform(n)[:3].copy() for n in c.hardware_names()}, c.positions("strap").copy()
    finally:
        sim.close()


def threaded(p: np.ndarray, h: Hardware, reach: float = 1.0) -> np.ndarray:
    """Strap vertices at the buckle's height (and within ``reach`` of it): they must all lie inside its slot."""
    near = (np.abs(p[:, 2] - h.position[2]) < h.half_extents[2] + 0.001) & (np.abs(p[:, 1] - h.position[1]) < reach)
    band = p[near]
    assert len(band), "no part of the strap is at the buckle"
    (x0, x1), (y0, y1) = H.opening(h)[0]
    assert (band[:, 0] > x0).all() and (band[:, 0] < x1).all()
    assert (band[:, 1] > y0).all() and (band[:, 1] < y1).all()
    return band


@needs_zozo
@pytest.mark.zozo
@pytest.mark.parametrize("side", [0.0, 0.12])
def test_a_strap_slides_through_a_fixed_buckle_when_pulled(side):
    s = pulled_strap(side)
    hw, p = run(s, 2.0)
    assert np.allclose(hw["buckle"], (0, 0, 1.0), atol=1e-6)  # the buckle stays put
    assert hw["weight"][2] > 0.79 + 0.08  # the pull came through the buckle to the weight
    threaded(p, s.hardware[0])


def cinch(pull: float) -> Scene:
    """A strap loop around a post, threaded back up through a fixed buckle; a hand pulls the tail."""
    s = Scene()
    s.settings.cloth_backend = "zozo"
    s.hardware.append(frame())
    s.straps.append(Strap("strap", (0, -0.02, 1.0), (0, 0, 1.15), width=0.025, across=(1, 0, 0), path=PATH))
    s.animated_boxes.append(AnimatedBox("post", (0.03, 0.03, 0.03), [Keyframe(0.0, (0, 0, 0.87))]))
    keys = [Keyframe(0.0, (0, 0, 1.165)), Keyframe(0.3, (0, 0, 1.165)), Keyframe(1.3, (0, 0, 1.165 + pull))]
    s.animated_boxes.append(AnimatedBox("hand", (0.01, 0.01, 0.01), keys))
    s.attachments += [Attachment("strap", "start", "world"), Attachment("strap", "end", "hand")]
    s.coupling.append({"source": "anim", "target": "cloth", "mode": "one_way"})
    return s


@needs_zozo
@pytest.mark.zozo
def test_pulling_the_tail_cinches_a_loop_around_a_post():
    s = cinch(0.16)
    _, p = run(s, 2.0)
    post_bottom = 0.87 - 0.03
    # the loop came up snug under the post (it starts 4 cm below it and sags further under gravity)
    assert post_bottom - 0.008 < p[:, 2].min() < post_bottom
    threaded(p, s.hardware[0], reach=0.015)  # the pinned start sits beside the buckle, 2 cm out


def test_a_point_inside_a_frame_ties_to_its_corners():
    from orrunfx.solvers.cloth_zozo import _corner_weights, frame_mesh

    v, _, _ = frame_mesh((0.03, 0.012, 0.002), 0.004)
    rng = np.random.default_rng(1)
    x = rng.uniform((-0.02, -0.006, -0.001), (0.02, 0.006, 0.001), size=(20, 3))  # in the opening
    ind, w = _corner_weights(x, v)
    assert ind.shape == (20, 8) and len(set(ind[0])) == 8
    assert np.all(w >= -1e-12) and np.allclose(w.sum(axis=1), 1.0)
    assert np.allclose(np.einsum("nk,nkd->nd", w, v[ind]), x, atol=1e-9)


def test_an_attachment_can_hold_a_line_across_a_panel():
    from orrunfx.scene.scene import Garment, Panel
    from orrunfx.solvers.cloth_vbd import ClothSolver

    s = Scene()
    s.add(Garment("g", [Panel("p", [(0.0, 0.0), (0.4, 0.0), (0.4, 0.1), (0.0, 0.1)], position=(0, 0, 1.0))], [], resolution=0.02))
    c = ClothSolver()
    c.build(s, "cpu")
    o = c.objects["g"]
    ids = c.select("g", "p:@0.5")
    u = o["rest_uv"][np.array(ids) - o["start"], 0]
    v = o["rest_uv"][np.array(ids) - o["start"], 1]
    assert np.allclose(u, 0.2, atol=0.006) and np.ptp(v) >= 0.06  # a line across the middle, edge to edge
    with pytest.raises(ValueError, match="share"):
        c.select("g", "p:@1.5")

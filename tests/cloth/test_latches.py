# SPDX-License-Identifier: GPL-3.0-or-later
"""Latches: a buckle's prong through a hole in the strap, and a tongue that swings out to let go."""

import json

import numpy as np
import pytest

from orrunfx.cloth import hardware as H
from orrunfx.cloth.pattern import strip_mesh
from orrunfx.core.commands import CommandError, Engine
from orrunfx.core.simulation import Simulation
from orrunfx.scene.scene import Attachment, Hardware, Keyframe, Scene, Strap
from orrunfx.solvers import cloth_zozo as Z

HAVE_ZOZO = Z.available()[0]
needs_zozo = pytest.mark.skipif(not HAVE_ZOZO, reason="ZOZO contact solver not installed (set ORRUNFX_ZOZO_ROOT)")


def buckle(**kw):
    args = {"shape": "frame", "bar": 0.005, "fixed": True, "prong": 0.004}
    args.update(kw)
    return Hardware("buckle", (0, 0, 1.0), (0.022, 0.01, 0.003), **args)


def area(m):
    a, b, c = (m.uv[m.triangles[:, k]] for k in range(3))
    d1, d2 = b - a, c - a
    return float(np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]).sum() / 2)


# -- shapes (run everywhere) ----------------------------------------------------------------------
def test_a_prong_crosses_the_slot_and_leaves_room_beside_it():
    h = buckle()
    v, f, t = Z.hardware_mesh(h)
    edges = {}
    for tri in f:
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            edges[(a, b)] = edges.get((a, b), 0) + 1
    assert all(n == 1 and edges.get((b, a)) == 1 for (a, b), n in edges.items())  # closed surface
    vol = sum(abs(np.linalg.det(np.stack([v[a] - v[d], v[b] - v[d], v[c] - v[d]]))) / 6 for a, b, c, d in t)
    assert vol == pytest.approx(H.volume(h), rel=1e-9)
    assert H.volume(h) == pytest.approx(H.volume(buckle(prong=0.0)) + 0.004 * 2 * (0.01 - 0.005) * 0.006)
    (x0, _), (x1, _) = H.opening(h)
    assert np.allclose(x0, (-0.017, -0.002)) and np.allclose(x1, (0.002, 0.017))


@pytest.mark.parametrize(
    "kw, words",
    [
        ({"slots": 2}, "one-slot"),
        ({"prong": 0.04}, "room beside"),
        ({"shape": "box"}, "only a frame"),
        ({"fixed": False, "keys": [Keyframe(1.0, (0, 0, 1))]}, "keys move a fixed piece"),
    ],
)
def test_bad_latches_are_refused(kw, words):
    with pytest.raises(ValueError, match=words):
        H.check(buckle(**kw))


def test_holes_are_punched_square_on_the_centre_line():
    plain = strip_mesh(0.025, 0.3, 0.01)
    m = strip_mesh(0.025, 0.3, 0.01, holes=[(0.1, 0.008), (0.2, 0.01)])
    assert area(m) == pytest.approx(area(plain) - 0.008**2 - 0.01**2)
    # each hole's edges are grid lines, and no point is left inside a hole
    for c, d in ((0.1, 0.008), (0.2, 0.01)):
        inside = (np.abs(m.uv[:, 0]) < d / 2 - 1e-9) & (np.abs(m.uv[:, 1] - c) < d / 2 - 1e-9)
        assert not inside.any()
    e0 = m.uv[m.edges[0]]  # the start edge still runs the full width at v = 0
    assert np.allclose(e0[:, 1], 0) and np.allclose([e0[:, 0].min(), e0[:, 0].max()], [-0.0125, 0.0125])
    used = np.zeros(len(m.uv), bool)
    used[m.triangles.ravel()] = True
    assert used.all()


@pytest.mark.parametrize("hole", [(0.1, 0.03), (0.002, 0.008), (0.299, 0.008), (0.1, 0.0)])
def test_holes_that_do_not_fit_are_refused(hole):
    with pytest.raises(ValueError, match="does not fit"):
        strip_mesh(0.025, 0.3, 0.01, holes=[hole])


def test_latches_survive_save_and_load():
    s = Scene()
    s.hardware.append(buckle())
    s.hardware.append(Hardware("tongue", (0, 0, 0.9), (0.002, 0.02, 0.002), fixed=True,
                               keys=[Keyframe(0.3, (0, 0, 0.9)), Keyframe(0.4, (0, -0.02, 0.88), (-90, 0, 0))]))  # fmt: skip
    s.straps.append(Strap("belt", (0, 0, 1.03), (0, 0, 0.8), holes=((0.03, 0.01), (0.06, 0.01))))
    back = Scene.from_dict(json.loads(json.dumps(s.to_dict())))
    assert back.hardware == s.hardware and back.straps == s.straps


def test_engine_takes_keyed_hardware():
    e = Engine()
    e.create_object("hardware", "tongue", position=[0, 0, 1], half_extents=[0.002, 0.02, 0.002], fixed=True,
                    keys=[{"time": 0.5, "position": [0, 0.1, 1]}])  # fmt: skip
    assert e.get_object("tongue")["keys"][0]["position"] == [0, 0.1, 1]
    with pytest.raises(CommandError, match="fixed piece"):
        e.create_object("hardware", "loose", position=[0, 0, 1], half_extents=[0.01, 0.01, 0.01],
                        keys=[{"time": 0.5, "position": [0, 0.1, 1]}])  # fmt: skip


def test_vbd_refuses_keyed_hardware():
    pytest.importorskip("newton")
    s = Scene()
    s.settings.cloth_backend = "vbd"
    s.hardware.append(Hardware("tongue", (0, 0, 1), (0.002, 0.02, 0.002), fixed=True, keys=[Keyframe(0.5, (0, 0.1, 1))]))
    with pytest.raises(ValueError, match="zozo"):
        Simulation(s)


# -- holding and letting go (ZOZO) ---------------------------------------------------------------
def hanging(latch: str) -> Scene:
    """A leather strap through a fixed buckle frame with a weight on its lower end and nothing above.

    latch "none": nothing holds it. "prong": the buckle's prong goes through a hole at the frame.
    "tongue": a separate tongue 10 cm below the frame goes through a hole, then swings down about its
    end at 0.3 to 0.4 s, out of the hole.
    """
    s = Scene()
    s.settings.cloth_backend = "zozo"
    s.hardware.append(buckle(prong=0.004 if latch == "prong" else 0.0))
    at = 1.0 if latch == "prong" else 0.9
    holes = ((1.03 - at, 0.01),) if latch != "none" else ()
    s.straps.append(Strap("strap", (0, 0, 1.03), (0, 0, 0.815), width=0.025, material="leather", across=(1, 0, 0),
                          resolution=0.008, holes=holes))  # fmt: skip
    s.hardware.append(Hardware("weight", (0, 0, 0.79), (0.02, 0.02, 0.01)))
    s.attachments.append(Attachment("strap", "end", "weight"))
    if latch == "tongue":
        # hinged at its -y end: the +y end swings down, the way the load pulls, so it slips out of the hole
        hinge = np.array((0.0, -0.02, at))
        keys = []
        for k in range(4):
            a = np.radians(-30 * k)
            keys.append(Keyframe(0.3 + 0.1 * k / 3, tuple(hinge + (0, 0.02 * np.cos(a), 0.02 * np.sin(a))), (-30.0 * k, 0, 0)))
        s.hardware.append(Hardware("tongue", (0, 0, at), (0.002, 0.02, 0.002), fixed=True, keys=keys))
    return s


def weight_track(scene: Scene, seconds: float) -> np.ndarray:
    sim = Simulation(scene)
    try:
        c = sim.solvers["cloth"]
        out = []
        for _ in range(int(seconds * 24)):
            sim.step(1)
            out.append(c.hardware_transform("weight")[2])
        return np.array(out)
    finally:
        sim.close()


@needs_zozo
@pytest.mark.zozo
def test_without_a_latch_the_strap_slides_out():
    z = weight_track(hanging("none"), 0.5)
    assert z[-1] < 0.5


@needs_zozo
@pytest.mark.zozo
def test_a_prong_through_a_hole_holds_the_strap():
    z = weight_track(hanging("prong"), 1.5)
    assert np.abs(z - 0.79).max() < 0.01


@needs_zozo
@pytest.mark.zozo
def test_a_tongue_swung_out_of_its_hole_lets_go():
    z = weight_track(hanging("tongue"), 2.0)
    assert np.abs(z[: int(0.3 * 24)] - 0.79).max() < 0.01  # held until the tongue moves
    assert z[-1] < 0.3  # then the strap slides out through the buckle and the weight falls

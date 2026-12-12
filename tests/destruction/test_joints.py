# SPDX-License-Identifier: GPL-3.0-or-later
"""Constraint networks: welds, bolts, hinges, sliders and springs hold, move and break as they should."""

import numpy as np
import pytest

from orrunfx.core.simulation import Simulation
from orrunfx.destruction.joints import box_part, contact, joint_bonds
from orrunfx.scene.scene import Breakable, Joint, RigidBox, Scene

G = 9.81


def _sim(boxes, joints, frames=24, breakables=()):
    s = Scene()
    s.rigid_boxes += boxes
    s.breakables += list(breakables)
    s.joints += joints
    sim = Simulation(s)
    sim.step(frames)
    return sim, sim.solvers["rigid"]


def _box(name, pos, half=(0.1, 0.1, 0.1), density=1000.0, velocity=(0.0, 0.0, 0.0)):
    return RigidBox(name, pos, half, density=density, velocity=velocity)


def _mass(half, density=1000.0):
    return 8 * half[0] * half[1] * half[2] * density


def test_a_bolted_box_hangs_and_its_bolts_share_its_weight():
    b = _box("sign", (0.0, 0.0, 2.0), (0.1, 0.1, 0.1))
    j = Joint("bolts", "sign", "world", kind="bolt", point=(0.0, 0.0, 2.1))
    sim, r = _sim([b], [j], 24)
    f = r.joint_forces("bolts")
    assert f[:, 0].sum() == pytest.approx(_mass(b.half_extents) * G, rel=0.05)
    assert abs(r.stats()["bodies"]["sign"]["position"][2] - 2.0) < 2e-3


def test_bolts_spread_along_the_contact_and_pop_one_by_one():
    beam = _box("beam", (0.0, 0.0, 2.0), (0.5, 0.05, 0.05), density=7800)
    plate = _box("plate", (0.0, 0.0, 1.85), (0.5, 0.05, 0.1), density=7800)
    load = _box("load", (0.4, 0.0, 1.65), (0.1, 0.1, 0.1), density=7800)  # hung off one end
    weight = (_mass(plate.half_extents, 7800) + _mass(load.half_extents, 7800)) * G

    def run(per_bolt):
        joints = [Joint("hold", "beam", "world", kind="weld", point=(0.0, 0.0, 2.05)),
                  Joint("bolts", "plate", "beam", kind="bolt", fasteners=4, break_force=per_bolt * weight),
                  Joint("hook", "load", "plate", kind="weld")]
        return _sim([beam, plate, load], joints, 24)[1]

    strong = run(2.0)
    bonds = strong.glue.bonds[strong.joints["bolts"].start:strong.joints["bolts"].stop]
    xs = sorted(bd.point[0] for bd in bonds)
    assert len(xs) == 4 and xs[0] < -0.2 and xs[-1] > 0.2  # spread along the 1 m seam
    assert strong.stats()["joints"]["bolts"]["broken"] == 0
    assert weight * 0.97 < strong.joint_forces("bolts")[:, 0].sum() < weight * 1.25  # see the seam test
    assert abs(strong.stats()["bodies"]["load"]["position"][2] - 1.65) < 5e-3
    weak = run(0.3)  # 4 x 0.3 holds the weight on paper, but not the end that carries the load
    ev = [e for e in weak.glue.break_events() if e[0] in weak.joints["bolts"]]
    assert len(ev) == 4 and all(e[2] == "tension" for e in ev)
    assert len({e[1] for e in ev}) > 1  # not all in the same substep: the row unzips
    assert weak.stats()["bodies"]["plate"]["position"][2] < 1.0  # and the plate falls


def test_a_weld_seam_holds_by_its_length_and_tears_when_too_short_for_the_load():
    def run(per_metre):
        base = _box("floor_plate", (0.0, 0.0, 1.0), (0.3, 0.3, 0.02), density=7800)
        hang = _box("hanger", (0.0, 0.0, 0.88), (0.3, 0.02, 0.1), density=7800)
        return _sim([base, hang], [Joint("top", "floor_plate", "world", kind="weld", point=(0.0, 0.0, 1.02)),
                                   Joint("seam", "hanger", "floor_plate", kind="weld", force_per_metre=per_metre)],
                    24)[1]

    weight = _mass((0.3, 0.02, 0.1), 7800) * G  # 0.6 m of seam
    strong = run(weight / 0.6 * 4)
    assert strong.stats()["joints"]["seam"]["broken"] == 0
    # bonds between touching parts also hold against their contact (solved in the same iterations), so the
    # reading runs up to ~20 % over the hung weight (docs/DESTRUCTION.md, known limits)
    assert weight * 0.97 < strong.joint_forces("seam")[:, 0].sum() < weight * 1.25
    weak = run(weight / 0.6 * 0.5)
    st = weak.stats()["joints"]["seam"]
    assert st["broken"] == st["bonds"] and st["bonds"] >= 6


def test_a_hinged_door_swings_about_its_hinge_and_keeps_it():
    door = _box("door", (0.4, 0.0, 1.0), (0.4, 0.02, 0.9), density=600, velocity=(0.0, 1.0, 0.0))
    s = Scene()
    s.settings.gravity = (0.0, 0.0, 0.0)
    s.rigid_boxes.append(door)
    s.joints.append(Joint("hinge", "door", "world", kind="hinge", point=(0.0, 0.0, 1.0), axis=(0.0, 0.0, 1.0)))
    sim = Simulation(s)
    sim.step(12)
    r = sim.solvers["rigid"]
    q = r.state_0.body_q.numpy()[0]
    x = np.array(q[:3])
    assert abs(x[2] - 1.0) < 2e-3  # stays at the hinge's height
    assert np.linalg.norm(x[:2]) == pytest.approx(0.4, abs=4e-3)  # and its centre circles the hinge
    assert x[1] > 0.05  # it swung
    w = r.state_0.body_qd.numpy()[0, 3:]
    assert abs(w[0]) < 0.02 and abs(w[1]) < 0.02 and w[2] > 0.5  # turning only about the hinge axis
    assert np.allclose(r.joint_points(), [[0.0, 0.0, 1.0]], atol=3e-3)  # the viewport's marker stays on the hinge


def test_a_slider_moves_only_along_its_axis_and_a_spring_stretches_by_its_weight():
    s = Scene()
    s.settings.gravity = (0.0, 0.0, 0.0)
    s.rigid_boxes.append(_box("piston", (0.0, 0.0, 1.0), velocity=(1.0, 0.7, 0.3)))
    s.joints.append(Joint("rail", "piston", "world", kind="slider", point=(0.0, 0.0, 1.0), axis=(1.0, 0.0, 0.0)))
    sim = Simulation(s)
    sim.step(12)
    x = sim.solvers["rigid"].state_0.body_q.numpy()[0, :3]
    assert x[0] > 0.3 and abs(x[1]) < 2e-3 and abs(x[2] - 1.0) < 2e-3

    k = 2000.0
    box = _box("bob", (0.0, 0.0, 1.0))
    sim, r = _sim([box], [Joint("spring", "bob", "world", kind="spring", point=(0.0, 0.0, 1.0), stiffness=k)], 0)
    zs = []
    for _ in range(48):  # it bobs about m g / k below the anchor (period 0.4 s): average two seconds
        sim.step()
        zs.append(r.state_0.body_q.numpy()[0, 2])
    z = float(np.mean(zs))
    assert 1.0 - z == pytest.approx(_mass(box.half_extents) * G / k, rel=0.25)


def test_a_breakable_joins_through_its_nearest_pieces_and_tears_off_with_them():
    wall = Breakable("panel", position=(0.0, 0.0, 1.5), half_extents=(0.3, 0.02, 0.3), material="concrete",
                     pieces=12, anchored=False, strength=1e3)
    beam = _box("beam", (0.0, 0.0, 1.84), (0.4, 0.05, 0.04), density=7800)
    joints = [Joint("hold", "beam", "world", kind="weld", point=(0.0, 0.0, 1.88)),
              Joint("bolts", "panel", "beam", kind="bolt", fasteners=3)]
    sim, r = _sim([beam], joints, 24, breakables=[wall])
    bonds = r.glue.bonds[r.joints["bolts"].start:r.joints["bolts"].stop]
    first = r.breakables[0].first_body
    tops = {first + p.index for p in r.breakables[0].fracture.pieces if p.centre[2] > 1.5}
    assert all(bd.a in tops and bd.b == 0 for bd in bonds)  # top pieces to the beam
    lowest = r.stats()["breakables"]["panel"]["lowest"]
    assert lowest > 1.1  # the panel hangs on (its glue is strong)


def test_bad_joints_are_refused_with_the_reason():
    s = Scene()
    s.rigid_boxes += [_box("a", (0, 0, 1.0)), _box("b", (2.0, 0, 1.0))]
    for j, msg in [(Joint("x", "a", "b", kind="rope"), "kind"),
                   (Joint("x", "a", "nobody"), "no rigid part"),
                   (Joint("x", "a", "b", kind="weld"), "do not touch"),
                   (Joint("x", "a", "a"), "different"),
                   (Joint("x", "a", "world", kind="spring", point=(0, 0, 1.0)), "stiffness")]:
        s.joints[:] = [j]
        with pytest.raises(ValueError, match=msg):
            Simulation(s)


def test_contact_finds_the_shared_face():
    a, b = box_part(0, (0, 0, 0), (0.5, 0.5, 0.01)), box_part(1, (1.0, 0, 0), (0.5, 0.5, 0.01))
    c = contact([a], [b], 0.0, 1e-3, 0.1)
    assert len(c) > 10 and np.allclose(c[:, 0], 0.5)  # the 1 m edge they share
    bonds = joint_bonds(Joint("w", "a", "b", kind="weld", force_per_metre=1000.0),
                        {"a": [a], "b": [b]}, 0.0)
    assert sum(bd.tension for bd in bonds) == pytest.approx(1000.0, rel=0.1)  # 1 m of seam

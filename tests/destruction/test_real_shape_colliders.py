# SPDX-License-Identifier: GPL-3.0-or-later
"""Fracture pieces reach fluid and cloth with their real convex shapes, not their bounding boxes (D5)."""

import numpy as np
import pytest
import warp as wp

from orrunfx.core.simulation import Simulation
from orrunfx.coupling.interfaces import box_planes, hull_planes
from orrunfx.scene.scene import Breakable, Garment, Panel, Scene, Settings
from orrunfx.solvers.sph_fluid import k_hull_collide

WEDGE = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1], [0, 1, 0], [1, 1, 0], [0, 1, 1]], float)  # x + z <= 1


def test_planes_of_box_and_hull():
    assert len(box_planes((1, 2, 3))) == 6
    pl = hull_planes(WEDGE)
    assert len(pl) == 5  # two triangles, the floor, the back and the slope
    for n0, n1, n2, d in pl:
        assert all(n0 * x + n1 * y + n2 * z <= d + 1e-9 for x, y, z in WEDGE)


def _push(points, planes, r=0.01, lo=(-100.0, -100.0, -100.0), hi=(100.0, 100.0, 100.0)):
    x = wp.array(np.asarray(points, np.float32), dtype=wp.vec3)
    v = wp.zeros(len(points), dtype=wp.vec3)
    one = lambda dtype: wp.zeros(1, dtype=dtype)  # noqa: E731
    wp.launch(k_hull_collide, len(points),
              [x, v, 1e-3, 100.0, r, 1, wp.array([wp.transform_identity()], dtype=wp.transform),
               wp.array(np.asarray(planes, np.float32), dtype=wp.vec4),
               wp.array([wp.vec2i(0, len(planes))], dtype=wp.vec2i), one(wp.spatial_vector), one(float),
               wp.array([0], dtype=wp.int32), one(wp.vec3), one(wp.vec3), one(float), wp.vec3(*lo), wp.vec3(*hi)])
    return x.numpy()


def test_fluid_particles_fill_the_empty_corner_of_a_wedge():
    """A particle in the wedge's bounding box but above its slope stays; one inside leaves through the slope."""
    pl = hull_planes(WEDGE)
    out = _push([(0.8, 0.5, 0.8), (0.4, 0.5, 0.4)], pl)
    assert np.allclose(out[0], (0.8, 0.5, 0.8))  # the box test would have thrown this one out
    n = np.array([1, 0, 1]) / np.sqrt(2)
    assert np.dot(out[1], n) >= 1 / np.sqrt(2) + 0.01 - 1e-5  # on the slope, one radius off
    assert abs(out[1][1] - 0.5) < 1e-6


def _wedge_scene():
    s = Scene(settings=Settings(device="cpu"))
    pts = (WEDGE * 0.4 + (-0.2, -0.2, 0.0)).tolist()
    tris = [[0, 2, 1], [3, 4, 5], [0, 1, 4], [0, 4, 3], [0, 3, 5], [0, 5, 2], [1, 2, 5], [1, 5, 4]]
    s.breakables.append(Breakable("wedge", (0, 0, 0), shape="mesh", points=pts, triangles=tris, material="stone",
                                  pieces=1, glue=False))
    return s


def test_rigid_solver_hands_out_piece_planes():
    sim = Simulation(_wedge_scene())
    cols = sim.solvers["rigid"].colliders()
    assert cols.planes is not None and cols.plane_range.numpy()[0][1] == 5


def test_cloth_drapes_over_a_piece_with_its_real_shape():
    """A sheet dropped on the wedge's slope ends up lying along the slope (a box would hold it flat at the top),
    and building cloth next to a breakable no longer fails on the piece count."""
    s = _wedge_scene()
    s.garments.append(Garment("sheet", [Panel("p", [(-0.1, -0.1), (0.1, -0.1), (0.1, 0.1), (-0.1, 0.1)],
                                              position=(0.05, 0, 0.45), material="denim")],
                              resolution=0.04, sew_time=0.0))
    s.coupling.append({"source": "rigid", "target": "cloth", "mode": "one_way"})
    sim = Simulation(s)
    sim.step(12)
    p = sim.solvers["cloth"].positions("sheet")
    assert p[:, 2].min() < 0.3  # slid down the slope, below the box top at 0.4


def test_a_particle_under_a_flat_piece_on_the_floor_leaves_upward():
    """A thin piece lying on the floor: its bottom face is the nearest way out of it, but that is under the
    floor (where the tank would put the particle straight back inside); it leaves through the top."""
    plate = box_planes((0.3, 0.3, 0.025))  # a glass shard lying on the floor (z = -0.025 in its frame)
    planes = plate
    x = [(0.05, 0.0, -0.015)]  # in the plate's frame: 1 cm over the floor, under the plate's middle
    out = _push(x, planes, r=0.01, lo=(-5.0, -5.0, -0.025), hi=(5.0, 5.0, 5.0))
    assert out[0][2] == pytest.approx(0.025 + 0.01, abs=1e-5)  # on top of the plate, not under the floor
    free = _push(x, planes, r=0.01)  # no floor in the way: the nearest face, as before
    assert free[0][2] == pytest.approx(-0.025 - 0.01, abs=1e-5)

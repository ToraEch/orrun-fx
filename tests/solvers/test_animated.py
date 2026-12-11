# SPDX-License-Identifier: GPL-3.0-or-later
import math

import numpy as np
import pytest

from orrunfx.scene.scene import AnimatedBox, Keyframe, Scene
from orrunfx.solvers.animated import AnimatedSolver, sample, velocity

BOX = AnimatedBox("b", (0.1, 0.1, 0.1), [Keyframe(0.0, (0, 0, 1)), Keyframe(1.0, (1, 0, 1), (0, 0, 90))])


def test_linear_position_and_hold():
    assert np.allclose(sample(BOX, 0.5)[0], [0.5, 0, 1])
    assert np.allclose(sample(BOX, -1)[0], [0, 0, 1])
    assert np.allclose(sample(BOX, 5)[0], [1, 0, 1])


def test_rotation_slerp():
    _, q = sample(BOX, 0.5)
    assert np.allclose(q, [0, 0, math.sin(math.pi / 8), math.cos(math.pi / 8)], atol=1e-9)


def test_velocity():
    v = velocity(BOX, 0.5)
    assert np.allclose(v[:3], [1, 0, 0], atol=1e-6)
    assert np.allclose(v[3:], [0, 0, math.pi / 2], atol=1e-4)
    assert np.allclose(velocity(BOX, 3.0), 0, atol=1e-9)


def test_solver_provides_colliders():
    s = Scene(animated_boxes=[BOX])
    a = AnimatedSolver()
    a.build(s, "cpu")
    a.advance_to(0.25)
    c = a.colliders()
    assert c.count == 1
    assert np.allclose(c.transform.numpy()[0, :3], [0.25, 0, 1])
    assert np.allclose(c.velocity.numpy()[0, :3], [1, 0, 0], atol=1e-3)
    assert a.stats()["bodies"]["b"]["position"] == pytest.approx([0.25, 0, 1])
    a.reset()
    assert a.time == 0.0


def test_needs_keys():
    with pytest.raises(ValueError):
        AnimatedSolver().build(Scene(animated_boxes=[AnimatedBox("x", (1, 1, 1))]), "cpu")

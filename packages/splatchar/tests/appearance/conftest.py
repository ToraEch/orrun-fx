# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
import pytest

from splatchar.appearance import lighting as LT
from splatchar.appearance.camera import orbit
from splatchar.appearance.fit import Capture
from splatchar.appearance.render import render, splat_view
from splatchar.splats import SplatSet, rest_world
from splatchar.stub import stub_arm


def pattern(x: np.ndarray) -> np.ndarray:
    a = np.tile([0.45, 0.31, 0.25], (len(x), 1))
    a[np.sin(x[:, 1] * 200) * np.sin(x[:, 2] * 150) > 0.6] = [0.25, 0.12, 0.08]
    return a


@pytest.fixture(scope="session")
def scene():
    """A small stub arm with patterned albedo, its splats and cameras around it."""
    ch = stub_arm(rings=25, segments=16)
    s = ch.splats
    P = ch.body.points
    pos, _, _ = rest_world(P, s)
    gt = SplatSet(**s.__dict__)
    gt.albedo = pattern(pos)
    gt.roughness = np.full(len(s), 0.35)
    gt.specular = np.full(len(s), 0.5)
    cams = orbit(P, 6, 96, 96, elevations=(10, -30, 50))
    return ch, s, gt, cams


@pytest.fixture(scope="session")
def make_captures(scene):
    return lambda lightings: captures(scene, lightings)


def captures(scene, lightings) -> list[Capture]:
    ch, _s, gt, cams = scene
    sv = splat_view(ch.body.points, None, gt)
    out = []
    for i, c in enumerate(cams):
        lt = lightings[i % len(lightings)]
        img, _ = render(c, sv, gt, lt)
        out.append(Capture(img, c, lt))
    return out


@pytest.fixture(scope="session")
def flat_caps(scene):
    return captures(scene, [LT.flat()])

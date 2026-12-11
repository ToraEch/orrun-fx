# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
import pytest

from orrunfx.core.cache import CacheRecorder, _ident, _q
from orrunfx.scene.scene import FluidBlock, RigidBox, Scene


class FakeSim:
    def __init__(self, scene):
        self.scene, self.frame = scene, 0
        rigid = type("R", (), {"body_transforms": lambda s: np.array([[1, 2, 3 + self.frame, 0, 0, 0, 1]], np.float32)})()
        fluid = type("F", (), {"positions": lambda s: np.full((4, 3), float(self.frame), np.float32)})()
        self.solvers = {"rigid": rigid, "fluid": fluid}


def scene():
    s = Scene()
    s.rigid_boxes.append(RigidBox("crate 1", (0, 0, 0), (0.1, 0.2, 0.3)))
    s.fluids.append(FluidBlock("water", (0, 0, 0), (1, 1, 1)))
    return s


def test_record_and_write(tmp_path):
    sim, rec = FakeSim(scene()), CacheRecorder()
    for f in range(3):
        sim.frame = f
        rec.record(sim)
    rec.record(sim)  # same frame twice is replaced, not duplicated
    assert len(rec.frames) == 3
    info = rec.write_usda(tmp_path / "c.usda", sim.scene)
    assert info == {"path": str(tmp_path / "c.usda"), "frames": 3, "start": 0, "end": 2}
    pxr = pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(tmp_path / "c.usda"))
    xf = UsdGeom.Xformable(stage.GetPrimAtPath("/World/crate_1"))
    assert tuple(xf.ComputeLocalToWorldTransform(2).ExtractTranslation()) == pytest.approx((1, 2, 5))
    pts = UsdGeom.Points(stage.GetPrimAtPath("/World/water")).GetPointsAttr().Get(1)
    assert len(pts) == 4 and tuple(pts[0]) == pytest.approx((1, 1, 1))
    del pxr


def test_quaternion_order():
    assert _q([0.1, 0.2, 0.3, 0.9]) == "0.9, 0.1, 0.2, 0.3"


def test_identifiers():
    assert _ident("crate 1") == "crate_1"
    assert _ident("1st") == "_1st"

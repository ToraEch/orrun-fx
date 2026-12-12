# SPDX-License-Identifier: GPL-3.0-or-later
"""Buckling: cloth that has started to fold bends on more easily (Marvelous Designer's buckling ratio).

Upstream ZOZO has no buckling; Orrun FX's own ZOZO build adds it (packaging/zozo/buckling.patch).
"""

from dataclasses import replace

import numpy as np
import pytest

from orrunfx.cloth import materials as M
from orrunfx.core.simulation import Simulation
from orrunfx.scene.scene import Attachment, Garment, Panel, Scene
from orrunfx.solvers import cloth_zozo as Z

needs_buckling = pytest.mark.skipif(
    not Z.available()[0] or not Z.has_buckling(), reason="needs Orrun FX's ZOZO build (packaging/zozo/buckling.patch)"
)


def sag(monkeypatch, **material) -> float:
    """How high the free end of a 15 cm leather strip, clamped level at its other end, hangs on average from 2 s to 4 s [m]."""
    base = M.SHEETS["leather"]
    monkeypatch.setitem(M.SHEETS, "probe", replace(base, name="probe", **{"bend": base.bend * 10, **material}))
    s = Scene()
    s.settings.cloth_backend = "zozo"
    strip = Panel("strip", [(0, 0), (0.15, 0), (0.15, 0.05), (0, 0.05)], position=(0, 0, 1.0), material="probe")
    s.garments.append(Garment("strip", [strip], [], resolution=0.01))
    for where in ("strip:3", "strip:0:1", "strip:0:2", "strip:2:-2", "strip:2:-3"):  # clamped: two rows held
        s.attachments.append(Attachment("strip", where, "world"))
    sim = Simulation(s)
    try:
        c = sim.solvers["cloth"]
        o = c.objects["strip"]
        tip = o["rest_uv"][:, 0] > 0.149
        sim.step(48)  # 2 s to swing down, then the mean over the next 2 s (it is still swinging a little)
        heights = []
        for _ in range(24):
            sim.step(2)
            heights.append(float(c._x[o["start"] : o["start"] + o["count"]][tip, 2].mean()))
        return float(np.mean(heights))
    finally:
        sim.close()


def test_a_bad_buckling_setting_is_refused(monkeypatch):
    monkeypatch.setitem(M.SHEETS, "probe", replace(M.SHEETS["cotton"], name="probe", buckle_ratio=0.0))
    s = Scene()
    s.settings.cloth_backend = "zozo"
    s.garments.append(Garment("g", [Panel("p", [(0, 0), (0.1, 0), (0.1, 0.1), (0, 0.1)], material="probe")], []))
    if not Z.available()[0]:
        pytest.skip("ZOZO contact solver not installed")
    with pytest.raises(ValueError, match="buckle_ratio must be in"):
        Simulation(s)


@needs_buckling
@pytest.mark.zozo
@pytest.mark.slow
def test_buckling_softens_bending_past_its_curvature_and_only_there(monkeypatch):
    stiff = sag(monkeypatch)
    from_start = sag(monkeypatch, buckle_ratio=0.3, buckle_curvature=0.0)
    past_5 = sag(monkeypatch, buckle_ratio=0.3, buckle_curvature=5.0)
    never = sag(monkeypatch, buckle_ratio=0.3, buckle_curvature=1000.0)
    softer = sag(monkeypatch, bend=M.SHEETS["leather"].bend * 3)  # 0.3 of the stiffness everywhere
    assert never == pytest.approx(stiff, abs=1e-6)  # a curvature it never reaches changes nothing
    assert from_start == pytest.approx(softer, abs=2e-3)  # buckled from the start: 0.3 of the stiffness
    print(f"stiff {stiff:.4f} past 5/m {past_5:.4f} from the start {from_start:.4f} (0.3 x bend {softer:.4f})")
    assert from_start + 5e-3 < past_5 < stiff - 5e-3  # past 5 /m only the bent part softens

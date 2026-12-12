# SPDX-License-Identifier: GPL-3.0-or-later
"""ZOZO cloth backend: helpers everywhere, the solver itself where ZOZO is installed (ORRUNFX_ZOZO_ROOT)."""

import math

import numpy as np
import pytest

from orrunfx.cloth import materials as mats
from orrunfx.core.commands import CommandError, Engine
from orrunfx.core.simulation import Simulation, resolve_cloth_backend
from orrunfx.scene.presets import cloth_gate
from orrunfx.scene.scene import Attachment, Scene, Strap
from orrunfx.solvers import cloth_zozo as Z
from orrunfx.solvers.cloth_vbd import BACKENDS, ClothSolver, backend_available

HAVE_ZOZO = Z.available()[0]
needs_zozo = pytest.mark.skipif(not HAVE_ZOZO, reason="ZOZO contact solver not installed (set ORRUNFX_ZOZO_ROOT)")


# -- helpers (run everywhere) -------------------------------------------------------------------
def test_box_mesh_is_closed_outward_and_fills_the_box():
    he = (0.1, 0.2, 0.3)
    v, f, t = Z.box_mesh(he)
    assert v.shape == (8, 3) and f.shape == (12, 3) and t.shape == (6, 4)
    for tri in f:  # every face points away from the centre
        n = np.cross(v[tri[1]] - v[tri[0]], v[tri[2]] - v[tri[0]])
        assert np.dot(n, v[tri].mean(0)) > 0
    vol = sum(abs(np.linalg.det(np.stack([v[a] - v[d], v[b] - v[d], v[c] - v[d]]))) / 6 for a, b, c, d in t)
    assert vol == pytest.approx(8 * np.prod(he))


@pytest.mark.parametrize("q", [(0, 0, 0, 1), (0.3, -0.2, 0.5, 0.78), (1, 0, 0, 0), (0, 0.7071, 0, -0.7071)])
def test_quaternion_matrix_round_trip(q):
    q = np.array(q, float) / np.linalg.norm(q)
    back = Z._matrix_to_quat(Z._quat_to_matrix(q))
    assert min(np.abs(back - q).max(), np.abs(back + q).max()) < 1e-9


def test_best_fit_recovers_a_rigid_motion():
    rng = np.random.default_rng(0)
    rest = rng.normal(size=(8, 3))
    rest -= rest.mean(0)
    r = Z._quat_to_matrix(np.array([0.2, 0.4, -0.1, 0.9]) / np.linalg.norm([0.2, 0.4, -0.1, 0.9]))
    r2, c = Z._best_fit(rest, rest @ r.T + (1, 2, 3))
    assert np.allclose(r2, r) and np.allclose(c, (1, 2, 3))


def test_zozo_is_a_listed_backend_and_reports_why_it_is_missing(monkeypatch):
    assert "zozo" in BACKENDS
    monkeypatch.delenv("ORRUNFX_ZOZO_ROOT", raising=False)
    ok, why = backend_available("zozo")
    assert not ok and "ORRUNFX_ZOZO_ROOT" in why
    with pytest.raises(ValueError):
        ClothSolver(backend="zozo")


def test_auto_backend_falls_back_to_vbd_without_zozo(monkeypatch):
    monkeypatch.delenv("ORRUNFX_ZOZO_ROOT", raising=False)
    assert resolve_cloth_backend(cloth_gate()) == "vbd"
    assert resolve_cloth_backend(cloth_gate(), "zozo") == "zozo"


def test_auto_backend_keeps_vbd_for_two_way_cloth_and_rigid(monkeypatch):
    monkeypatch.setattr(Z, "available", lambda: (True, "pretend"))
    s = cloth_gate()
    assert resolve_cloth_backend(s) == "zozo"
    s.rigid_boxes = []
    from orrunfx.scene.scene import RigidBox

    s.rigid_boxes.append(RigidBox("crate", (0.5, 0, 0.2), (0.1, 0.1, 0.1)))
    s.coupling.append({"source": "rigid", "target": "cloth", "mode": "lagged"})
    assert resolve_cloth_backend(s) == "vbd"


def test_cloth_backend_setting_is_checked():
    e = Engine()
    e.new_scene(preset="cloth_gate")
    assert e.set_settings(cloth_backend="vbd")["cloth_backend"] == "vbd"
    with pytest.raises(CommandError):
        e.set_settings(cloth_backend="maya")


def test_bend_mapping_matches_the_calibration():
    # leather: D = 5e-4 N m at 1.2 kg/m^2 -> ZOZO bend 50, which matched the elastica (see module docstring)
    m = mats.sheet("leather")
    assert Z.BEND_SCALE * m.bend / m.areal_density == pytest.approx(50.0)


# -- the solver (needs ZOZO) ----------------------------------------------------------------------
def _cantilever(factor: float) -> float:
    """Settled tip drop of a 7.5 cm leather strip clamped by a 2 cm riveted patch."""
    from dataclasses import replace

    leather = mats.sheet("leather")
    mats.SHEETS["leather_test"] = replace(leather, name="leather_test", bend=leather.bend * factor)
    try:
        s = Scene()
        s.settings.cloth_backend = "zozo"
        s.straps.append(Strap("s", (0.0, 0.0, 1.0), (0.095, 0.0, 1.0), width=0.025, material="leather_test",
                              resolution=0.00625))  # fmt: skip
        s.attachments.append(Attachment("s", "start", "world", length=0.02))
        sim = Simulation(s)
        cloth = sim.solvers["cloth"]
        v = cloth.objects["s"]["rest_uv"][:, 1]
        tip = np.isclose(v, v.max())
        drops = []
        for f in range(96):
            sim.step(1)
            if f >= 72:
                drops.append(cloth.positions("s")[tip, 2].mean() - 1.0)
        sim.close()
    finally:
        del mats.SHEETS["leather_test"]
    return float(np.mean(drops))


def _elastica(w, ei, length, n=400, it=4000):
    s = np.linspace(0, length, n)
    ds = s[1] - s[0]
    th = np.zeros(n)
    for _ in range(it):
        x = np.concatenate([[0], np.cumsum(np.cos(th[:-1]) * ds)])
        m = np.array([np.sum(w * ds * (x[i:] - x[i])) for i in range(n)])
        th = 0.9 * th + 0.1 * np.concatenate([[0], np.cumsum(m[:-1] / ei * ds)])
    return -float(np.sum(np.sin(th[:-1]) * ds))


@needs_zozo
@pytest.mark.zozo
@pytest.mark.slow
@pytest.mark.parametrize("factor", [1.0, 10.0])
def test_stiff_leather_bends_like_the_elastica(factor):
    m = mats.sheet("leather")
    w = 0.025
    expect = _elastica(m.areal_density * 9.81 * w, m.bend * factor * w, 0.075)
    got = _cantilever(factor)
    assert got == pytest.approx(expect, rel=0.15, abs=1e-3)


@needs_zozo
@pytest.mark.zozo
@pytest.mark.slow
def test_heavy_buckle_hangs_on_a_strap():
    s = Scene()
    s.settings.cloth_backend = "zozo"
    from orrunfx.scene.scene import Hardware

    s.straps.append(Strap("s", (0.0, 0.0, 1.0), (0.0, 0.0, 0.8), width=0.025, material="nylon_webbing", resolution=0.0125))
    s.hardware.append(Hardware("b", (0.0, 0.0, 0.8 - 0.004 - 0.002), (0.025, 0.004, 0.004), material="brass"))
    s.attachments += [Attachment("s", "start", "world"), Attachment("s", "end", "b")]
    sim = Simulation(s)
    cloth = sim.solvers["cloth"]
    tension = []
    for f in range(48):
        sim.step(1)
        if f >= 36:
            tension.append(cloth.strap_tension("s"))
    st = sim.stats()["cloth"]
    assert st["backend"] == "zozo"
    assert cloth.attachment_error() < 1e-3
    assert 0.75 < cloth.hardware_transform("b")[2] < 0.8
    weight = cloth.hardware_mass("b") * 9.81
    strap_weight = mats.sheet("nylon_webbing").areal_density * 0.025 * 0.2 * 9.81
    # the strain-based tension at mid strap carries the buckle and half the strap
    assert np.mean(tension) == pytest.approx(weight + strap_weight / 2, rel=0.1)
    sim.close()
    assert cloth.session is None


@needs_zozo
@pytest.mark.zozo
@pytest.mark.slow
def test_cloth_gate_passes_on_zozo():
    import asyncio

    from orrunfx.cloth.gate import check, run_gate

    engine, stats, track, _ = asyncio.run(run_gate(3.5, resolution=0.04, backend="zozo"))
    assert stats["cloth"]["backend"] == "zozo"
    failed = [(n, d) for n, ok, d in check(engine, stats, track) if not ok]
    engine._invalidate()
    assert not failed, failed
    assert math.isfinite(stats["time"])


# -- release install helpers ----------------------------------------------------------------------
ASSETS = [
    "ppf-contact-solver-v1.2-windows-x86_64.zip",
    "ppf-contact-solver-v1.2-linux-x86_64.tar.gz",
    "ppf-contact-solver-v1.2-linux-aarch64.tar.gz",
    "ppf-contact-solver-v1.2-macos-arm64.zip",
    "blender-addon.zip",
]


@pytest.mark.parametrize(
    "system, machine, want",
    [
        ("Windows", "AMD64", ASSETS[0]),
        ("Linux", "x86_64", ASSETS[1]),
        ("Linux", "aarch64", ASSETS[2]),
    ],
)
def test_pick_asset_matches_the_machine(system, machine, want):
    assert Z.pick_asset(ASSETS, system, machine) == want


def test_pick_asset_says_what_is_missing():
    with pytest.raises(RuntimeError, match="no ZOZO release asset"):
        Z.pick_asset(["blender-addon.zip"], "Linux", "x86_64")


def test_find_root_locates_the_frontend(tmp_path):
    (tmp_path / "dist" / "zozo" / "frontend").mkdir(parents=True)
    (tmp_path / "dist" / "zozo" / "frontend" / "__init__.py").write_text("")
    assert Z.find_root(str(tmp_path)) == str(tmp_path / "dist" / "zozo")
    (tmp_path / "empty").mkdir()
    with pytest.raises(RuntimeError):
        Z.find_root(str(tmp_path / "empty"))


def test_the_release_write_guard_is_removed_before_zozo_loads(tmp_path, monkeypatch):
    # a packaged release confines every write of the process to its own folder unless the marker goes
    root = tmp_path / "zozo"
    (root / "frontend").mkdir(parents=True)
    (root / "frontend" / "__init__.py").write_text("")
    (root / Z.GUARD_MARKER).write_text("")
    assert Z.drop_write_guard(str(root)) is True
    assert not (root / Z.GUARD_MARKER).exists()
    assert Z.drop_write_guard(str(root)) is False  # nothing left to remove
    (root / Z.GUARD_MARKER).write_text("")
    monkeypatch.setattr(Z, "zozo_root", lambda: str(root))
    monkeypatch.setitem(__import__("sys").modules, "frontend", object())  # already loaded: leave the tree alone
    Z._frontend()
    assert (root / Z.GUARD_MARKER).exists()
    monkeypatch.delitem(__import__("sys").modules, "frontend")
    monkeypatch.syspath_prepend(str(root))
    Z._frontend()
    assert not (root / Z.GUARD_MARKER).exists()
    __import__("sys").modules.pop("frontend", None)


def test_stitches_get_stronger_with_stiffer_cloth():
    k = {name: Z.stitch_stiffness(mats.sheet(name)) for name in ("cotton", "silk", "denim", "canvas", "leather")}
    assert k["cotton"] == k["silk"] == 1.0  # soft fabrics keep ZOZO's default
    assert 1.0 < k["denim"] < k["canvas"] <= 10.0
    assert k["leather"] == 10.0

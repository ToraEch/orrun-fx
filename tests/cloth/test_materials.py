# SPDX-License-Identifier: GPL-3.0-or-later
import pytest

from orrunfx.cloth import materials as m


def test_library_has_core_presets():
    lib = m.library()
    for name in ("cotton", "silk", "denim", "leather", "nylon_webbing", "rubber"):
        assert name in lib["sheet"]
    for name in ("steel", "brass", "aluminium", "plastic"):
        assert name in lib["rigid"]


def test_heavier_and_stiffer_where_expected():
    assert m.sheet("leather").bend > m.sheet("denim").bend > m.sheet("cotton").bend > m.sheet("silk").bend
    assert m.sheet("leather").areal_density > m.sheet("cotton").areal_density
    assert m.rigid("brass").density > m.rigid("steel").density > m.rigid("aluminium").density > m.rigid("plastic").density


def test_override_returns_copy():
    c = m.sheet("cotton", friction=0.9)
    assert c.friction == 0.9 and m.sheet("cotton").friction != 0.9


def test_unknown_material():
    with pytest.raises(KeyError, match="unknown sheet"):
        m.sheet("unobtainium")
    with pytest.raises(KeyError, match="unknown rigid"):
        m.rigid("unobtainium")


def test_lame_parameters_reproduce_stretch_stiffness():
    mat = m.sheet("cotton")
    mu, lam = m.membrane_lame(mat)
    # plane-stress Young's modulus from Lame parameters
    E = 4 * mu * (mu + lam) / (2 * mu + lam)
    assert E == pytest.approx(mat.stretch, rel=1e-6)

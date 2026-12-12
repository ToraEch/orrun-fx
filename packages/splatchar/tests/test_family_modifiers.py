# SPDX-License-Identifier: GPL-3.0-or-later
"""Family traits phase 2: age, sex and health on top of inheritance."""

from __future__ import annotations

import numpy as np
import pytest

from splatchar.commands import run
from splatchar.family import Family, human_species
from splatchar.family.demo import demo_body
from splatchar.family.export import member_character
from splatchar.family.species import height_of


@pytest.fixture(scope="module")
def sp():
    return human_species()


def head_height(sp, p):
    w = sp.groups[sp.group_names.index("head")] > 0.5
    return float(p[w, 2].max() - p[w, 2].min())


@pytest.mark.parametrize(
    "mods",
    [
        {"age": 8},
        {"age": 2},
        {"age": 80},
        {"sex": 1},
        {"sex": -1, "weight": 1},
        {"fitness": 1, "frailty": 0.8},
        {"age": 4, "sex": -1, "weight": 0.5},
        {"age": 75, "sex": 1, "frailty": 1},
    ],
)
def test_sliders_run_backwards_exactly(sp, mods):
    S = sp.sliders()
    p = demo_body(sp, 3, 1.75)
    q, h = S.apply(p, 1.75, mods)
    r, h0 = S.apply(q, h, mods, inverse=True)
    p[:, 2] -= p[:, 2].min()
    assert h0 == pytest.approx(1.75)
    assert np.abs(r - p).max() < 2e-4  # under 0.2 mm


def test_children_have_child_proportions(sp):
    S = sp.sliders()
    p = demo_body(sp, 3, 1.75)
    kid, h = S.apply(p, 1.75, {"age": 6})
    assert h == pytest.approx(1.75 * 0.67)
    assert head_height(sp, kid) / height_of(kid) > 1.25 * head_height(sp, p) / height_of(p)
    old, h80 = S.apply(p, 1.75, {"age": 80})
    assert h80 < 1.75
    ears = sp.masks["ears"] > 0.5
    assert np.ptp(old[ears, 2]) / h80 > np.ptp(p[ears, 2]) / 1.75  # ears keep growing


def test_sex_moves_height_jaw_and_shoulders(sp):
    S = sp.sliders()
    p = sp.base.copy()
    m, hm = S.apply(p, 1.70, {"sex": 1})
    f, hf = S.apply(p, 1.70, {"sex": -1})
    assert hm - hf == pytest.approx(0.13)
    jaw = sp.masks["jaw_chin"] > 0.3
    assert np.ptp(m[jaw, 0]) / hm > np.ptp(f[jaw, 0]) / hf
    sh = (np.abs(sp.base[:, 0]) > 0.12) & (np.abs(sp.base[:, 2] - 1.42) < 0.03)
    assert np.ptp(m[sh, 0]) / hm > np.ptp(f[sh, 0]) / hf


def test_weight_and_frailty_change_volume_and_colour(sp):
    f = Family(sp)
    f.add_founder("a", sp.base.copy(), skin_tone=(60, 14, 20))
    belly = (np.abs(sp.base[:, 2] - 1.04) < 0.04) & (np.abs(sp.base[:, 0]) < 0.1)
    y0 = f.body("a")[belly, 1].min()
    f.set_modifiers("a", weight=1)
    assert f.body("a")[belly, 1].min() < y0 - 0.01  # belly forward by more than a centimetre
    f.set_modifiers("a", weight=0, frailty=1)
    assert f.appearance("a")["skin_tone"][0] > 60  # paler
    f.set_modifiers("a", frailty=0, age=80)
    assert f.summary("a")["values"]["hair_colour"][0] > 50  # grey


def test_aged_founder_is_neutralised_before_inheritance(sp):
    young = demo_body(sp, 22, 1.80)
    old_body, h_old = sp.sliders().apply(young, 1.80, {"age": 78, "weight": 0.7})
    a = Family(sp)
    a.add_founder("grandpa", old_body, modifiers={"age": 78, "weight": 0.7}, hair_colour=(60, 1, 4))
    b = Family(sp)
    b.add_founder("grandpa", young)
    assert np.abs(a.body("grandpa") - old_body).max() < 1e-3  # he still looks his age
    for t in sp.shape_traits():
        assert np.abs(a.resolve()["grandpa"]["values"][t] - b.resolve()["grandpa"]["values"][t]).max() < 5e-4, t
    assert a.resolve()["grandpa"]["values"]["height"][0] == pytest.approx(1.80, abs=1e-3)
    assert a.resolve()["grandpa"]["values"]["hair_colour"][0] < 60  # inherits his young hair, not the grey


def test_sliders_are_not_inherited_and_relatives_still_match(sp):
    f = Family(sp)
    f.add_founder("mum", demo_body(sp, 11, 1.63), modifiers={"sex": -1})
    f.add_founder("dad", demo_body(sp, 22, 1.86), modifiers={"sex": 1})
    f.add_child("a", ["mum", "dad"], seed=1)
    f.add_child("b", ["mum", "dad"], seed=1)  # identical twin
    before = {k: v.copy() for k, v in f.resolve()["a"]["values"].items()}
    f.set_modifiers("dad", age=85, weight=1)
    assert all(np.array_equal(before[k], f.resolve()["a"]["values"][k]) for k in before)
    f.set_modifiers("a", sex=1, age=24, fitness=1)
    f.set_modifiers("b", sex=-1, age=20, frailty=0.9)
    # different sliders, same inherited face: the regions most heritable still match closely
    na, _ = sp.sliders().apply(f.body("a"), f.summary("a")["height_m"], f.members["a"].modifiers, inverse=True)
    nb, _ = sp.sliders().apply(f.body("b"), f.summary("b")["height_m"], f.members["b"].modifiers, inverse=True)
    assert np.abs(na - nb).max() < 1e-3


def test_child_member_exports_with_a_child_skeleton(sp):
    f = Family(sp)
    f.add_founder("mum", demo_body(sp, 11, 1.63))
    f.add_founder("dad", demo_body(sp, 22, 1.86))
    f.add_child("kid", ["mum", "dad"])
    f.set_modifiers("kid", age=5)
    ch = member_character(f, "kid")
    assert ch.measurements["height_cm"] < 120
    head = ch.skeleton.joints.index("c_head")
    assert ch.skeleton.bind[head, 2, 3] < 1.2


def test_bad_sliders_are_refused(sp):
    f = Family(sp)
    f.add_founder("a")
    with pytest.raises(ValueError):
        f.set_modifiers("a", age=140)
    with pytest.raises(ValueError):
        f.set_modifiers("a", charisma=1)
    with pytest.raises(ValueError):
        f.add_founder("b", modifiers={"sex": 3})
    assert "b" not in f.members


def test_modifier_commands(tmp_path):
    p = str(tmp_path / "fam")
    run("family_create", path=p)
    sp = run("family_species", path=p)
    assert set(sp["sliders"]) == {"age", "sex", "weight", "fitness", "frailty"}
    run("family_add_founder", path=p, member="gran", demo_seed=1, height=1.58, modifiers={"age": 75, "sex": -1})
    run("family_add_founder", path=p, member="gramps", demo_seed=2, height=1.80, modifiers={"age": 78, "sex": 1})
    run("family_add_child", path=p, member="kid", parents="gran,gramps")
    out = run("family_set_modifiers", path=p, member="kid", age=7, sex=1)
    assert out["modifiers"] == {"age": 7.0, "sex": 1.0}
    assert out["height_m"] < 1.4 < out["adult_height_m"]
    out = run("family_set_modifiers", path=p, member="kid", weight=0.5)
    assert out["modifiers"] == {"age": 7.0, "sex": 1.0, "weight": 0.5}

# SPDX-License-Identifier: GPL-3.0-or-later
"""Family traits phase 4: region sliders, presets, background batches, the live mesh call."""

from __future__ import annotations

import time

import numpy as np
import pytest

from splatchar.commands import run
from splatchar.family import Family, human_species
from splatchar.family.demo import demo_body
from splatchar.family.edit import add_batch, apply_preset, member_mesh, presets, shape_edit


@pytest.fixture(scope="module")
def sp():
    return human_species()


def fam(sp) -> Family:
    f = Family(sp)
    f.add_founder("mum", demo_body(sp, 11, 1.63))
    f.add_founder("dad", demo_body(sp, 22, 1.86))
    f.add_child("kid", ["mum", "dad"], seed=1)
    return f


def test_shape_edit_changes_only_that_region(sp):
    f = fam(sp)
    before = f.body("kid").copy()
    changed = shape_edit(f, "kid", "nose_tip", (1.3, 1.3, 1.3))
    assert changed == [{"member": "kid", "traits": ["nose_tip"]}]
    assert f.resolve()["kid"]["status"]["nose_tip"]["source"] == "override"
    moved = np.linalg.norm(f.body("kid") - before, axis=1)
    w = sp.masks["nose_tip"]
    assert moved[w > 0.5].max() > 1e-3
    assert moved[w < 1e-4].max() < 2e-4  # far from the nose tip nothing moves


def test_shape_edit_on_a_founder_reaches_children(sp):
    f = fam(sp)
    f.add_child("pinned", ["mum", "dad"], seed=2)
    f.set_control("pinned", "ears", "pin", parent="mum")
    changed = shape_edit(f, "mum", "ears", (1.2, 1.2, 1.2))
    who = {c["member"]: c["traits"] for c in changed}
    assert who["mum"] == ["ears"] and who["kid"] == ["ears"] and who["pinned"] == ["ears"]
    assert np.array_equal(f.resolve()["pinned"]["values"]["ears"], f.resolve()["mum"]["values"]["ears"])


def test_shape_edit_survives_age_and_refuses_nonsense(sp):
    f = fam(sp)
    f.set_modifiers("kid", age=8)
    shape_edit(f, "kid", "jaw_chin", (1.1, 1.0, 1.0))
    assert f.summary("kid")["height_m"] < 1.4
    with pytest.raises(ValueError):
        shape_edit(f, "kid", "tail", (1, 1, 1))
    with pytest.raises(ValueError):
        shape_edit(f, "kid", "lips", (0.0, 1, 1))


def test_presets_apply_edits_and_sliders(sp):
    assert {"strong_jaw", "button_nose", "athlete", "frail"} <= set(presets())
    for name, p in presets().items():
        for e in p.get("edits", []):
            assert e["region"] in sp.masks, (name, e["region"])
    f = fam(sp)
    apply_preset(f, "kid", "strong_jaw")
    assert f.resolve()["kid"]["status"]["jaw_chin"]["source"] == "override"
    apply_preset(f, "kid", "athlete", amount=0.5)
    assert f.members["kid"].modifiers == {"fitness": 0.45, "weight": -0.1}
    with pytest.raises(ValueError):
        apply_preset(f, "kid", "no_such_preset")


def test_batch_of_strangers_follows_ranges_and_seeds(sp):
    f = Family(sp)
    names = add_batch(f, 6, seed=4, ranges={"height": [1.6, 1.9], "age": [20, 60], "sex": "either"})
    assert names == [f"bg{i:03d}" for i in range(1, 7)]
    for n in names:
        s = f.summary(n)
        assert 1.6 <= s["adult_height_m"] <= 1.9
        assert 20 <= s["modifiers"]["age"] <= 60 and s["modifiers"]["sex"] in (-1.0, 1.0)
    bodies = [f.body(n) for n in names]
    assert min(np.abs(a - b).max() for i, a in enumerate(bodies) for b in bodies[i + 1 :]) > 1e-3
    g = Family(sp)
    add_batch(g, 6, seed=4, ranges={"height": [1.6, 1.9], "age": [20, 60], "sex": "either"})
    assert np.array_equal(g.body("bg003"), f.body("bg003"))
    more = add_batch(f, 2, seed=9)
    assert more == ["bg007", "bg008"]  # names never collide
    with pytest.raises(ValueError):
        add_batch(f, 1, ranges={"charisma": [0, 1]})


def test_batch_of_siblings(sp):
    f = fam(sp)
    names = add_batch(f, 4, seed=10, parents=["mum", "dad"], prefix="sib", ranges={"age": [6, 12]})
    for i, n in enumerate(names):
        assert f.members[n].parents == ["mum", "dad"] and f.members[n].seed == 10 + i
        assert f.summary(n)["height_m"] < 1.65
        assert f.likeness(n)  # related


def test_member_mesh_is_fast_and_follows_edits(tmp_path):
    p = str(tmp_path / "fam")
    run("family_create", path=p)
    run("family_add_founder", path=p, member="mum", demo_seed=1)
    run("family_add_founder", path=p, member="dad", demo_seed=2)
    run("family_add_child", path=p, member="kid", parents="mum,dad")
    a = member_mesh(p, "kid")
    run("family_shape_edit", path=p, member="kid", region="ears", scale=[1.3, 1.3, 1.3])
    t = time.perf_counter()
    b = member_mesh(p, "kid")
    reload_s = time.perf_counter() - t
    assert np.array_equal(a["faces"], b["faces"])
    assert np.abs(a["points"] - b["points"]).max() > 1e-3
    t = time.perf_counter()
    member_mesh(p, "kid")
    assert time.perf_counter() - t < reload_s + 0.05  # cached call is no slower than a reload
    out = run("family_member_mesh", path=p, member="kid")
    assert len(out["points"]) == len(a["points"]) and len(out["faces"]) == len(a["faces"])


def test_phase4_commands(tmp_path):
    p = str(tmp_path / "fam")
    run("family_create", path=p)
    run("family_add_founder", path=p, member="mum", demo_seed=1)
    out = run("family_apply_preset", path=p, member="mum", preset="high_cheekbones")
    assert out["changed"][0]["member"] == "mum"
    b = run("family_batch", path=p, count=3, seed=1, parents="mum", prefix="kid", ranges={"age": [3, 9]})
    assert b["members"] == ["kid001", "kid002", "kid003"]
    assert [s["seed"] for s in b["summaries"]] == [1, 2, 3]
    assert set(run("family_presets")["presets"]) >= {"strong_jaw"}

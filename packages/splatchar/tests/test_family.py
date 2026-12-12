# SPDX-License-Identifier: GPL-3.0-or-later
"""Family traits: region inheritance, heritability, resemblance, pins, freezes, signatures, live links."""

from __future__ import annotations

import numpy as np
import pytest

from splatchar.commands import run
from splatchar.family import Family, Species, TraitSpec, gain, human_species, inherit_value, trait_rng
from splatchar.family.demo import demo_body, render_sheet
from splatchar.family.export import member_character, refit_joints
from splatchar.family.species import height_of


@pytest.fixture(scope="module")
def sp():
    return human_species()


def family(sp, n_kids=0, **kw) -> Family:
    f = Family(sp, "Test")
    f.add_founder("mum", demo_body(sp, 11, 1.63), skin_tone=(72, 12, 17), eye_colour=(55, -5, 5))
    f.add_founder("dad", demo_body(sp, 22, 1.86), skin_tone=(42, 15, 26), eye_colour=(30, 8, 25))
    for i in range(n_kids):
        f.add_child(f"kid{i}", ["mum", "dad"], seed=i, **kw)
    return f


# ----------------------------------------------------------------------------- species


def test_region_masks_partition_every_vertex(sp):
    total = sum(sp.masks.values())
    assert np.allclose(total, 1.0)
    for name in sp.shape_traits():
        assert sp.masks[name].min() >= 0
        assert sp.masks[name].sum() > 5, f"{name} covers almost nothing"


def test_region_masks_are_mirror_symmetric(sp):
    p = sp.base
    mirror = p * np.array([-1.0, 1.0, 1.0])
    # nearest mirrored vertex (the MHR mesh is symmetric up to float noise)
    d = ((p[:, None, :] - mirror[None, ::7, :]) ** 2).sum(-1)
    idx = d.argmin(0)  # for every 7th vertex, the vertex at its mirror position
    for name in ("eyes", "ears", "cheekbones", "nose_tip", "jaw_chin"):
        m = sp.masks[name]
        assert np.abs(m[::7] - m[idx]).max() < 0.15, name


def test_face_regions_sit_where_they_should(sp):
    def centre(name):
        w = sp.masks[name]
        return (sp.base * w[:, None]).sum(0) / w.sum()

    assert centre("nose_tip")[1] < centre("nose_bridge")[1]  # tip is further forward (-Y)
    assert centre("nose_tip")[2] > centre("philtrum")[2] > centre("lips")[2] > centre("jaw_chin")[2]
    assert centre("hairline")[2] > centre("brow")[2] > centre("eyes")[2]
    ears = sp.masks["ears"]
    assert np.abs(sp.base[ears > 0.5, 0]).min() > 0.06  # ears are at the sides


def test_decompose_compose_round_trip(sp):
    p = demo_body(sp, 5, 1.91)
    d = sp.decompose(p)
    back = sp.compose(d["height"][0], d["proportions"], {n: d["detail"] for n in sp.shape_traits()})
    q = p.copy()
    q[:, 2] -= q[:, 2].min()
    assert np.abs(back - q).max() < 1e-9
    assert abs(height_of(back) - 1.91) < 1e-9


# ----------------------------------------------------------------------------- the rule


def test_gain_curve():
    for h in (0.0, 0.5, 1.0):
        assert gain(0.0, h) == 0.0
        assert gain(1.0, h) == pytest.approx(1.0)
        assert gain(0.5, h) == pytest.approx(0.5 + 0.5 * h)
    assert gain(0.5, 0.7) > gain(0.5, 0.45)  # more heritable regions keep more of the parents
    s = np.linspace(0, 1, 21)
    assert np.all(np.diff([gain(x, 0.6) for x in s]) >= 0)


def test_rule_extremes():
    mum, dad = np.array([2.0]), np.array([4.0])

    def zero(r):
        return np.array([r.standard_normal()])

    v, _ = inherit_value([mum, dad], [1, 1], 0.0, 0.5, 1.0, 0.0, 0.0, trait_rng(1, "t"), zero)
    assert v[0] == pytest.approx(3.0)  # resemblance 1, no crossover: the plain mid-parent
    v, _ = inherit_value([mum, dad], [1, 1], 0.0, 0.5, 0.0, 0.0, 0.0, trait_rng(1, "t"), zero)
    assert v[0] == pytest.approx(0.0)  # resemblance 0: the species mean
    v, pick = inherit_value([mum, dad], [1, 1], 0.0, 0.5, 1.0, 0.0, 1.0, trait_rng(1, "t"), zero)
    assert v[0] == [2.0, 4.0][pick]  # full crossover: one parent's value
    v, _ = inherit_value([mum, dad], [1, 0], 0.0, 0.5, 1.0, 0.0, 0.0, trait_rng(1, "t"), zero)
    assert v[0] == pytest.approx(2.0)  # parent weight 0 contributes nothing


def test_heritable_regions_keep_more_and_vary_less():
    parents = [np.array([1.0]), np.array([1.0])]
    kept = {}
    for h in (0.45, 0.70):
        vals = [
            inherit_value(parents, [1, 1], 0.0, h, 0.5, 1.0, 0.5, trait_rng(s, "x"), lambda r: r.standard_normal(1))[0]
            for s in range(4000)
        ]
        kept[h] = (np.mean(vals), np.std(vals))
    assert kept[0.70][0] > kept[0.45][0]
    assert kept[0.70][1] < kept[0.45][1]


# ----------------------------------------------------------------------------- the family


def test_children_look_like_their_parents_not_strangers(sp):
    f = family(sp, n_kids=8)
    for i in range(4):
        f.add_founder(f"stranger{i}", demo_body(sp, 100 + i, 1.75))
    res = f.resolve()
    wins = total = 0
    for k in range(8):
        kid = res[f"kid{k}"]["values"]
        for r in sp.shape_traits():
            if r == "build":
                continue
            to_parents = min(f.region_distance(kid[r], res[p]["values"][r], r) for p in ("mum", "dad"))
            to_strangers = np.mean([f.region_distance(kid[r], res[f"stranger{i}"]["values"][r], r) for i in range(4)])
            wins += to_parents < to_strangers
            total += 1
    assert wins / total > 0.85, f"children closer to a parent than to strangers in only {wins}/{total} regions"


def test_siblings_differ_and_seeds_are_repeatable(sp):
    f = family(sp, n_kids=2)
    a, b = f.body("kid0"), f.body("kid1")
    assert np.abs(a - b).max() > 1e-3
    g = family(sp, n_kids=2)
    assert np.array_equal(g.body("kid0"), a)


def test_colours_and_height_inherit(sp):
    f = family(sp, n_kids=1, resemblance=1.0, variation=0.0)
    v = f.resolve()["kid0"]["values"]
    lo, hi = 1.63, 1.86
    assert lo <= v["height"][0] <= hi
    assert 42 <= v["skin_tone"][0] <= 72
    assert abs(height_of(f.body("kid0")) - v["height"][0]) < 1e-9


def test_child_mesh_does_not_tear_between_regions(sp):
    f = family(sp, n_kids=4)
    e = np.concatenate([sp.faces[:, [0, 1]], sp.faces[:, [1, 2]], sp.faces[:, [2, 0]]])

    def lengths(p):
        p = p / height_of(p)
        return np.linalg.norm(p[e[:, 0]] - p[e[:, 1]], axis=1)

    lm, ld = lengths(f.body("mum")), lengths(f.body("dad"))
    lo, hi = np.minimum(lm, ld), np.maximum(lm, ld)
    for k in range(4):
        lk = lengths(f.body(f"kid{k}"))
        out = np.maximum(lo * 0.7 - lk, lk - hi * 1.3) / hi
        assert np.mean(out > 0) < 0.01, "child edges far outside both parents' edge lengths"


def test_pin_follows_the_parent_and_freeze_does_not(sp):
    f = family(sp, n_kids=2)
    f.set_control("kid0", "nose_tip", "pin", parent="mum")
    f.set_control("kid1", "nose_tip", "freeze")
    frozen = f.resolve()["kid1"]["values"]["nose_tip"].copy()
    assert np.array_equal(f.resolve()["kid0"]["values"]["nose_tip"], f.resolve()["mum"]["values"]["nose_tip"])
    changed = f.set_value("mum", "nose_tip", f.species.decompose(demo_body(sp, 77))["detail"])
    who = {c["member"]: c["traits"] for c in changed}
    assert "nose_tip" in who["kid0"]  # pinned: follows mum live
    assert "kid1" not in who  # frozen: untouched
    assert np.array_equal(f.resolve()["kid0"]["values"]["nose_tip"], f.resolve()["mum"]["values"]["nose_tip"])
    assert np.array_equal(f.resolve()["kid1"]["values"]["nose_tip"], frozen)


def test_live_link_reaches_grandchildren_and_only_that_trait(sp):
    f = family(sp, n_kids=1)
    f.add_founder("inlaw", demo_body(sp, 44, 1.7))
    f.add_child("grandkid", ["kid0", "inlaw"], seed=9)
    before = {m: {k: v.copy() for k, v in r["values"].items()} for m, r in f.resolve().items()}
    changed = f.set_value("dad", "ears", f.species.decompose(demo_body(sp, 55))["detail"])
    who = {c["member"]: c["traits"] for c in changed}
    assert who["dad"] == ["ears"]
    assert who["kid0"] == ["ears"]
    assert who["grandkid"] == ["ears"]
    assert "inlaw" not in who and "mum" not in who
    after = f.resolve()
    assert np.array_equal(after["grandkid"]["values"]["nose_tip"], before["grandkid"]["nose_tip"])


def test_new_founders_do_not_reshuffle_existing_children(sp):
    f = family(sp, n_kids=2)
    a = f.body("kid0").copy()
    f.add_founder("inlaw", demo_body(sp, 44, 1.7))
    f.set_body("dad", demo_body(sp, 22, 1.86))  # same body again
    assert np.array_equal(f.body("kid0"), a)


def test_override_wins_and_inherit_restores(sp):
    f = family(sp, n_kids=1)
    orig = f.resolve()["kid0"]["values"]["eye_colour"].copy()
    f.set_control("kid0", "eye_colour", "override", value=[20, 0, 30])
    assert np.allclose(f.resolve()["kid0"]["values"]["eye_colour"], [20, 0, 30])
    assert f.resolve()["kid0"]["status"]["eye_colour"]["source"] == "override"
    f.set_control("kid0", "eye_colour", "inherit")
    assert np.array_equal(f.resolve()["kid0"]["values"]["eye_colour"], orig)


def test_signature_trait_is_shared_by_descendants_only(sp):
    f = family(sp, n_kids=3)
    f.add_founder("inlaw", demo_body(sp, 44, 1.7))
    f.add_child("grandkid", ["kid0", "inlaw"], seed=9)
    f.set_signature("nose_bridge", "dad")
    res = f.resolve()
    dad_nose = res["dad"]["values"]["nose_bridge"]
    for m in ("kid0", "kid1", "kid2", "grandkid"):
        assert np.array_equal(res[m]["values"]["nose_bridge"], dad_nose)
        assert res[m]["status"]["nose_bridge"] == {"source": "signature", "from": "dad"}
    assert not np.array_equal(res["inlaw"]["values"]["nose_bridge"], dad_nose)


def test_other_traits_do_not_reshuffle_when_one_control_changes(sp):
    f = family(sp, n_kids=1)
    before = {k: v.copy() for k, v in f.resolve()["kid0"]["values"].items()}
    f.set_control("kid0", "lips", "pin", parent="dad")
    after = f.resolve()["kid0"]["values"]
    for k in before:
        if k != "lips":
            assert np.array_equal(before[k], after[k]), k


def test_save_and_load_round_trip(sp, tmp_path):
    f = family(sp, n_kids=2)
    f.set_control("kid0", "nose_tip", "pin", parent="mum")
    f.set_control("kid1", "jaw_chin", "freeze")
    f.set_signature("ears", "dad")
    f.save(tmp_path / "fam")
    g = Family.load(tmp_path / "fam")
    for m in f.members:
        assert np.allclose(f.body(m), g.body(m))
        assert f.resolve()[m]["status"] == g.resolve()[m]["status"]


def test_bad_edits_are_refused(sp):
    f = family(sp)
    with pytest.raises(ValueError):
        f.add_child("x", ["nobody"])
    with pytest.raises(ValueError):
        f.add_founder("mum")
    f.add_child("kid", ["mum", "dad"])
    with pytest.raises(ValueError):
        f.set_control("kid", "nose_tip", "pin", parent="kid")
    with pytest.raises(ValueError):
        f.set_control("mum", "nose_tip", "freeze")
    with pytest.raises(ValueError):
        f.add_founder("ok", demo_body(sp, 1)[:100])


# ----------------------------------------------------------------------------- export


def test_refit_joints_follows_a_uniform_scale(sp):
    rig = sp.rig
    s = 0.6
    bind = refit_joints(rig["bind"], rig["parents"], rig["joint_indices"], rig["joint_weights"], sp.base, sp.base * s)
    head = rig["joints"].index("c_head")
    assert np.allclose(bind[head, :3, 3], rig["bind"][head, :3, 3] * s, atol=0.03)
    assert np.allclose(bind[:, :3, :3], rig["bind"][:, :3, :3])


def test_member_becomes_a_valid_character_package(sp, tmp_path):
    from splatchar.package import publish
    from splatchar.validate import validate_path

    f = family(sp, n_kids=1)
    ch = member_character(f, "kid0")
    assert abs(ch.measurements["height_cm"] / 100 - f.resolve()["kid0"]["values"]["height"][0]) < 1e-3
    pub = publish(ch, tmp_path)
    issues = validate_path(pub.path)
    assert not [i for i in issues if i.severity == "error"], issues


# ----------------------------------------------------------------------------- any species, discrete traits


def grid_species() -> Species:
    n = 6
    x, z = np.meshgrid(np.linspace(-0.5, 0.5, n), np.linspace(0, 1.0, n))
    base = np.stack([x.ravel(), np.zeros(n * n), z.ravel()], 1)
    faces = []
    for i in range(n - 1):
        for j in range(n - 1):
            a = i * n + j
            faces += [[a, a + 1, a + n], [a + 1, a + n + 1, a + n]]
    top = (base[:, 2] > 0.5).astype(float)
    traits = {
        "crown": TraitSpec("crown", "shape", 0.6),
        "trunk": TraitSpec("trunk", "shape", 0.4),
        "proportions": TraitSpec("proportions", "proportions", 0.7),
        "height": TraitSpec("height", "height", 0.8, mean=1.0, sigma=0.05),
        "pattern": TraitSpec("pattern", "choice", 0.9, options=("bands", "spots", "plain")),
        "plate_seed": TraitSpec("plate_seed", "seed", 0.8),
        "glow": TraitSpec("glow", "scalar", 0.5, mean=0.5, sigma=0.2, low=0.0, high=1.0),
    }
    masks = {"crown": top, "trunk": 1 - top}
    return Species("grid", base, np.array(faces), traits, masks, np.ones((1, n * n)), ["all"])


def test_any_species_inherits_choices_and_seeds():
    g = grid_species()
    f = Family(g, "Aliens")
    a = g.base.copy()
    a[:, 1] += 0.05 * (g.base[:, 2] > 0.5)
    f.add_founder("p1", a, pattern="spots", plate_seed=1234, glow=0.9)
    f.add_founder("p2", g.base.copy(), pattern="bands", plate_seed=98765, glow=0.1)
    seen, mutated = set(), 0
    for s in range(60):
        f.add_child(f"c{s}", ["p1", "p2"], seed=s, variation=1.0)
    res = f.resolve()
    for s in range(60):
        v, st = res[f"c{s}"]["values"], res[f"c{s}"]["status"]
        seen.add(str(v["pattern"]))
        if st["plate_seed"]["source"] == "mutation":
            mutated += 1
        else:
            assert int(v["plate_seed"]) in (1234, 98765)
        assert 0.0 <= v["glow"][0] <= 1.0
    assert {"spots", "bands"} <= seen
    assert 0 < mutated < 30  # seeds mostly inherited, sometimes new
    with pytest.raises(ValueError):
        f.set_control("c0", "pattern", "override", value="stripes")


# ----------------------------------------------------------------------------- commands


def test_commands_end_to_end(tmp_path):
    p = str(tmp_path / "fam")
    run("family_create", path=p, name="Cmd")
    run("family_add_founder", path=p, member="mum", demo_seed=11, height=1.63, traits={"skin_tone": [72, 12, 17]})
    run("family_add_founder", path=p, member="dad", demo_seed=22, height=1.86)
    kid = run("family_add_child", path=p, member="kid", parents="mum,dad", seed=3)
    assert set(kid["likeness"]) >= {"nose_tip", "ears"}
    r = run("family_set_trait", path=p, member="kid", trait="nose_tip", mode="pin", parent="mum")
    assert r["status"] == {"source": "pin", "parent": "mum"}
    run("family_add_child", path=p, member="grandkid", parents="kid", seed=1)
    r = run("family_set_trait", path=p, member="mum", trait="skin_tone", value="[60, 10, 15]")
    assert {c["member"] for c in r["changed"]} == {"mum", "kid", "grandkid"}
    r = run("family_set_member", path=p, member="kid", seed=4)
    assert {c["member"] for c in r["changed"]} == {"kid", "grandkid"}
    r = run("family_set_signature", path=p, trait="ears", source="dad")
    assert r["signature"] == {"ears": "dad"}
    whole = run("family_resolve", path=p)
    assert whole["order"].index("grandkid") > whole["order"].index("kid")
    obj = tmp_path / "kid.obj"
    out = run("family_export_member", path=p, member="kid", out_obj=str(obj))
    assert obj.is_file() and out["height_m"] > 1.5
    png = tmp_path / "sheet.png"
    run("family_render", path=p, out_png=str(png), size=64)
    assert png.stat().st_size > 1000


def test_render_sheet_shows_every_member(sp, tmp_path):
    f = family(sp, n_kids=1)
    out = render_sheet(f, tmp_path / "s.png", size=48)
    assert out["rows"] == ["mum", "dad", "kid0"]

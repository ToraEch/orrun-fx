# SPDX-License-Identifier: GPL-3.0-or-later
"""Outfits: spec, pattern drafting, placement in layers, the plain-English parser and the commands."""

from __future__ import annotations

import math

import numpy as np
import pytest

from orrunfx.cloth.describe import parse_outfit
from orrunfx.cloth.outfit import Outfit, OutfitError, build, clearance, dress, frame, Body
from orrunfx.cloth.pattern import build_garment, euler_from_matrix, euler_matrix, mesh_panel, place
from orrunfx.core.commands import CommandError, Engine
from orrunfx.scene.scene import Scene

FULL = {
    "resolution": 0.05,
    "pieces": [
        {"kind": "skirt", "length": "ankle"},
        {"kind": "top", "length": "hip", "sleeves": "long"},
        {"kind": "belt", "items": [{"kind": "pouch"}, {"kind": "sheath"}, {"kind": "canteen"}]},
        {"kind": "cape", "length": "knee"},
    ],
}


# -- pattern helpers ------------------------------------------------------------------------
def test_euler_from_matrix_inverts_euler_matrix():
    rng = np.random.default_rng(0)
    for _ in range(50):
        a = rng.uniform(-170, 170, 3)
        a[1] = rng.uniform(-85, 85)
        back = euler_from_matrix(euler_matrix(a))
        assert np.allclose(euler_matrix(back), euler_matrix(a), atol=1e-9)


@pytest.mark.parametrize("apex", [None, 2.0])
def test_wrapping_does_not_stretch_the_panel(apex):
    outline = [(-0.3, 0.0), (0.3, 0.0), (0.25, 0.6), (-0.25, 0.6)]
    m = mesh_panel(outline, 0.04)
    x = place(m.uv, (0, 0, 0), (0, 0, 0), 0.25, apex)
    e = np.concatenate([m.triangles[:, [0, 1]], m.triangles[:, [1, 2]], m.triangles[:, [2, 0]]])
    flat = np.linalg.norm(m.uv[e[:, 0]] - m.uv[e[:, 1]], axis=1)
    rolled = np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1)
    # chords of a curve are a little shorter than the arc; nothing gets longer
    assert np.all(rolled <= flat + 1e-9)
    assert np.all(rolled > 0.97 * flat)


def test_cone_wrap_puts_the_hem_on_a_wider_circle():
    apex = 0.5 + 0.2 * 0.5 / 0.1  # where the sides of this trapezoid meet
    pts = np.array([[0.0, 0.0], [0.0, 0.5], [0.3, 0.0], [0.2, 0.5]])
    x = place(pts, (0, 0, 0), (0, 0, 0), 0.3, apex)
    r = np.hypot(x[:, 0], x[:, 2] + 0.3)  # distance from the axis, 0.3 behind the panel's centre
    assert r[0] == pytest.approx(0.3)
    assert r[1] == pytest.approx(0.3 * (apex - 0.5) / apex)
    # a side is a line through the apex, so both its ends sit at the same angle around the axis
    ang = np.arctan2(x[:, 0], x[:, 2] + 0.3)
    assert ang[2] == pytest.approx(ang[3])
    with pytest.raises(ValueError):
        place(pts, (0, 0, 0), (0, 0, 0), 0.3, 0.2)  # a radius beyond the apex distance


# -- mannequin and spec -------------------------------------------------------------------------
def test_mannequin_parts_do_not_overlap():
    f = frame(Body())
    corners = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
    boxes = [(n, np.asarray(c), np.asarray(he), euler_matrix(r)) for n, c, he, r in f.parts]
    for a, ca, ha, ra in boxes:
        # sample each box's surface and check no point lies inside another box
        pts = (np.random.default_rng(1).uniform(-1, 1, (400, 3)) * ha)
        pts = np.concatenate([pts, corners * ha]) @ ra.T + ca
        for b, cb, hb, rb in boxes:
            if a == b:
                continue
            local = (pts - cb) @ rb
            assert not np.any(np.all(np.abs(local) < hb - 1e-6, axis=1)), f"{a} overlaps {b}"


def test_mannequin_scales_with_height():
    short, tall = frame(Body(height=1.5)), frame(Body(height=2.0))
    assert tall.z_shoulder > short.z_shoulder + 0.3
    assert tall.arm_len > short.arm_len


def test_spec_round_trips_and_rejects_unknowns():
    o = Outfit.from_dict(FULL)
    assert Outfit.from_dict(o.to_dict()).to_dict() == o.to_dict()
    with pytest.raises(OutfitError, match="unknown field"):
        Outfit.from_dict({"pieces": [{"kind": "top", "colour": "red"}]})
    with pytest.raises(OutfitError, match="unknown piece kind"):
        Outfit.from_dict({"pieces": [{"kind": "hat"}]})
    with pytest.raises(OutfitError, match="sheet material"):
        Outfit.from_dict({"pieces": [{"kind": "top", "material": "chainmail"}]})
    with pytest.raises(OutfitError, match="belt"):
        Outfit.from_dict({"pieces": [{"kind": "top", "items": [{"kind": "pouch"}]}]})
    with pytest.raises(OutfitError, match="one top"):
        Outfit.from_dict({"pieces": [{"kind": "top"}, {"kind": "top"}]})


# -- drafting -------------------------------------------------------------------------------
def test_full_outfit_drafts_sews_and_starts_clear():
    s = Scene()
    summary = dress(s, Outfit.from_dict(FULL))
    assert summary["garments"] == ["character_skirt", "character_top", "character_belt", "character_cape"]
    assert {"character_buckle", "character_pouch0", "character_sheath1", "character_canteen2"} <= set(summary["hardware"])
    c = clearance(s)
    assert c["inside"] == []  # no cloth starts inside the body
    assert c["closest"] > 0.01  # layers start at least a centimetre apart
    for g in s.garments:
        gm = build_garment(g.panels, g.seams, g.resolution)
        assert np.isfinite(gm.positions).all()
    assert any(r == {"source": "anim", "target": "cloth", "mode": "one_way"} for r in s.coupling)


def test_sleeve_caps_match_the_armholes():
    s = Scene()
    dress(s, Outfit.from_dict({"pieces": [{"kind": "top", "sleeves": "long"}]}))
    top = s.garments[0]
    panels = {p.name: np.asarray(p.outline) for p in top.panels}

    def edge_len(pn, e):
        o = panels[pn]
        return float(np.linalg.norm(o[(e + 1) % len(o)] - o[e]))

    for seam in top.seams:
        if seam.a.startswith("sleeve") and seam.b in ("front", "back"):
            assert edge_len(seam.a, seam.a_edge) == pytest.approx(edge_len(seam.b, seam.b_edge), rel=0.02)
        assert edge_len(seam.a, seam.a_edge) == pytest.approx(edge_len(seam.b, seam.b_edge), rel=0.06)


def test_seams_join_the_nearer_ends():
    s = Scene()
    dress(s, Outfit.from_dict({"pieces": [{"kind": "top", "length": "knee"}]}))
    g = s.garments[0]
    gm = build_garment(g.panels, g.seams, g.resolution)
    # every seam pair starts closer than the garment is wide: no seam is sewn crossed
    d = np.linalg.norm(gm.positions[gm.seam_pairs[:, 0]] - gm.positions[gm.seam_pairs[:, 1]], axis=1)
    assert d.max() < 0.45


@pytest.mark.parametrize("length", ["hip", "knee", "ankle"])
def test_top_length_sets_the_hem(length):
    s = Scene()
    dress(s, Outfit.from_dict({"pieces": [{"kind": "top", "length": length, "sleeves": "none"}]}))
    f = frame(Body())
    gm = build_garment(s.garments[0].panels, s.garments[0].seams, 0.05)
    # the cut adds half the body's depth to go over the shoulder, so the hem starts that much low
    assert gm.positions[:, 2].min() == pytest.approx(max(f.hem_z(length) - f.torso[1], 0.03), abs=0.03)


def test_belt_shrinks_to_the_waist_and_buckle_sits_in_front():
    s = Scene()
    dress(s, Outfit.from_dict({"pieces": [{"kind": "top"}, {"kind": "belt", "buckle": "steel"}]}))
    belt = next(g for g in s.garments if g.name.endswith("belt"))
    f = frame(Body())
    cut = belt.panels[0].outline[1][0] * 2
    worn = cut * belt.shrink_weft
    assert worn == pytest.approx(4 * sum(f.waist) + 0.25, rel=0.01)
    assert belt.shrink_warp == 1.0 and belt.seams == []  # the buckle closes it
    buckle = next(h for h in s.hardware if h.name.endswith("buckle"))
    assert buckle.position[1] < -0.2 and buckle.material == "steel"
    ties = [a for a in s.attachments if a.target == buckle.name]
    assert {a.where for a in ties} == {"band:1", "band:3"}


def test_belt_without_buckle_is_sewn_closed():
    s = Scene()
    dress(s, Outfit.from_dict({"pieces": [{"kind": "belt", "buckle": None, "material": "silk"}]}))
    assert len(s.garments[0].seams) == 1


def test_skirt_waist_is_gathered_onto_the_waist():
    s = Scene()
    dress(s, Outfit.from_dict({"pieces": [{"kind": "skirt"}]}))
    pins = [a for a in s.attachments if a.object.endswith("skirt")]
    assert pins and all(a.target == "character_waist" and 0.5 < a.gather < 1.0 for a in pins)


def test_items_go_to_distinct_places_and_sides():
    s = Scene()
    spec = {"pieces": [{"kind": "belt", "items": [{"kind": "pouch", "side": "left"}, {"kind": "sheath", "side": "right"}]}]}
    dress(s, Outfit.from_dict(spec))
    pouch = next(h for h in s.hardware if "pouch" in h.name)
    sheath = next(h for h in s.hardware if "sheath" in h.name)
    assert pouch.position[0] > 0.1 and sheath.position[0] < -0.1  # the character's left is +x
    assert all(any(a.target == h.name for a in s.attachments) for h in (pouch, sheath))


def test_too_many_items_is_an_error():
    with pytest.raises(OutfitError):
        Outfit.from_dict({"pieces": [{"kind": "belt", "items": [{"kind": "pouch"}] * 6}]})


def test_dress_replaces_an_outfit_of_the_same_name():
    s = Scene()
    dress(s, Outfit.from_dict({"pieces": [{"kind": "top"}, {"kind": "cape"}]}))
    dress(s, Outfit.from_dict({"pieces": [{"kind": "skirt"}]}))
    assert [g.name for g in s.garments] == ["character_skirt"]
    assert all(a.object == "character_skirt" for a in s.attachments)


def test_sway_motion_moves_every_body_part_together():
    boxes, _ = build(Outfit.from_dict({"motion": "sway", "pieces": [{"kind": "top"}]}))
    from orrunfx.solvers.animated import sample

    for b in boxes:
        assert len(b.keys) > 1
    t = 1.6
    torso = next(b for b in boxes if b.name.endswith("torso"))
    arm = next(b for b in boxes if b.name.endswith("upper_arm_l"))
    d0 = np.subtract(sample(arm, 0.0)[0], sample(torso, 0.0)[0])
    d1 = np.subtract(sample(arm, t)[0], sample(torso, t)[0])
    assert np.linalg.norm(d0) == pytest.approx(np.linalg.norm(d1), abs=1e-9)  # rigid: distances kept


# -- plain English ------------------------------------------------------------------------------
def test_parse_a_full_sentence():
    o, r = parse_outfit("a knee-length linen tunic with long sleeves, a leather belt with a brass buckle, "
                        "a pouch and a knife, and a wool cloak")  # fmt: skip
    kinds = [p.kind for p in o.pieces]
    assert kinds == ["top", "belt", "cape"]
    top, belt, cape = o.pieces
    assert (top.length, top.sleeves, top.material) == ("knee", "long", "linen")
    assert (belt.material, belt.buckle) == ("leather", "brass")
    assert [i.kind for i in belt.items] == ["pouch", "sheath"]
    assert cape.material == "wool"
    assert r["ignored"] == []


@pytest.mark.parametrize(
    "text,check",
    [
        ("a long silk dress, sleeveless, v-neck", lambda o: (o.pieces[0].length, o.pieces[0].sleeves, o.pieces[0].neckline) == ("ankle", "none", "v")),
        ("short-sleeved cotton shirt", lambda o: o.pieces[0].sleeves == "short" and o.pieces[0].material == "cotton"),
        ("a flared ankle-length skirt", lambda o: o.pieces[0].kind == "skirt" and o.pieces[0].length == "ankle" and o.pieces[0].fit == "loose"),
        ("a silk sash", lambda o: o.pieces[0].kind == "belt" and o.pieces[0].buckle is None),
        ("a tunic and a canteen on the left", lambda o: o.pieces[1].items[0].side == "left"),
        ("a robe with a boat neck", lambda o: o.pieces[0].neckline == "boat" and o.pieces[0].length == "ankle"),
    ],
)
def test_parse_variants(text, check):
    o, _ = parse_outfit(text)
    assert check(o)


def test_parse_reports_what_it_could_not_use():
    o, r = parse_outfit("a tunic, leather boots and a feathered hat")
    assert "boots" in r["ignored"] and "hat" in r["ignored"]
    assert any("not supported" in n for n in r["notes"])


def test_parse_adds_a_belt_for_items():
    o, r = parse_outfit("a dress and a pouch")
    assert [p.kind for p in o.pieces] == ["top", "belt"]
    assert any("belt" in n for n in r["notes"])


def test_parse_without_a_garment_is_an_error():
    with pytest.raises(ValueError, match="no garment"):
        parse_outfit("something nice")


# -- commands ---------------------------------------------------------------------------------
def test_dress_command_from_a_sentence_and_undo():
    e = Engine()
    r = e.dress("a hip-length wool tunic with short sleeves and a cloak", name="kestrel")
    assert r["garments"] == ["kestrel_top", "kestrel_cape"]
    assert "kestrel_torso" in r["body"]
    assert e.scene.find("kestrel_top") is not None
    e.undo()
    assert e.scene.garments == []


def test_dress_command_from_a_spec_and_plan_outfit():
    e = Engine()
    plan = e.plan_outfit("a knee-length dress")
    plan["outfit"]["pieces"][0]["sleeves"] = "none"
    r = e.dress(outfit=plan["outfit"], resolution=0.05)
    assert r["outfit"]["pieces"][0]["sleeves"] == "none"
    assert r["outfit"]["resolution"] == 0.05


def test_dress_command_errors_leave_the_scene_alone():
    e = Engine()
    e.dress("a tunic")
    before = e.scene.to_dict()
    with pytest.raises(CommandError):
        e.dress(outfit={"pieces": [{"kind": "top", "length": "elbow"}]})
    with pytest.raises(CommandError):
        e.dress("")
    assert e.scene.to_dict() == before


def test_scene_with_an_outfit_saves_and_loads(tmp_path):
    e = Engine()
    e.dress("a skirt and a belt with a pouch")
    path = tmp_path / "outfit.json"
    e.scene.save(path)
    back = Scene.load(path)
    assert back.to_dict() == e.scene.to_dict()
    assert any(a.gather != 1.0 for a in back.attachments)
    assert any(p.cone_apex for g in back.garments for p in g.panels)


def test_vbd_builds_an_outfit():
    # without ZOZO the VBD backend takes the same scene (gathering and shrinking are applied at the start)
    from orrunfx.core.simulation import Simulation

    s = Scene()
    s.settings.cloth_backend = "vbd"
    dress(s, Outfit.from_dict({"resolution": 0.06, "pieces": [{"kind": "top", "sleeves": "none"}, {"kind": "belt"}]}))
    sim = Simulation(s)
    sim.step(1)
    assert np.isfinite(sim.solvers["cloth"].positions()).all()
    assert math.isfinite(sim.stats()["cloth"]["objects"]["character_top"]["max_stretch"])

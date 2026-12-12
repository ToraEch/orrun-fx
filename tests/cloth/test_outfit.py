# SPDX-License-Identifier: GPL-3.0-or-later
"""Outfits: spec, pattern drafting, placement in layers, the plain-English parser and the commands."""

from __future__ import annotations

import math

import numpy as np
import pytest

from orrunfx.cloth.describe import parse_outfit
from orrunfx.cloth.outfit import Body, Outfit, OutfitError, Piece, build, clearance, dress, frame, outfit_schema
from orrunfx.cloth.pattern import GAP_AT_SEAM, build_garment, euler_from_matrix, euler_matrix, mesh_panel, place, ring_points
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


def test_ring_lays_a_row_along_it_by_arc_length():
    ring = (0.1, 0.0, 0.08, 0.09, 180.0, 360.0)
    u = np.linspace(0.0, 0.2, 41)
    xy = ring_points(u, 0.0, 0.2, ring)
    # the ends stop just short of the ring's sides, where the seams are
    assert xy[0, 0] == pytest.approx(0.02, abs=GAP_AT_SEAM + 1e-3) and abs(xy[0, 1]) < 0.01
    assert xy[-1, 0] == pytest.approx(0.18, abs=GAP_AT_SEAM + 1e-3)
    assert np.all(xy[1:-1, 1] < 0)  # 180 to 360 degrees goes round the front (-y)
    steps = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    assert steps.std() < 0.1 * steps.mean()  # evenly spaced: laid by length, not by angle


def test_a_longer_row_takes_a_deeper_ring_with_the_sides_in_place():
    ring = (0.0, 0.0, 0.1, 0.1, 0.0, 180.0)
    short = ring_points(np.linspace(0, 0.3, 31), 0.0, 0.3, ring)
    long = ring_points(np.linspace(0, 0.6, 31), 0.0, 0.6, ring)
    assert long[:, 1].max() > 1.5 * short[:, 1].max()
    assert np.allclose(long[[0, -1], 0], short[[0, -1], 0], atol=0.01)
    arc = np.linalg.norm(np.diff(long, axis=0), axis=1).sum()
    assert arc == pytest.approx(0.6 - 2 * GAP_AT_SEAM, rel=0.02)  # not stretched


def test_a_lead_lays_the_start_of_a_row_in_towards_the_centre():
    ring = (0.0, 0.0, 0.2, 0.12, 270.0, 360.0, 0.95, 0.0)
    xy = ring_points(np.linspace(0, 0.4, 41), 0.0, 0.4, ring)
    assert abs(xy[0, 0]) < 0.01 and xy[0, 1] > -0.03  # starts near the middle
    assert xy[5, 0] == pytest.approx(0.0, abs=0.01) and xy[5, 1] < xy[0, 1]  # runs straight out to the front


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


def test_belt_shrinks_to_the_waist_and_is_threaded_through_its_buckle():
    from orrunfx.cloth.hardware import opening

    s = Scene()
    dress(s, Outfit.from_dict({"pieces": [{"kind": "top"}, {"kind": "belt", "buckle": "steel"}]}))
    belt = next(g for g in s.garments if g.name.endswith("belt"))
    f = frame(Body())
    cut = belt.panels[0].outline[1][0] * 2
    worn = (cut - 0.07) * belt.shrink_weft  # once round, without the 7 cm tail past the buckle
    assert worn == pytest.approx(4 * sum(f.waist) + 0.25, rel=0.01)
    assert belt.shrink_warp == 1.0 and belt.seams == []  # the buckle closes it
    buckle = next(h for h in s.hardware if h.name.endswith("buckle"))
    assert buckle.position[1] < -0.2 and buckle.material == "steel" and buckle.shape == "frame"
    ties = [a for a in s.attachments if a.target == buckle.name]
    assert [a.where for a in ties] == ["band:3"]  # the tied end; the prong through the band's hole holds the rest
    assert buckle.prong > 0 and len(belt.panels[0].holes) == 1
    # the band where it crosses the buckle's plane is inside the frame's opening: the tail, threaded
    line = np.array(belt.panels[0].path)
    x = line[:, 0] - buckle.position[0]
    k = [i for i in np.nonzero(np.diff(np.sign(x)))[0] if line[i, 1] < f.cy]
    assert len(k) == 1  # the band crosses the buckle's plane once at the front: through it
    w = x[k[0]] / (x[k[0]] - x[k[0] + 1])
    y = line[k[0], 1] * (1 - w) + line[k[0] + 1, 1] * w
    z_lo, z_hi = belt.panels[0].position[2], belt.panels[0].position[2] + belt.panels[0].outline[2][1]
    m = euler_matrix(buckle.rotation)
    local = (np.array([[0.0, y, z_lo], [0.0, y, z_hi]]) + (buckle.position[0], 0, 0) - np.asarray(buckle.position)) @ m
    (xr, yr), (xr2, _) = opening(buckle)  # the slot either side of the prong
    xr = (xr[0], xr2[1])
    assert np.all((local[:, 0] > xr[0]) & (local[:, 0] < xr[1]) & (local[:, 1] > yr[0]) & (local[:, 1] < yr[1]))
    gm = build_garment(belt.panels, belt.seams, belt.resolution)
    tail = gm.positions[gm.rest[:, 0] > gm.rest[:, 0].max() - 0.05]
    end = gm.positions[gm.rest[:, 0] < gm.rest[:, 0].min() + 0.05]
    r = lambda x: np.hypot(x[:, 0] - f.cx, x[:, 1] - f.cy)  # noqa: E731
    assert r(tail).min() > r(end).max() + 0.005  # the tail lies over the tied end, clear of it
    # the hole is laid round the prong, clear of it on every side
    hu, hv, size = belt.panels[0].holes[0]
    rim = gm.positions[np.max(np.abs(gm.rest - (hu - gm.rest[:, 0].min() + belt.panels[0].outline[0][0], hv)), axis=1)
                       < size / 2 + 1e-6]  # fmt: skip
    assert len(rim) == 12
    rim_local = (rim - np.asarray(buckle.position)) @ m
    assert abs(rim_local[:, 0].mean()) < 1e-3 and abs(rim_local[:, 2].mean()) < 1e-3  # centred on the prong
    assert np.abs(rim_local[:, 0]).min() < size / 2 + 1e-4 and np.abs(rim_local[:, 0]).max() > buckle.prong / 2 + 0.001
    assert np.all((rim_local[:, 1] > yr[0]) & (rim_local[:, 1] < yr[1]))  # inside the opening


def test_belt_without_buckle_is_sewn_closed():
    s = Scene()
    dress(s, Outfit.from_dict({"pieces": [{"kind": "belt", "buckle": None, "material": "silk"}]}))
    assert len(s.garments[0].seams) == 1


def test_skirt_waist_is_drawn_onto_the_waist():
    s = Scene()
    dress(s, Outfit.from_dict({"pieces": [{"kind": "skirt"}]}))
    pins = [a for a in s.attachments if a.object.endswith("skirt")]
    assert pins and all(a.target == "character_waist" and a.slide_to is not None for a in pins)
    f = frame(Body())
    xy = np.array([a.slide_to[:2] for a in pins])
    # every target sits just outside the waist box, and together they go all the way round
    outside = np.maximum(np.abs(xy[:, 0]) - f.waist[0], np.abs(xy[:, 1]) - f.waist[1])
    assert np.all((outside > 0.005) & (outside < 0.02))
    ang = np.degrees(np.arctan2(xy[:, 0], -xy[:, 1]))
    assert ang.min() < -80 and ang.max() > 80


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


# -- trousers, hoods, collars --------------------------------------------------------------------
def _start(spec):
    s = Scene()
    dress(s, Outfit.from_dict(spec))
    return s


def _seam_gaps(g):
    gm = build_garment(g.panels, g.seams, g.resolution)
    d = np.linalg.norm(gm.positions[gm.seam_pairs[:, 0]] - gm.positions[gm.seam_pairs[:, 1]], axis=1)
    return gm, {f"{s.a}:{s.a_edge}-{s.b}:{s.b_edge}": float(d[gm.seam_of_pair == i].max()) for i, s in enumerate(g.seams)}


def _inside(s, x, margin=0.0):
    hits = {}
    for b in s.animated_boxes:
        k = b.keys[0]
        m = euler_matrix(k.rotation)
        local = (x - np.asarray(k.position)) @ m
        n = int(np.all(np.abs(local) < np.asarray(b.half_extents) + margin, axis=1).sum())
        if n:
            hits[b.name] = n
    return hits


@pytest.mark.parametrize("length", ["thigh", "knee", "ankle"])
def test_trousers_start_sewn_around_each_leg_and_clear_of_the_body(length):
    s = _start({"resolution": 0.04, "pieces": [{"kind": "pants", "length": length}]})
    g = s.garments[0]
    assert sorted(p.name for p in g.panels) == ["back_l", "back_r", "front_l", "front_r"]
    gm, gaps = _seam_gaps(g)
    # every seam starts (almost) closed: the inseams between the legs, the crotch under the body
    assert max(gaps.values()) < 0.025, gaps
    assert not _inside(s, gm.positions)
    f = frame(Body())
    legs = gm.positions[gm.positions[:, 2] < f.z_crotch - 0.06]
    left = np.array([g.panels[i].name.endswith("_l") for i in gm.vertex_panel])[gm.positions[:, 2] < f.z_crotch - 0.06]
    assert np.all(legs[left, 0] > 0) and np.all(legs[~left, 0] < 0)  # each leg in its own tube
    hem = gm.positions[:, 2].min()
    assert hem == pytest.approx(f.hem_z(length), abs=0.02)


def test_trousers_rise_sets_the_waistband_height():
    tops = {}
    for rise in ("low", "mid", "high"):
        g = _start({"resolution": 0.05, "pieces": [{"kind": "pants", "length": "knee", "rise": rise}]}).garments[0]
        tops[rise] = build_garment(g.panels, g.seams, g.resolution).positions[:, 2].max()
    assert tops["low"] < tops["mid"] < tops["high"]


def test_trousers_rest_shape_is_the_flat_pattern_not_the_start_pose():
    # trousers start laid around the legs, which is not how the cloth was cut: the cloth adapters take
    # the flat pattern as the rest shape, so rings only tell where the cloth starts
    s = _start({"resolution": 0.05, "pieces": [{"kind": "pants"}]})
    assert all(p.rings for p in s.garments[0].panels)


def test_hood_and_collar_edges_match_the_neckline():
    for extra in ({"hood": True}, {"collar": "stand"}):
        g = _start({"resolution": 0.04, "pieces": [{"kind": "top", **extra}]}).garments[0]
        panels = {p.name: np.array(p.outline, float) for p in g.panels}
        new = [s for s in g.seams if s.a.startswith(("hood", "collar"))]
        assert new
        for sm in new:
            a, b = panels[sm.a], panels[sm.b]
            la = np.linalg.norm(a[(sm.a_edge + 1) % len(a)] - a[sm.a_edge])
            lb = np.linalg.norm(b[(sm.b_edge + 1) % len(b)] - b[sm.b_edge])
            assert la == pytest.approx(lb, abs=0.005), sm  # cut to the same length: nothing is eased in


def test_hood_and_collar_start_clear_and_the_hood_reaches_over_the_head():
    s = _start({"resolution": 0.04, "pieces": [{"kind": "top", "hood": True}]})
    g = s.garments[0]
    gm, _ = _seam_gaps(g)
    assert not _inside(s, gm.positions)
    head = next(b for b in s.animated_boxes if b.name.endswith("head"))
    assert gm.positions[:, 2].max() > head.keys[0].position[2] + head.half_extents[2]  # tall enough for the crown


@pytest.mark.parametrize(
    "piece,msg",
    [
        ({"kind": "top", "hood": True, "collar": "stand"}, "hood and a collar"),
        ({"kind": "cape", "hood": True}, "hoods and collars go on tops"),
        ({"kind": "pants", "length": "hip"}, "trousers: length"),
        ({"kind": "pants", "rise": "empire"}, "rise must be"),
        ({"kind": "top", "sleeve_fit": "puffy"}, "sleeve_fit must be"),
    ],
)
def test_new_fields_are_checked(piece, msg):
    with pytest.raises(OutfitError, match=msg):
        Outfit.from_dict({"pieces": [piece]})


def test_defaults_per_kind():
    assert Piece("pants").length == "ankle" and Piece("pants").rise == "mid"
    assert Piece("skirt").rise == "low" and Piece("top").length == "hip"


def test_schema_covers_every_field_and_accepts_what_from_dict_accepts():
    jsonschema = pytest.importorskip("jsonschema")
    sch = outfit_schema()
    piece_props = sch["properties"]["pieces"]["items"]["properties"]
    from dataclasses import fields

    assert {f.name for f in fields(Piece)} == set(piece_props)
    assert {f.name for f in fields(Body)} == set(sch["properties"]["body"]["properties"])
    spec = {
        "name": "kestrel", "resolution": 0.04, "motion": "sway",
        "pieces": [
            {"kind": "top", "hood": True, "sleeve_fit": "loose", "length": "thigh"},
            {"kind": "pants", "length": "ankle", "rise": "high", "fit": "fitted", "material": "denim"},
            {"kind": "belt", "items": [{"kind": "pouch", "side": "left"}]},
        ],
    }  # fmt: skip
    jsonschema.validate(spec, sch)
    Outfit.from_dict(spec)
    import json

    jsonschema.validate(json.loads(json.dumps(Outfit.from_dict(spec).to_dict())), sch)  # what we write back is valid too
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({"pieces": [{"kind": "hat"}]}, sch)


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
        ("a hooded cotton shirt and high-waisted denim trousers", lambda o: o.pieces[0].hood and (o.pieces[1].kind, o.pieces[1].rise, o.pieces[1].material) == ("pants", "high", "denim")),
        ("a linen tunic with a mandarin collar and loose sleeves", lambda o: o.pieces[0].collar == "stand" and o.pieces[0].sleeve_fit == "loose"),
        ("a hoodie and shorts", lambda o: o.pieces[0].hood and o.pieces[1].length == "thigh"),
        ("knee-length wool breeches", lambda o: (o.pieces[0].kind, o.pieces[0].length, o.pieces[0].material) == ("pants", "knee", "wool")),
        ("long trousers", lambda o: o.pieces[0].length == "ankle"),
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
    assert any(a.slide_to is not None for a in back.attachments)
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


def test_plan_outfit_returns_the_schema_to_fill():
    plan = Engine().plan_outfit("a hoodie and jeans")
    assert plan["schema"]["properties"]["pieces"]["items"]["properties"]["hood"]["type"] == "boolean"
    kinds = {p["kind"]: p for p in plan["outfit"]["pieces"]}
    assert kinds["top"]["hood"] and kinds["pants"]["material"] == "denim"

# SPDX-License-Identifier: GPL-3.0-or-later
"""Character creation: identity shape space, sliders, presets, tiers, batches, reroll and promote.

Runs on the bundled body with synthetic identity modes (no MHR assets needed); the real-asset
check at the end runs where MHR_ASSETS is set (the RunPod image)."""

import json
import os

import numpy as np
import pytest

from splatchar import commands as C
from splatchar.create import batch as B
from splatchar.create import load_basis, slider_set
from splatchar.create import presets as P
from splatchar.create.build import build_character, make_spec
from splatchar.create.identity import bundled_basis, mhr_basis
from splatchar.create.tiers import TIERS, check_outputs, resolve


@pytest.fixture(scope="module")
def sliders():
    return slider_set(bundled_basis())


def test_basis_blocks_cover_every_coefficient():
    b = bundled_basis()
    spans = sorted(b.blocks.values())
    assert spans[0][0] == 0 and spans[-1][1] == b.size
    assert all(a[1] == c[0] for a, c in zip(spans, spans[1:], strict=False))
    assert np.allclose(b.points(None), b.points([0.0] * b.size))
    assert b.points(None)[:, 2].min() == pytest.approx(0.0)
    with pytest.raises(ValueError):
        b.coefficients([0.0] * (b.size + 1))
    with pytest.raises(ValueError):
        b.coefficients([float("nan")])


def test_average_body_reads_about_zero(sliders):
    vals = sliders.values(None)
    assert np.abs(vals).max() < 0.35  # the population mean is close to the neutral body
    d = sliders.describe(None)
    assert [x["id"] for x in d] == sliders.ids
    assert {x["panel"] for x in d} == {"body", "face"}
    h = next(x for x in d if x["id"] == "height")
    assert 160 < h["cm"] < 185


# sliders the synthetic shape space can move on their own (height and hands share points with
# leg length and arm length, so they move each other; on MHR's 45 shapes they separate better)
INDEPENDENT = [
    "shoulder_width", "chest", "waist", "hips", "belly", "arm_length", "thigh", "neck", "face_width",
    "face_length", "jaw_width", "chin", "brow", "eye_spacing", "eye_size", "nose_length", "nose_width",
    "nose_projection", "mouth_width", "lips", "ears",
]  # fmt: skip


@pytest.mark.parametrize("sid", INDEPENDENT)
def test_one_slider_moves_alone(sliders, sid):
    start = sliders.values(None)
    r = sliders.solve(None, {sid: 1.5})
    assert r["error"] < 0.02
    got = np.array([r["achieved"][k] for k in sliders.ids])
    moved = np.abs(got - start)
    moved[sliders.ids.index(sid)] = 0
    assert moved.max() < 0.2, sliders.ids[int(moved.argmax())]


@pytest.mark.parametrize("sid", ["height", "hand_size", "leg_length"])
def test_sliders_that_free_their_followers(sliders, sid):
    """Height may move leg and arm length (taller people have longer legs); everything else holds."""
    spec = sliders.specs[sliders.ids.index(sid)]
    start = sliders.values(None)
    r = sliders.solve(None, {sid: 1.5})
    assert r["error"] < 0.05
    got = np.array([r["achieved"][k] for k in sliders.ids])
    moved = np.abs(got - start)
    for k in (sid, *spec["frees"]):
        moved[sliders.ids.index(k)] = 0
    assert moved.max() < 0.2, sliders.ids[int(moved.argmax())]


def test_face_sliders_never_touch_the_body(sliders):
    b = sliders.basis
    r = sliders.solve(None, {"nose_length": 2.0, "jaw_width": -1.5})
    c = np.asarray(r["identity"])
    assert np.all(c[b.indices(["body", "hands", "proportions"])] == 0)
    assert np.abs(c[b.indices("head")]).max() > 0.01


def test_sliders_clamp_to_range_and_reject_unknown(sliders):
    r = sliders.solve(None, {"chest": 9.0})
    assert r["achieved"]["chest"] <= 3.0 + 1e-6
    with pytest.raises(ValueError):
        sliders.solve(None, {"tail_length": 1.0})
    with pytest.raises(ValueError):
        sliders.solve(None, {"chest": float("inf")})


def test_solve_is_repeatable_and_composes(sliders):
    a = sliders.solve(None, {"waist": 1.0})
    b = sliders.solve(None, {"waist": 1.0})
    assert a == b
    c = sliders.solve(a["identity"], {"nose_width": -1.0})
    assert abs(c["achieved"]["waist"] - 1.0) < 0.05
    assert abs(c["achieved"]["nose_width"] + 1.0) < 0.02


def test_presets_apply_and_blend(sliders, tmp_path):
    ids = {p["id"] for p in P.list_presets()}
    assert {"athletic", "heavy", "slim", "long_face", "strong_jaw"} <= ids
    for p in P.list_presets():
        assert set(p["sliders"]) <= set(sliders.ids), p["id"]
    heavy = P.get_preset("heavy")
    full = sliders.solve(None, P.preset_targets(heavy, sliders.read(None), 1.0))
    half = sliders.solve(None, P.preset_targets(heavy, sliders.read(None), 0.5))
    assert full["achieved"]["belly"] > half["achieved"]["belly"] > sliders.read(None)["belly"]
    user = tmp_path / "presets.json"
    P.save_preset(user, "my_hero", "My hero", "face", {"nose_width": 1.0})
    P.save_preset(user, "my_hero", "My hero", "face", {"nose_width": 1.5})  # replaces
    mine = P.get_preset("my_hero", user)
    assert mine["user"] and mine["sliders"] == {"nose_width": 1.5}
    with pytest.raises(ValueError):
        P.save_preset(user, "bad id!", "", "face", {})
    with pytest.raises(ValueError):
        P.preset_targets(heavy, sliders.read(None), 1.5)


def test_tiers_and_overrides():
    assert list(TIERS) == ["hero", "background", "crowd", "far"]
    assert resolve("hero").binding == "sheet"
    bg = resolve("background", {"surfels": 1000})
    assert bg.surfels == 1000 and bg.mesh_lod == TIERS["background"].mesh_lod
    for bad in (
        {"surfels": -1},
        {"mesh_lod": 9},
        {"binding": "glue"},
        {"sim": "max"},
        {"colour": 1},
        {"surfels": True},
    ):
        with pytest.raises(ValueError):
            check_outputs(bad)
    with pytest.raises(ValueError):
        resolve("extra")


def test_build_character_follows_identity_and_tier(sliders):
    b = sliders.basis
    tall = sliders.solve(None, {"height": 2.0})["identity"]
    spec = make_spec("Tall", b, tall, "background", outputs={"surfels": 2000}, seed=4)
    ch = build_character(spec)
    assert len(ch.splats) == 2000 and ch.sheet is None
    assert ch.measurements["height_cm"] > sliders.describe(None)[0]["cm"] + 5
    # the skeleton follows the body: the head joint rises with the height
    head = ch.skeleton.joints.index("c_head")
    avg = build_character(make_spec("Avg", b, None, "far"))
    assert avg.splats is None
    assert ch.skeleton.bind[head][2, 3] > avg.skeleton.bind[head][2, 3] + 0.03


def test_batch_reroll_promote(sliders, tmp_path):
    ranges = {"height": [-1.0, 1.0], "belly": [0.5, 1.5]}
    res = B.make_batch(tmp_path / "crowd", sliders, 6, seed=10, ranges=ranges, prefix="bg")
    assert res["members"] == [f"bg{i:03d}" for i in range(1, 7)]
    for s in res["summaries"]:
        assert -1.05 <= s["sliders"]["height"] <= 1.05
        assert 0.45 <= s["sliders"]["belly"] <= 1.55
    again = B.make_batch(tmp_path / "again", sliders, 6, seed=10, ranges=ranges, prefix="bg")
    assert again["summaries"] == res["summaries"]  # seeded: same settings, same people
    idx = json.loads((tmp_path / "crowd" / "batch.json").read_text())
    assert idx["count"] == 6 and idx["tier"] == "background"
    spec_path = tmp_path / "crowd" / "bg002.json"
    before = json.loads(spec_path.read_text())
    rr = B.reroll(spec_path, sliders)
    after = json.loads(spec_path.read_text())
    assert rr["name"] == "bg002" and after["seed"] != before["seed"] and after["identity"] != before["identity"]
    assert 0.45 <= rr["sliders"]["belly"] <= 1.55  # the batch's ranges still hold
    # others untouched
    assert (
        json.loads((tmp_path / "crowd" / "bg003.json").read_text())["identity"]
        == json.loads((tmp_path / "again" / "bg003.json").read_text())["identity"]
    )
    p = B.promote(spec_path, sliders)
    assert p["tier"] == "hero" and json.loads(spec_path.read_text())["outputs"] == {}
    with pytest.raises(ValueError):
        B.make_batch(tmp_path / "x", sliders, 0)
    with pytest.raises(ValueError):
        B.make_batch(tmp_path / "x", sliders, 2, ranges={"height": [1.0, -1.0]})


def test_commands_round_trip(tmp_path, monkeypatch):
    monkeypatch.delenv("MHR_ASSETS", raising=False)  # the bundled basis, also on pods with the MHR assets
    names = set(C.COMMANDS)
    assert {
        "create_sliders",
        "create_set_sliders",
        "create_presets",
        "create_apply_preset",
        "create_save_preset",
        "create_tiers",
        "create_new",
        "create_batch",
        "create_reroll",
        "create_promote",
        "create_publish",
    } <= names
    r = C.run("create_sliders")
    assert r["basis"]["key"] == "bundled" and len(r["sliders"]) >= 20
    s = C.run("create_set_sliders", values=json.dumps({"chest": 1.0}))
    assert abs(s["achieved"]["chest"] - 1.0) < 0.02
    a = C.run("create_apply_preset", preset="athletic", identity=json.dumps(s["identity"]))
    assert a["achieved"]["shoulder_width"] > 1.0
    spec = tmp_path / "hero.json"
    n = C.run("create_new", out_spec=str(spec), name="Hero", identity=json.dumps(a["identity"]))
    assert n["settings"]["binding"] == "sheet"
    batch = C.run("create_batch", out_dir=str(tmp_path / "b"), count=3, seed=1, ranges='{"height": [0, 1]}')
    assert len(batch["members"]) == 3
    C.run("create_reroll", spec=str(tmp_path / "b" / "bg001.json"))
    out = C.run(
        "create_promote", spec=str(tmp_path / "b" / "bg001.json"), tier="background", out_dir=str(tmp_path / "pkg")
    )
    assert out["published"]["surfels"] == TIERS["background"].surfels


def test_load_basis_without_assets_is_bundled(monkeypatch):
    monkeypatch.delenv("MHR_ASSETS", raising=False)
    assert load_basis().key == "bundled"


@pytest.mark.skipif(not os.environ.get("MHR_ASSETS"), reason="needs the MHR assets (MHR_ASSETS)")
def test_real_mhr_sliders():
    from splatchar.mhr import MHRModel

    b = mhr_basis(MHRModel.load(None, 1))
    assert b.size == 48 and b.blocks["head"] == (20, 40) and b.blocks["proportions"] == (45, 48)
    s = slider_set(b)
    sd_cm = {d["id"]: d["cm_per_unit"] for d in s.describe(None)}
    for sid in ("height", "chest", "nose_length", "jaw_width"):
        r = s.solve(None, {sid: 1.5})
        c = np.asarray(r["identity"])
        why = f"{sid}: error {r['error']}, 1 sigma = {sd_cm[sid]} cm, max |coef| {np.abs(c).max():.2f}, {r['achieved']}"
        assert r["error"] < 0.1, why


def test_family_batch_members_keep_exact_bodies(sliders, tmp_path):
    from splatchar.family.demo import demo_body
    from splatchar.family.tree import Family

    fam_dir = tmp_path / "fam"
    C.run("family_create", path=str(fam_dir), name="Test")
    f = Family.load(fam_dir)
    f.add_founder("mum", demo_body(f.species, 11, 1.63))
    f.add_founder("dad", demo_body(f.species, 22, 1.86))
    f.save(fam_dir)
    res = B.make_batch(tmp_path / "sibs", sliders, 3, seed=5, family=str(fam_dir), parents="mum,dad", prefix="kid")
    assert len(res["members"]) == 3
    spec_path = tmp_path / "sibs" / f"{res['members'][0]}.json"
    spec = json.loads(spec_path.read_text())
    assert spec["family"]["member"] == res["members"][0]
    ch = build_character(spec)  # the family's exact body, not the identity fit
    assert np.allclose(ch.body.points, Family.load(fam_dir).body(res["members"][0]))
    before = spec["identity"]
    B.reroll(spec_path, sliders)
    assert json.loads(spec_path.read_text())["identity"] != before


def test_far_targets_relax_the_holds(sliders):
    """At the edge of the range, other sliders give way before the target is missed."""
    for sid in ("chest", "belly", "nose_length"):
        r = sliders.solve(None, {sid: 3.0})
        assert r["error"] < 0.05, (sid, r["error"])
        assert np.abs(np.asarray(r["identity"])).max() <= 3.5 + 1e-9

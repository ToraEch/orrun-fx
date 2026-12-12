# SPDX-License-Identifier: GPL-3.0-or-later
"""The Blender bridge's engine side: sound bakes, events from motion, modes from meshes, rendering."""

import json

import numpy as np
import pytest
from orrunfx_testing import assert_fast

from orrunfx.audio import wav
from orrunfx.audio.modal import bridge

FPS = 24
G = 9.81
BOX_F = np.array([[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3], [0, 4, 6],
                  [0, 6, 2], [1, 3, 7], [1, 7, 5]])  # fmt: skip


def box_mesh(he):
    hx, hy, hz = he
    return np.array([[x, y, z] for x in (-hx, hx) for y in (-hy, hy) for z in (-hz, hz)], float), BOX_F


def ball(r, n=24):
    """A closed UV sphere of radius ``r``."""
    th, ph = np.linspace(0, np.pi, n // 2 + 1)[1:-1], np.linspace(0, 2 * np.pi, n, endpoint=False)
    v = [(0.0, 0.0, r)] + [(r * np.sin(a) * np.cos(b), r * np.sin(a) * np.sin(b), r * np.cos(a)) for a in th for b in ph]
    v.append((0.0, 0.0, -r))
    f, rows = [], len(th)
    for j in range(n):
        f.append((0, 1 + j, 1 + (j + 1) % n))
        last = 1 + (rows - 1) * n
        f.append((len(v) - 1, last + (j + 1) % n, last + j))
    for i in range(rows - 1):
        for j in range(n):
            a, b = 1 + i * n + j, 1 + i * n + (j + 1) % n
            f += [(a, a + n, b), (b, a + n, b + n)]
    return np.array(v), np.array(f)


def matrices(pos, rot=None):
    m = np.tile(np.eye(4), (len(pos), 1, 1))
    m[:, :3, 3] = pos
    if rot is not None:
        m[:, :3, :3] = rot
    return m


def ground(n, material="concrete"):
    v = np.array([[-3, -3, 0], [3, -3, 0], [3, 3, 0], [-3, 3, 0]], float)
    return bridge.BakedObject("ground", v, [[0, 1, 2], [0, 2, 3]], matrices(np.zeros((n, 3))), False, 0, material,
                              "shell", 0.1)  # fmt: skip


def drop(height=1.0, he=(0.1, 0.05, 0.02), seconds=1.5, restitution=0.3, x0=0.0, vx=0.0, name="plate", material="steel",
         fps=FPS):  # fmt: skip
    """A box dropped from ``height`` (bottom face), bouncing with ``restitution``: frames at ``fps`` from a fine simulation."""
    dt = 1e-4
    n = int(seconds * fps) + 1
    z, vz, x = height + he[2], 0.0, x0
    zs, xs, hits = [], [], []
    every = round(1 / (fps * dt))
    for i in range(n * every):
        if i % every == 0:
            zs.append(z)
            xs.append(x)
        vz -= G * dt
        z += vz * dt
        x += vx * dt
        if z < he[2]:
            hits.append(((i + 1) * dt, -vz))
            z = he[2]
            vz = -restitution * vz if -vz > 0.5 else 0.0
    pos = np.stack([np.array(xs), np.zeros(n), np.array(zs)], 1)
    v, f = box_mesh(he)
    return bridge.BakedObject(name, v, f, matrices(pos), True, 0.0, material), hits


def test_bake_file_round_trip(tmp_path):
    obj, _ = drop()
    scene = bridge.BakedScene([obj, ground(len(obj.matrices))], FPS, 7)
    back = bridge.BakedScene.load(scene.save(tmp_path / "bake.npz"))
    assert back.fps == FPS and back.frame_start == 7 and back.frames == scene.frames and back.gravity == (0, 0, -9.81)
    a, b = back.objects
    assert a.name == "plate" and a.dynamic and a.material == "steel" and np.array_equal(a.matrices, obj.matrices)
    assert b.form == "shell" and b.thickness == 0.1 and not b.dynamic
    # a hand-written bake (as the Blender add-on writes it) without the optional keys still loads
    meta = json.dumps([{"name": "plate"}, {"name": "ground", "dynamic": False}])
    np.savez(tmp_path / "min.npz", fps=24.0, meta=meta, v0=a.vertices, f0=a.faces, m0=a.matrices, v1=b.vertices,
             f1=b.faces, m1=b.matrices)  # fmt: skip
    m = bridge.BakedScene.load(tmp_path / "min.npz")
    assert m.frame_start == 1 and m.objects[0].material == "auto" and not m.objects[1].dynamic
    np.savez(tmp_path / "wrong.npz", format="something-else", fps=24.0, meta="[]")
    with pytest.raises(ValueError, match="reads"):
        bridge.BakedScene.load(tmp_path / "wrong.npz")
    np.savez(tmp_path / "junk.npz", x=1)
    with pytest.raises(ValueError, match="not a sound bake"):
        bridge.BakedScene.load(tmp_path / "junk.npz")


def test_bad_bakes_are_refused():
    v, f = box_mesh((0.1, 0.1, 0.1))
    m = matrices(np.zeros((3, 3)))
    for kw, msg in ((dict(faces=[[0, 1, 99]]), "does not exist"), (dict(vertices=v[:2], faces=[[0, 1, 0]]), "mesh"),
                    (dict(form="blob"), "form"), (dict(form="shell"), "thickness"), (dict(mass=-1.0), "mass")):  # fmt: skip
        args = {"name": "x", "vertices": v, "faces": f, "matrices": m, **kw}
        with pytest.raises(ValueError, match=msg):
            bridge.BakedObject(**args)
    bad = m.copy()
    bad[1, 0, 3] = np.nan
    with pytest.raises(ValueError, match="finite"):
        bridge.BakedObject("x", v, f, bad)
    a = bridge.BakedObject("a", v, f, m)
    with pytest.raises(ValueError, match="same number of frames"):
        bridge.BakedScene([a, bridge.BakedObject("b", v, f, matrices(np.zeros((4, 3))))])
    with pytest.raises(ValueError, match="unique"):
        bridge.BakedScene([a, a])
    with pytest.raises(ValueError, match="no objects"):
        bridge.BakedScene([])
    with pytest.raises(ValueError, match="fps"):
        bridge.BakedScene([a], 0)


def test_mass_and_material_defaults():
    obj, _ = drop(he=(0.1, 0.05, 0.02))
    assert bridge.material_name(obj) == "steel"
    assert bridge.mass_of(obj) == pytest.approx(7850 * 0.2 * 0.1 * 0.04)
    auto = bridge.BakedObject("a", obj.vertices, obj.faces, obj.matrices, True, 0.0, "auto")
    assert bridge.material_name(auto) == "steel" and bridge.material_name(ground(3, "auto")) == "concrete"
    assert bridge.mass_of(ground(3)) == pytest.approx(2400 * 0.1 * 36, rel=0.2)  # a shell weighs area x thickness
    given = bridge.BakedObject("a", obj.vertices, obj.faces, obj.matrices, True, 2.5, "wood")
    assert bridge.mass_of(given) == 2.5
    with pytest.raises(KeyError):
        bridge.material_name(bridge.BakedObject("a", obj.vertices, obj.faces, obj.matrices, True, 0, "cheese"))


@pytest.mark.parametrize("fps", [24, 30, 60])
def test_a_dropped_box_hits_when_and_as_hard_as_physics_says(fps):
    obj, hits = drop(1.0, fps=fps)
    events = bridge.events_from_motion(bridge.BakedScene([obj, ground(len(obj.matrices))], fps))
    impacts = events.of_kind("impact")
    assert len(impacts) >= 1
    first = impacts[0]
    t_true, v_true = hits[0]
    assert first.a == "plate" and first.b == "ground" and first.material_b == "concrete"
    assert first.time == pytest.approx(t_true, abs=0.002)  # within a tenth of a frame
    assert first.normal_speed == pytest.approx(v_true, rel=0.02)
    assert first.impulse == pytest.approx(bridge.mass_of(obj) * v_true * 1.3, rel=0.03)
    assert first.normal == pytest.approx((0, 0, 1), abs=1e-6)
    # the contact is on the box's bottom face, in its own frame, and on the ground's top
    assert first.local_a[2] == pytest.approx(-0.02, abs=0.01) and first.normal_local_a == pytest.approx((0, 0, 1), abs=1e-6)
    assert first.local_b[2] == pytest.approx(0.0, abs=0.01) and first.normal_local_b == pytest.approx((0, 0, -1), abs=1e-6)
    # and it was touching the ground from then on (bounces bridged or not), for contact damping
    assert events.contacts["plate"] and events.contacts["plate"][-1][1] == pytest.approx(obj.matrices.shape[0] / fps, abs=0.1)


def test_harder_drops_hit_harder_and_a_resting_box_is_silent():
    low, _ = drop(0.2)
    high, _ = drop(1.5)
    n = len(low.matrices)
    j = [bridge.events_from_motion(bridge.BakedScene([o, ground(n)], FPS)).of_kind("impact")[0].impulse for o in (low, high)]
    assert j[1] / j[0] == pytest.approx(np.sqrt(1.5 / 0.2), rel=0.05)
    rest = bridge.BakedObject("rest", *box_mesh((0.1, 0.1, 0.1)), matrices(np.tile([0, 0, 0.1], (40, 1))))
    assert len(bridge.events_from_motion(bridge.BakedScene([rest, ground(40)], FPS))) == 0
    floating = bridge.BakedObject("float", *box_mesh((0.1, 0.1, 0.1)), matrices(np.tile([0, 0, 2.0], (40, 1))))
    assert len(bridge.events_from_motion(bridge.BakedScene([floating, ground(40)], FPS))) == 0


def test_an_animated_jump_with_nothing_near_is_not_a_hit():
    n = 30
    pos = np.zeros((n, 3))
    pos[:, 2] = 2.0
    pos[15:, 0] = np.arange(n - 15) * 0.5  # suddenly moves sideways in mid air (keyframed)
    obj = bridge.BakedObject("ufo", *box_mesh((0.1, 0.1, 0.1)), matrices(pos))
    assert len(bridge.events_from_motion(bridge.BakedScene([obj, ground(n)], FPS))) == 0


def test_two_moving_objects_hit_once_with_equal_and_opposite_impulses():
    n, he = 30, (0.05, 0.05, 0.05)
    t = np.arange(n) / FPS
    hit = 0.5
    # two boxes in space (no gravity) closing at 2 m/s each, meeting at t = 0.5 and swapping velocities (elastic)
    xa = np.where(t < hit, -0.05 - 2 * (hit - t), -0.05 - 2 * (t - hit))
    xb = -xa
    pa, pb = np.zeros((n, 3)), np.zeros((n, 3))
    pa[:, 0], pb[:, 0] = xa, xb
    a = bridge.BakedObject("a", *box_mesh(he), matrices(pa), True, 1.0, "wood")
    b = bridge.BakedObject("b", *box_mesh(he), matrices(pb), True, 1.0, "steel")
    events = bridge.events_from_motion(bridge.BakedScene([a, b], FPS, gravity=(0.0, 0.0, 0.0)))
    impacts = events.of_kind("impact")
    assert len(impacts) == 1
    e = impacts[0]
    assert {e.a, e.b} == {"a", "b"} and e.time == pytest.approx(hit, abs=0.003)
    assert e.normal_speed == pytest.approx(4.0, rel=0.02)  # closing speed is relative
    assert e.impulse == pytest.approx(4.0, rel=0.02)  # 1 kg, from -2 to +2 m/s
    assert abs(e.normal[0]) == pytest.approx(1.0, abs=1e-6)


def test_a_box_pushed_across_the_floor_slides_and_a_wheel_rolls():
    n = 48
    t = np.arange(n) / FPS
    he = (0.1, 0.1, 0.05)
    pos = np.stack([1.5 * t - 0.5, np.zeros(n), np.full(n, he[2])], 1)
    slider = bridge.BakedObject("crate", *box_mesh(he), matrices(pos), True, 0, "wood")
    events = bridge.events_from_motion(bridge.BakedScene([slider, ground(n)], FPS))
    slides = events.of_kind("slide")
    assert len(slides) == 1 and not events.of_kind("impact")
    s = slides[0]
    assert s.a == "crate" and s.b == "ground" and s.tangential_speed == pytest.approx(1.5, rel=0.02)
    assert s.duration > 1.5 and len(s.track) > 30
    assert np.mean([row[2] for row in s.track]) == pytest.approx(bridge.mass_of(slider) * G, rel=0.05)  # weight
    # a ball rolling without slipping: turning about y at v / r
    r = 0.05
    ang = 1.5 * t / r
    rot = np.array([[[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]] for a in ang])
    wheel = bridge.BakedObject("wheel", *ball(r), matrices(np.stack([1.5 * t - 0.5, np.zeros(n), np.full(n, r)], 1), rot),
                               True, 0, "rubber")  # fmt: skip
    rolls = bridge.events_from_motion(bridge.BakedScene([wheel, ground(n)], FPS)).of_kind("roll")
    assert len(rolls) == 1 and rolls[0].tangential_speed == pytest.approx(1.5, rel=0.05)


def test_render_bake_writes_stems_events_and_a_report(tmp_path):
    obj, _ = drop(1.0, seconds=1.0)
    scene = bridge.BakedScene([obj, ground(len(obj.matrices))], FPS, 101)
    from orrunfx.audio.modal.render import SoundSettings

    r = bridge.render_bake(scene, tmp_path, SoundSettings(room="booth", tail=1.0), bridge.BridgeSettings(max_modes=16))
    assert set(r["files"]) == {"plate.wav", "ground.wav", "mix.wav", "mix_room.wav"}
    assert r["stems"] == {"plate": "plate.wav", "ground": "ground.wav"} and r["frame_start"] == 101
    assert r["impacts"] >= 1 and r["peak_pa"]["plate"] > r["peak_pa"]["ground"] > 0
    x, rate = wav.read(tmp_path / "plate.wav")
    assert rate == 48_000 and len(x) == pytest.approx((scene.seconds + 1.0) * rate, abs=2)
    onset = np.argmax(np.abs(x[:, 0]) > 1e-3 * np.abs(x).max()) / rate
    assert onset == pytest.approx(0.4515, abs=0.003)
    rep = json.loads((tmp_path / "report.json").read_text())
    assert rep["materials"] == {"plate": "steel", "ground": "concrete"} and (tmp_path / "events.json").is_file()
    quiet = bridge.render_bake(scene, tmp_path / "q", cfg=bridge.BridgeSettings(max_modes=16, static_sound=False))
    assert "ground" not in quiet["stems"]


def test_sheet_metal_objects_ring_as_shells(tmp_path):
    from orrunfx.audio.modal import shell

    sheet = shell.panel(0.6, 0.4, 12)
    n = 30
    obj, _ = drop(0.5, he=(0.3, 0.2, 0.0), seconds=(n - 1) / FPS)
    tin = bridge.BakedObject("sheet", sheet.vertices, sheet.faces, obj.matrices, True, 0, "aluminium", "shell", 0.001)
    r = bridge.render_bake(bridge.BakedScene([tin, ground(n)], FPS), tmp_path, cfg=bridge.BridgeSettings(max_modes=24))
    assert r["impacts"] >= 1 and r["modes"]["sheet"] == 24 and r["peak_pa"]["sheet"] > 0
    assert r["materials"]["sheet"] == "aluminium"


def test_cli(tmp_path, capsys):
    obj, _ = drop(0.5, seconds=0.8)
    path = bridge.BakedScene([obj, ground(len(obj.matrices))], FPS).save(tmp_path / "bake.npz")
    assert bridge.main([str(path), "--out", str(tmp_path / "out"), "--max-modes", "8", "--tail", "0.5"]) == 0
    # Warp prints module-load lines on stdout too; the report on disk is the CLI's contract
    assert json.loads((tmp_path / "out" / "report.json").read_text())["impacts"] >= 1
    assert '"impacts"' in capsys.readouterr().out
    assert bridge.main([str(path), "--out", str(tmp_path / "x"), "--room", "cathedral"]) == 2
    assert bridge.main([str(tmp_path / "missing.npz"), "--out", str(tmp_path / "x")]) == 2


def test_closest_point_on_a_triangle_in_every_region():
    a, b, c = np.array([0.0, 0, 0]), np.array([1.0, 0, 0]), np.array([0.0, 1, 0])
    cases = {(0.2, 0.2, 1.0): (0.2, 0.2, 0), (-1, -1, 0): (0, 0, 0), (2, -0.5, 0): (1, 0, 0), (-0.5, 2, 0): (0, 1, 0),
             (0.5, -1, 0): (0.5, 0, 0), (-1, 0.5, 0): (0, 0.5, 0), (1, 1, 3): (0.5, 0.5, 0)}  # fmt: skip
    for p, want in cases.items():
        assert bridge.closest_on_triangle(np.array(p, float), a, b, c) == pytest.approx(want)
    rng = np.random.default_rng(1)
    for _ in range(200):  # never farther than any of the corners or a sample inside
        p = rng.normal(size=3)
        q = bridge.closest_on_triangle(p, a, b, c)
        u, v = rng.random(2)
        if u + v > 1:
            u, v = 1 - u, 1 - v
        inside = a + u * (b - a) + v * (c - a)
        assert np.linalg.norm(p - q) <= min(np.linalg.norm(p - x) for x in (a, b, c, inside)) + 1e-12


def test_short_clips_and_lonely_objects_make_no_events():
    obj, _ = drop()
    two = bridge.BakedObject("a", obj.vertices, obj.faces, obj.matrices[:2], True)
    assert len(bridge.events_from_motion(bridge.BakedScene([two], FPS))) == 0
    alone = bridge.BakedScene([obj], FPS)  # falls forever: nothing to hit
    assert len(bridge.events_from_motion(alone)) == 0
    assert bridge.render_bake(alone, "/tmp/orrunfx-bridge-alone")["files"] == []


def test_many_objects_stay_fast_and_find_their_own_partners():
    import time

    objs, n = [], 40
    for k in range(12):
        o, _ = drop(0.3 + 0.1 * k, x0=0.25 * k - 1.4, name=f"box{k}", seconds=(n - 1) / FPS)  # 5 cm apart
        objs.append(o)
    scene = bridge.BakedScene([*objs, ground(n)], FPS)
    t0 = time.perf_counter()
    events = bridge.events_from_motion(scene)
    assert_fast(time.perf_counter() - t0, 30, "events from 12 falling boxes")
    first = {}
    for e in events.of_kind("impact"):
        first.setdefault(e.a, e)
    assert len(first) == 12 and all(e.b == "ground" for e in first.values())
    times = [first[f"box{k}"].time for k in range(12)]
    assert times == pytest.approx([np.sqrt(2 * (0.3 + 0.1 * k) / G) for k in range(12)], abs=0.003)


@pytest.mark.parametrize("ext,most", [((0.2, 0.2, 0.2), 512), ((4, 4, 0.2), 512), ((1, 0.05, 0.05), 512), ((0.3, 0.1, 0.02), 512)])
def test_voxel_size_keeps_solids_small_but_never_thicker_than_they_are(ext, most):
    cfg = bridge.BridgeSettings()
    h = bridge.voxel_size(np.array([[0, 0, 0], ext], float), cfg)
    assert h <= min(ext) + 1e-12
    cells = np.prod(np.maximum(np.round(np.array(ext) / h), 1))
    assert cells <= most * 1.6
    assert h >= min(max(ext) / cfg.voxels, min(ext)) - 1e-12


# -- liquids ------------------------------------------------------------------------------------

SP = 0.02


def pool(frames=30, fold=(10, 16), seed=0):
    """A calm 0.4 x 0.4 x 0.2 m pool of particles whose top folds over itself during ``fold`` frames."""
    g = np.mgrid[0:20, 0:20, 0:10].reshape(3, -1).T * SP + SP / 2
    rng = np.random.default_rng(seed)
    xs, vs = [], []
    for k in range(frames):
        x, v = g.copy(), np.zeros_like(g)
        if fold[0] <= k < fold[1]:
            top = x[:, 2] > 0.12
            v[top, 0] = np.where(x[top, 0] < 0.2, 4.0, -4.0)
            v[top, 2] = -3.0
            x[top] += rng.normal(0, 0.004, (top.sum(), 3))
        xs.append(x)
        vs.append(v)
    return bridge.LiquidBake("water", [len(x) for x in xs], np.concatenate(xs), np.concatenate(vs))


def test_liquid_bake_round_trips_and_measures_its_spacing(tmp_path):
    q = pool()
    assert q.measured_spacing() == pytest.approx(SP, rel=1e-6)
    s = bridge.BakedScene([], FPS, 1, (0, 0, -9.81), q)
    s.save(tmp_path / "w.npz")
    back = bridge.BakedScene.load(tmp_path / "w.npz")
    assert back.objects == [] and back.liquid.name == "water" and back.frames == 30
    x, v = back.liquid.frame(12)
    np.testing.assert_allclose(x, q.frame(12)[0])
    np.testing.assert_allclose(v, q.frame(12)[1])


def test_liquid_bake_refuses_bad_input():
    with pytest.raises(ValueError, match="add up"):
        bridge.LiquidBake("w", [3, 3], np.zeros((5, 3)), np.zeros((5, 3)))
    with pytest.raises(ValueError, match="finite"):
        bridge.LiquidBake("w", [1, 1], [[0, 0, np.nan], [0, 0, 0]], np.zeros((2, 3)))
    with pytest.raises(ValueError, match="two frames"):
        bridge.LiquidBake("w", [1], np.zeros((1, 3)), np.zeros((1, 3)))
    with pytest.raises(ValueError, match="same number of frames"):
        bridge.BakedScene([ground(10)], FPS, liquid=pool(frames=12))
    with pytest.raises(ValueError, match="also an object"):
        bridge.BakedScene([ground(30)], FPS, liquid=bridge.LiquidBake("ground", *[a for a in (pool().counts, pool().x, pool().v)]))


def test_calm_liquid_is_silent_and_folding_water_bubbles_only_while_it_folds():
    calm = bridge.liquid_sound(bridge.BakedScene([], FPS, liquid=pool(fold=(0, 0))))[0]
    assert len(calm) == 0
    w, splashes = bridge.liquid_sound(bridge.BakedScene([], FPS, liquid=pool()))
    assert len(w) > 100 and not splashes
    assert w.time.min() >= 9 / FPS - 1e-9 and w.time.max() <= 16 / FPS + 1e-9
    # radii follow the measured breaking-wave spread: mostly sub-millimetre to a few mm
    assert 1e-4 < np.median(w.radius) < 3e-3


def test_bubble_count_follows_water_volume_not_particle_count():
    """The same fold sampled with 8x the particles traps about as much air (within 2x: finer liquids resolve more)."""
    coarse = len(bridge.liquid_sound(bridge.BakedScene([], FPS, liquid=pool()))[0])
    g = np.mgrid[0:40, 0:40, 0:20].reshape(3, -1).T * SP / 2 + SP / 4
    rng = np.random.default_rng(0)
    xs, vs = [], []
    for k in range(30):
        x, v = g.copy(), np.zeros_like(g)
        if 10 <= k < 16:
            top = x[:, 2] > 0.12
            v[top, 0] = np.where(x[top, 0] < 0.2, 4.0, -4.0)
            v[top, 2] = -3.0
            x[top] += rng.normal(0, 0.002, (top.sum(), 3))
        xs.append(x)
        vs.append(v)
    fine = bridge.LiquidBake("water", [len(x) for x in xs], np.concatenate(xs), np.concatenate(vs))
    assert fine.measured_spacing() == pytest.approx(SP / 2, rel=1e-6)
    n_fine = len(bridge.liquid_sound(bridge.BakedScene([], FPS, liquid=fine))[0])
    assert 0.5 < n_fine / coarse < 2.0


def test_box_plunging_into_the_pool_makes_a_splash_and_a_plop(tmp_path):
    q = pool(frames=24, fold=(0, 0))
    n = 24
    # a 10 cm box falls from 0.6 m above the pool's surface (0.2 m) at 3 m/s and enters at frame 10
    z = 0.2 + 0.05 + 0.6 - 3.0 * np.arange(n) / FPS * 1.0
    z = np.maximum(z, 0.06)
    pos = np.stack([np.full(n, 0.2), np.full(n, 0.2), z], 1)
    v, f = box_mesh((0.05, 0.05, 0.05))
    box = bridge.BakedObject("stone", v, f, matrices(pos), True, 2.0, "stone")
    scene = bridge.BakedScene([box], FPS, 1, (0, 0, 0), q)
    w, splashes = bridge.liquid_sound(scene)
    assert len(splashes) == 1
    sp = splashes[0]
    top = 0.2 + 0.5 * SP  # surface the bridge reads: top particle centres plus half a spacing
    assert sp.a == "stone" and sp.b == "water" and sp.material_b == "water"
    assert sp.time == pytest.approx((0.25 + 0.6 - top - 0.05 + 0.05) / 3.0, abs=1 / FPS)
    assert sp.normal_speed == pytest.approx(3.0, rel=0.05)
    assert w.radius.max() >= 0.01  # the cavity bubble, a third of the box
    r = bridge.render_bake(scene, tmp_path, cfg=bridge.BridgeSettings(max_modes=12, static_sound=False))
    assert r["splashes"] == 1 and r["bubbles"] == len(w) and "water" in r["stems"]
    x, rate = wav.read(tmp_path / r["stems"]["water"])
    assert np.abs(x).max() > 0 and (tmp_path / "bubbles.json").is_file()
    ev = json.loads((tmp_path / "events.json").read_text())
    assert any(e["kind"] == "splash" for e in ev["events"])


def test_liquid_only_bake_renders(tmp_path):
    r = bridge.render_bake(bridge.BakedScene([], FPS, liquid=pool()), tmp_path)
    assert list(r["stems"]) == ["water"] and r["impacts"] == 0 and r["bubbles"] > 0


def test_roundness_tells_balls_and_wheels_from_boxes():
    sphere = ball(0.1, 32)[0]
    box = box_mesh((0.1, 0.1, 0.1))[0]
    o = bridge.BakedObject("b", *box_mesh((0.1, 0.1, 0.1)), matrices(np.zeros((2, 3))))
    box_pts = bridge._surface_points(o, 4000)[0]
    assert bridge.roundness(sphere, (0, 0, 1)) > 0.95 and bridge.roundness(sphere, (1, 1, 0)) > 0.9
    assert bridge.roundness(box_pts, (0, 0, 1)) == pytest.approx(2**-0.5, abs=0.03)
    # a wheel (flattened ball) is round about its axle only
    wheel = sphere * [1, 1, 0.3]
    assert bridge.roundness(wheel, (0, 0, 1)) > 0.95 and bridge.roundness(wheel, (1, 0, 0)) < 0.4
    assert bridge.roundness(np.zeros((3, 3)), (0, 0, 1)) == 0.0


def test_a_box_tipping_over_does_not_roll():
    """A cube pushed over its edge rotates a quarter turn while touching the ground: knocks, not a rolling rumble."""
    n, he = 30, 0.1
    pos, rot = [], []
    for k in range(n):
        a = np.clip((k - 5) / 15, 0, 1) * np.pi / 2  # tips about the edge at x = +he over 15 frames
        c, s_ = np.cos(a), np.sin(a)
        r = np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]])
        edge = np.array([he, 0, 0])
        centre = edge + r @ (np.array([0, 0, he]) - edge)
        pos.append(centre)
        rot.append(r)
    v, f = box_mesh((he, he, he))
    cube = bridge.BakedObject("cube", v, f, matrices(np.array(pos), np.array(rot)), True, 8.0, "wood")
    ev = bridge.events_from_motion(bridge.BakedScene([cube, ground(n)], FPS, gravity=(0, 0, -9.81)))
    assert not ev.of_kind("roll")

# SPDX-License-Identifier: GPL-3.0-or-later
"""Phase-2 gate: the cryo pod crash (orrunfx/gates/pod_crash.py), as a coupling regression test.

Pass 1 (hull and cryo liquid: rigid bodies and SPH through the coupler) runs on every CI job at a coarse
liquid spacing. Pass 2 (the pilot's suit and straps on ZOZO, debris as colliders) is long even when coarse,
so it runs with --nightly where ZOZO is installed; the gate workflow (pod-crash-gate.yml) runs it in full.
"""

import json
import os

import numpy as np
import pytest

from orrunfx.gates import pod_crash as P

COARSE = P.Shot(seconds=1.5, spacing=0.03)


@pytest.fixture(scope="module")
def hull():
    return P.run_hull(COARSE, "cpu", log=lambda *a: None)


@pytest.mark.slow
def test_hull_and_liquid_pass(hull):
    checks = P.check_hull(COARSE, hull)
    failed = [f"{n}: {d}" for n, ok, d in checks if not ok]
    assert not failed, failed


def test_pod_pieces_do_not_overlap():
    pieces = P.pod_pieces()
    for i, a in enumerate(pieces):
        for b in pieces[i + 1 :]:
            gap = np.abs(np.subtract(a.centre, b.centre)) - np.add(a.half, b.half)
            assert gap.max() > 0.0, (a.name, b.name)  # apart along at least one axis


def test_liquid_starts_inside_the_hull():
    s = P.hull_scene(COARSE)
    f = s.fluids[0]
    bed = next(b for b in s.rigid_boxes if b.name == "bed")
    top = bed.position[2] + bed.half_extents[2]
    L, W, H = P.INNER
    assert f.lo[2] > top and f.hi[2] < top + H
    assert f.lo[0] > -L and f.hi[0] < L and f.lo[1] > -W and f.hi[1] < W
    assert f.velocity == COARSE.velocity  # carried along with the pod, not left behind at rest


def _fake_hull(frames: int = 10) -> dict:
    """A pass-1 result in which the pod flies straight on, for testing the set-up without simulating."""
    names = [p.name for p in P.pod_pieces()] + ["rock"]
    half = np.array([p.half for p in P.pod_pieces()] + [COARSE.rock_half])
    q = np.zeros((frames, len(names), 7))
    q[..., 6] = 1.0
    start = np.array(COARSE.start)
    for f in range(frames):
        for i, p in enumerate(P.pod_pieces()):
            q[f, i, :3] = start + p.centre + np.array(COARSE.velocity) * f / P.FPS_A
        q[f, -1, :3] = COARSE.rock_centre
    return {"names": names, "half": half, "q": q, "liquid": np.zeros((1, 1, 3), np.float32), "spacing": 0.05}


def test_the_setup_is_continuous_and_ends_at_flight_speed():
    pts, _ = P.load_body()
    a = _fake_hull()
    tl = P.Timeline(COARSE, a, pts)
    dt = 1.0 / 240
    ts = np.arange(0.0, tl.shot0 + 0.03, dt)
    world = [(pts[::97] - tl.c_body) @ r.T + c for r, c in (tl.body_transform(t) for t in ts)]
    step = max(float(np.abs(b - a_).max()) for a_, b in zip(world, world[1:], strict=False))
    assert step < 10.0 * dt  # no jumps: every point moves under 10 m/s through the set-up
    # at the start of the shot the bed (and the pilot on it) moves at the pod's flight speed
    _, x0 = tl.bed_pose(tl.shot0 - 1e-3)
    _, x1 = tl.bed_pose(tl.shot0)
    assert (x1 - x0) / 1e-3 == pytest.approx(COARSE.velocity, abs=0.05)
    # lying on the bed, clear of it
    r, c = tl.body_transform(tl.shot0)
    lying = (pts - tl.c_body) @ r.T + c
    bed_top = a["q"][0, a["names"].index("bed"), 2] + P.BED_HE[2]
    assert lying[:, 2].min() == pytest.approx(bed_top + COARSE.clearance, abs=1e-6)
    L, W, H = P.INNER
    x_bed = a["q"][0, 0, :3]
    assert np.all(np.abs(lying[:, 0] - x_bed[0]) < L) and np.all(np.abs(lying[:, 1] - x_bed[1]) < W)
    assert lying[:, 2].max() < bed_top + H - 0.1  # room under the canopy for the suit and the straps


def test_piece_keys_park_close_and_then_follow_pass_1():
    pts, _ = P.load_body()
    a = _fake_hull()
    tl = P.Timeline(COARSE, a, pts)
    hold = 1.3
    keys = tl.piece_keys("wall_left_front", hold, (0.0, 0.9, 0.0))
    times = [k.time for k in keys]
    assert times == sorted(times) and len(set(times)) == len(times)
    assert keys[0].position[1] - keys[-1].position[1] == pytest.approx(0.9, abs=1e-6)  # parked out to the side
    assert keys[-1].time == pytest.approx(hold + tl.shot0 + (len(a["q"]) - 1) / P.FPS_A)
    assert keys[-1].position == pytest.approx(tuple(a["q"][-1, 1, :3]), abs=1e-6)


def test_straps_arch_over_the_pilot():
    pts, _ = P.load_body()
    tl = P.Timeline(COARSE, _fake_hull(), pts)
    for x in (0.35, -0.3):
        path = np.array(P.strap_arch(tl, x))
        near = tl.lying[np.abs(tl.lying[:, 0] - x) < 0.02] + tl.body_in_bed
        for y, z in path[:, 1:]:
            under = near[np.abs(near[:, 1] - y) < 0.03]
            if len(under):
                assert z > under[:, 2].max() + 0.03
        assert path[0, 2] == path[-1, 2] == pytest.approx(P.BED_HE[2] + 0.004)


def test_the_pilot_shot_reads_back_as_a_moving_body(tmp_path):
    pytest.importorskip("pxr")
    from orrunfx.scene.usd_character import read_body

    pts, tris = P.load_body()
    a = _fake_hull(4)
    tl = P.Timeline(P.Shot(seconds=0.05, rotate=0.1, slide=0.1, close=0.05, launch=0.05), a, pts)
    usd = tmp_path / "pilot.usda"
    P.write_body_shot(usd, tl, pts, tris)
    b = read_body(usd)
    assert b.frames.shape[0] == int(np.ceil(tl.end * P.FPS_A)) + 1
    for k in (0, 5, len(b.frames) - 1):
        r, c = tl.body_transform(k / P.FPS_A)
        assert b.frames[k] == pytest.approx((pts - tl.c_body) @ r.T + c, abs=2e-5)


HAVE_ZOZO = False
if os.environ.get("ORRUNFX_ZOZO_ROOT"):
    from orrunfx.solvers import cloth_zozo as Z

    HAVE_ZOZO = Z.available()[0]


@pytest.mark.nightly
@pytest.mark.zozo
@pytest.mark.skipif(not HAVE_ZOZO, reason="ZOZO contact solver not installed (set ORRUNFX_ZOZO_ROOT)")
def test_whole_gate_coarse(tmp_path):
    pytest.importorskip("pxr")
    shot = P.Shot(seconds=1.0, spacing=0.03, resolution=0.06)
    ok, checks = P.run(tmp_path / "shot", shot, None, log=lambda *a: None)
    report = json.loads((tmp_path / "shot" / "report.json").read_text())
    assert report["passed"] == ok
    assert ok, [f"{n}: {d}" for n, p, d in checks if not p]


def test_only_the_pod_is_launched_the_rock_stays_put(tmp_path):
    pytest.importorskip("pxr")
    a = _fake_hull()
    s, tl, hold, _ = P.pilot_scene(P.Shot(resolution=0.08), a, tmp_path)
    rock = next(b for b in s.animated_boxes if b.name == "rock")
    assert len(rock.keys) == 1 and rock.keys[0].position == pytest.approx(COARSE.rock_centre)
    bed = next(b for b in s.animated_boxes if b.name == "bed")
    assert bed.keys[-1].time == pytest.approx(hold + tl.shot0 + (len(a["q"]) - 1) / P.FPS_A)


def _with_glass(a: dict) -> dict:
    """The fake pass 1 with its front canopy pane as two box-shaped glass shards (halves along x)."""
    from orrunfx.coupling.interfaces import box_planes

    i = a["names"].index("canopy_front")
    hx, hy, hz = a["half"][i]
    shard_half = np.array([hx / 2, hy, hz])
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * shard_half
    faces = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                      [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])  # fmt: skip
    names = [n for n in a["names"] if n != "canopy_front"]
    keep = [a["names"].index(n) for n in names]
    q = a["q"][:, keep]
    half = a["half"][keep]
    shards = {}
    for k, sx in enumerate((-1.0, 1.0)):
        n = f"canopy_front/{k}"
        qs = a["q"][:, i].copy()
        qs[:, 0] += sx * hx / 2
        q = np.concatenate([q, qs[:, None]], axis=1)
        half = np.concatenate([half, shard_half[None]])
        names.append(n)
        shards[n] = {"group": "canopy_front", "vertices": corners, "faces": faces, "interior": np.zeros(12, bool),
                     "hull": corners, "hull_faces": faces, "planes": np.array(box_planes(shard_half))}  # fmt: skip
    return {**a, "names": names, "half": half, "q": q, "shards": shards, "glue": {"canopy_front": (1, 1)}}


def test_shards_are_measured_by_their_own_shape():
    a = _with_glass(_fake_hull())
    x = np.random.default_rng(1).uniform(-2, 2, (400, 3)) + a["q"][0, 0, :3]
    for n in ("canopy_front/0", "bed"):
        i = a["names"].index(n)
        lp = np.abs(P._local(x, a["q"][0, i])) - a["half"][i]
        inside = np.all(lp < 0, axis=1)
        o = P.outside(a, i, x, a["q"][0, i])
        assert np.array_equal(o < 0, inside)
        # off a face the plane distance is exact
        face = (lp[:, 0] > 0) & (lp[:, 1] < 0) & (lp[:, 2] < 0)
        assert o[face] == pytest.approx(lp[face, 0])
    assert P.group_of(a, "canopy_front/1") == "canopy_front" and P.group_of(a, "bed") == "bed"


def test_the_glass_rides_the_setup_as_one_moving_mesh(tmp_path):
    pytest.importorskip("pxr")
    from orrunfx.scene.usd_character import read_body

    a = _with_glass(_fake_hull())
    pts, _ = P.load_body()
    tl = P.Timeline(COARSE, a, pts)
    assert P.write_shards_shot(tmp_path / "glass.usda", tl, a) == 2
    b = read_body(tmp_path / "glass.usda", prim="/Glass")
    i = a["names"].index("canopy_front/0")
    shard0 = b.frames[:, :8]
    lift = dict((p.name, p.parked) for p in P.pod_pieces())["canopy_front"][2]
    centre0 = a["q"][0, i, :3] + tl.launch_offset(0.0)
    assert shard0[0].mean(axis=0) == pytest.approx(centre0 + (0, 0, lift), abs=1e-4)  # parked up while open
    k = int(np.ceil(tl.shot0 * P.FPS_A))  # the first time code of the shot: on pass 1's flight
    flown = np.array(COARSE.velocity) * (k / P.FPS_A - tl.shot0)
    assert shard0[k].mean(axis=0) == pytest.approx(a["q"][0, i, :3] + flown, abs=1e-3)
    assert np.abs(np.diff(shard0, axis=0)).max() < 10.0 / P.FPS_A  # no jumps (< 10 m/s)


def test_pass_2_takes_the_glass_as_a_mesh_collider(tmp_path):
    pytest.importorskip("pxr")
    a = _with_glass(_fake_hull())
    s, tl, hold, _ = P.pilot_scene(P.Shot(resolution=0.08), a, tmp_path)
    glass = next(m for m in s.mesh_colliders if m.name == "canopy_glass")
    assert glass.hold == pytest.approx(hold) and glass.prim == "/Glass"
    assert not any(b.name.startswith("canopy_front") for b in s.animated_boxes)


@pytest.mark.slow
def test_the_canopy_shatters_into_glued_shards(hull):
    shards = [n for n in hull["names"] if "/" in n]
    assert len(shards) >= 10 and set(hull["glue"]) == {"canopy_front", "canopy_rear"}
    for n in shards:  # each shard knows its pane and its shape
        assert P.group_of(hull, n) in ("canopy_front", "canopy_rear") and len(hull["shards"][n]["planes"]) >= 4

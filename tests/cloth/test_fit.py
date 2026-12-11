# SPDX-License-Identifier: GPL-3.0-or-later
"""Measuring a character's body from its mesh (cloth/fit.py)."""

import math

import numpy as np
import pytest

from orrunfx.cloth.fit import measure, sections, tape

N = 48  # sides of each tube
POLY = 2 * N * math.sin(math.pi / N) / (2 * math.pi)  # a polygon's perimeter over its circle's


def tube(a, b, radius, rings=24):
    """A closed tube from a to b; radius(t) for t in 0..1 along it (elliptic with radius returning (rx, ry))."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = (b - a) / np.linalg.norm(b - a)
    u = np.cross(d, (0, 1, 0)) if abs(d[1]) < 0.9 else np.cross(d, (1, 0, 0))
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    pts, tris = [], []
    for i in range(rings + 1):
        t = i / rings
        rx, ry = radius(t)
        for k in range(N):
            ang = 2 * math.pi * k / N
            pts.append(a + (b - a) * t + u * rx * math.cos(ang) + v * ry * math.sin(ang))
    for i in range(rings):
        for k in range(N):
            p, q = i * N + k, i * N + (k + 1) % N
            tris += [(p, q, q + N), (p, q + N, p + N)]
    pts.append(a)
    pts.append(b)
    ca, cb = len(pts) - 2, len(pts) - 1
    for k in range(N):  # caps
        tris += [(ca, (k + 1) % N, k), (cb, rings * N + k, rings * N + (k + 1) % N)]
    return np.array(pts), np.array(tris)


def figure(height=1.7, chest=0.92, waist=0.74, hips=0.98, arm_angle=40.0):
    """Tubes standing in for a person: legs, torso with hips, waist and chest girths, A-pose arms."""
    H = height

    def torso_r(t):  # t from the crotch (0) to the shoulders (1)
        z = 0.47 + t * (0.82 - 0.47)
        prof = np.interp(z, [0.47, 0.51, 0.63, 0.72, 0.80, 0.82], [hips * 0.9, hips, waist, chest, chest * 0.95, chest * 0.9])
        r = prof / (2 * math.pi * POLY)
        return (r * 1.15, r / 1.15)  # wider than deep, so a circle stands in only roughly

    parts = [tube((0, 0, 0.47 * H), (0, 0, 0.82 * H), torso_r, rings=70), tube((0, 0, 0.83 * H), (0, 0, H), lambda t: (0.06, 0.07))]
    for s in (-1, 1):
        parts.append(tube((s * 0.09, 0, 0.0), (s * 0.09, 0, 0.46 * H), lambda t: (0.06, 0.06)))
        phi = math.radians(arm_angle)
        sh = np.array((s * 0.24, 0, 0.80 * H))
        parts.append(tube(sh, sh + 0.6 * np.array((s * math.cos(phi), 0, -math.sin(phi))), lambda t: (0.035, 0.035)))
    pts, tris, off = [], [], 0
    for p, t in parts:
        pts.append(p)
        tris.append(t + off)
        off += len(p)
    return np.concatenate(pts), np.concatenate(tris)


def test_a_cut_through_a_tube_is_one_loop_of_its_girth():
    p, t = tube((0, 0, 0), (0, 0, 1), lambda s: (0.1, 0.1))
    loops = sections(p, t, 0.5)
    assert len(loops) == 1
    assert tape(loops[0]) == pytest.approx(2 * math.pi * 0.1 * POLY, rel=1e-6)
    assert sections(p, t, 2.0) == []


def test_measuring_a_figure_finds_its_girths_and_arm_angle():
    want = {"height": 1.7, "chest": 0.92, "waist": 0.74, "hips": 0.98}
    p, t = figure(**want, arm_angle=40.0)
    m = measure(p, t)
    assert m["height"] == pytest.approx(1.7, abs=1e-6)
    # the torso is elliptic, so the tape reads a little more than the round profile it was built from
    for k in ("chest", "waist", "hips"):
        assert m[k] == pytest.approx(want[k], rel=0.03), k
    assert m["arm_angle"] == pytest.approx(40.0, abs=3.0)
    assert m["position"] == pytest.approx([0.0, 0.0], abs=1e-6)
    lv = m["levels"]
    assert lv["hips"] < lv["waist"] < lv["chest"] <= lv["armpits"]


def test_too_small_a_body_is_refused():
    p, t = tube((0, 0, 0), (0, 0, 0.1), lambda s: (0.1, 0.1))
    with pytest.raises(ValueError, match="standing figure"):
        measure(p, t)

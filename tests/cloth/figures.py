# SPDX-License-Identifier: GPL-3.0-or-later
"""Meshes standing in for characters, for the cloth tests: tubes for the torso, legs, arms and head."""

import math

import numpy as np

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


def figure(height=1.7, chest=0.92, waist=0.74, hips=0.98, arm_angle=40.0, stance=0.0):
    """Tubes standing in for a person: legs, torso with hips, waist and chest girths, A-pose arms.

    ``stance`` moves the feet out (each foot this far further from the middle than its hip).
    """
    H = height

    def torso_r(t):  # t from the crotch (0) to the shoulders (1)
        z = 0.47 + t * (0.82 - 0.47)
        prof = np.interp(z, [0.47, 0.51, 0.63, 0.72, 0.80, 0.82], [hips * 0.9, hips, waist, chest, chest * 0.95, chest * 0.9])
        r = prof / (2 * math.pi * POLY)
        return (r * 1.15, r / 1.15)  # wider than deep, so a circle stands in only roughly

    parts = [tube((0, 0, 0.47 * H), (0, 0, 0.82 * H), torso_r, rings=70), tube((0, 0, 0.80 * H), (0, 0, H), lambda t: (0.06, 0.07))]
    for s in (-1, 1):
        parts.append(tube((s * (0.09 + stance), 0, 0.0), (s * 0.09, 0, 0.49 * H), lambda t: (0.06, 0.06)))
        phi = math.radians(arm_angle)
        sh = np.array((s * 0.24, 0, 0.80 * H))
        parts.append(tube(sh, sh + 0.6 * np.array((s * math.cos(phi), 0, -math.sin(phi))), lambda t: (0.035, 0.035)))
    pts, tris, off = [], [], 0
    for p, t in parts:
        pts.append(p)
        tris.append(t + off)
        off += len(p)
    return np.concatenate(pts), np.concatenate(tris)

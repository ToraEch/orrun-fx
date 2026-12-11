# SPDX-License-Identifier: GPL-3.0-or-later
"""Take a character's body measurements from its mesh, the way a tailor's tape would.

The mesh is cut with horizontal planes; each cut is a set of closed loops (torso, arms, legs, hands).
A girth is the convex hull's perimeter of the torso loop, which is what a tape passed round the body
reads (it bridges hollows, such as between the breasts). Levels follow standard proportions of the
height: hips are the widest girth between 46 and 56 % of the height, the waist the narrowest between
58 and 68 %, the chest the widest from 68 % up to the armpits (where the arms join the cut). The
A-pose arm angle comes from the arm loops' centres between waist and armpit.

The result is the ``body`` of an outfit spec (cloth/outfit.py), so patterns are drafted to the character.
"""

from __future__ import annotations

import math

import numpy as np


def sections(points: np.ndarray, triangles: np.ndarray, z: float) -> list[np.ndarray]:
    """The loops where the plane at height z cuts the mesh, each as (K, 2) xy points (unordered)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    d = points[:, 2] - z
    side = d >= 0
    ts = side[triangles]
    crossing = triangles[ts.any(axis=1) & ~ts.all(axis=1)]
    if not len(crossing):
        return []
    segs, keys = [], {}
    for i, t in enumerate(crossing):
        seg = []
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            if side[a] != side[b]:
                w = d[a] / (d[a] - d[b])
                seg.append(points[a, :2] + (points[b, :2] - points[a, :2]) * w)
                keys.setdefault((min(a, b), max(a, b)), []).append(i)
        segs.append(seg)
    rows, cols = [], []
    for owners in keys.values():  # two segments that cut the same mesh edge are neighbours on a loop
        rows += owners[:1] * (len(owners) - 1)
        cols += owners[1:]
    n = len(segs)
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    count, label = connected_components(graph, directed=False)
    return [np.array([p for i in np.nonzero(label == c)[0] for p in segs[i]]) for c in range(count)]


def tape(loop: np.ndarray) -> float:
    """Girth a tape measure reads round a loop: its convex hull's perimeter."""
    from scipy.spatial import ConvexHull

    if len(loop) < 3:
        return 0.0
    return float(ConvexHull(loop).area)  # in 2D, "area" is the perimeter


def measure(points: np.ndarray, triangles: np.ndarray, step: float = 0.01) -> dict:
    """Height, chest, waist and hip girths [m], A-pose arm angle [deg] and the body's xy centre.

    ``points`` is the body standing upright (Z up, metres), arms away from the torso.
    """
    points = np.asarray(points, float)
    triangles = np.asarray(triangles, int)
    z0, z1 = float(points[:, 2].min()), float(points[:, 2].max())
    height = z1 - z0
    if height < 0.3:
        raise ValueError(f"the body is {height:.2f} m tall; measuring needs a standing figure")

    def torso(f):
        loops = [lp for lp in sections(points, triangles, z0 + f * height) if len(lp) >= 3]
        return max(loops, key=tape) if loops else None, loops

    fs = np.arange(0.46, 0.90, step / height)
    cuts = {round(f, 4): torso(f) for f in fs}
    girth = {f: tape(t) if t is not None else 0.0 for f, (t, _) in cuts.items()}

    def pick(lo, hi, fn):
        cand = [f for f in girth if lo <= f <= hi and girth[f] > 0]
        if not cand:
            raise ValueError("the body mesh has no torso between {lo:.0%} and {hi:.0%} of its height")
        return fn(cand, key=girth.get)

    f_hip = pick(0.46, 0.56, max)
    f_waist = pick(0.58, 0.68, min)
    # the armpits: going up from the waist, the first cut where the torso loop jumps (the arms joined it)
    ups = sorted(f for f in girth if f > f_waist)
    f_arm = ups[-1]
    for a, b in zip(ups[:-1], ups[1:], strict=True):
        if girth[b] > 1.15 * girth[a]:
            f_arm = a
            break
    f_chest = pick(0.68, max(f_arm, 0.68), max)
    cx, cy = np.mean(cuts[f_waist][0], axis=0)

    # arm angle: arm loops (beside the torso) between the waist and the armpits, centre heights against reach
    arm = []
    for f in ups:
        if f >= f_arm:
            break
        t, loops = cuts[f]
        for lp in loops:
            c = lp.mean(axis=0)
            if lp is not t and abs(c[0] - cx) > 0.1 and 0.15 < tape(lp) < 0.45:
                arm.append((abs(c[0] - cx), z0 + f * height))
    arm_angle = 45.0
    if len(arm) >= 4:
        x, z = np.array(arm).T
        slope = np.polyfit(x, z, 1)[0]  # dz per unit reach out from the body: steep = arms down
        arm_angle = float(np.clip(math.degrees(math.atan(abs(slope))), 10.0, 80.0))
    return {
        "height": round(height, 4), "chest": round(girth[f_chest], 4), "waist": round(girth[f_waist], 4),
        "hips": round(girth[f_hip], 4), "arm_angle": round(arm_angle, 1), "position": [round(float(cx), 4), round(float(cy), 4)],
        "levels": {k: round(float(z0 + f * height), 4)
                   for k, f in (("hips", f_hip), ("waist", f_waist), ("chest", f_chest), ("armpits", f_arm))},
    }  # fmt: skip

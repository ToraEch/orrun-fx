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


INSET = 0.85  # anchor boxes are this fraction of the largest box that fits inside the body's cut


def _inscribed(loop: np.ndarray, centre: np.ndarray) -> tuple[float, float]:
    """Half extents of the largest box, centred at ``centre`` with the loop's aspect, inside its hull."""
    from matplotlib.path import Path as MPath
    from scipy.spatial import ConvexHull

    hull = MPath(loop[ConvexHull(loop).vertices])
    ax, ay = np.abs(loop - centre).max(axis=0)
    lo, hi = 0.0, 1.0
    for _ in range(30):
        s = 0.5 * (lo + hi)
        corners = centre + np.array([[sx * ax * s, sy * ay * s] for sx in (-1, 1) for sy in (-1, 1)])
        lo, hi = (s, hi) if hull.contains_points(corners).all() else (lo, s)
    return float(ax * lo), float(ay * lo)


def mesh_frame(points: np.ndarray, triangles: np.ndarray, step: float = 0.01):
    """A mannequin frame (cloth/outfit.Frame) read off a real body mesh, for drafting and placing garments.

    Levels, the torso's sizes, legs and arms come from horizontal cuts. Its boxes sit inside the body
    (``INSET`` of the largest box that fits each cut), so they never touch the cloth: they only anchor
    what garments hang from (a waistband's slide, a cape's pins), while the body mesh is what the cloth
    rests on. ``body_radius`` is the body's own reach from its axis at each height.
    """
    from .outfit import Frame
    from .pattern import euler_from_matrix

    points = np.asarray(points, float)
    triangles = np.asarray(triangles, int)
    m = measure(points, triangles, step)
    lv = m["levels"]
    H = m["height"]
    z0 = float(points[:, 2].min())
    cx, cy = m["position"]
    axis = np.array([cx, cy])
    zs_grid = np.arange(z0 + 0.5 * step, z0 + H, step)
    cuts = [[lp for lp in sections(points, triangles, z) if len(lp) >= 3] for z in zs_grid]

    def at(z):
        return cuts[int(np.clip(round((z - zs_grid[0]) / step), 0, len(cuts) - 1))]

    def torso_loop(z):
        loops = at(z)
        return max(loops, key=tape) if loops else None

    # crotch: going up from the knees, the first cut whose largest loop surrounds the body axis
    from matplotlib.path import Path as MPath
    from scipy.spatial import ConvexHull

    def surrounds(lp):
        return MPath(lp[ConvexHull(lp).vertices]).contains_point(axis)

    z_crotch = z0 + 0.47 * H
    for z in zs_grid[(zs_grid > z0 + 0.35 * H) & (zs_grid < lv["hips"])]:
        lp = torso_loop(z)
        if lp is not None and surrounds(lp):
            z_crotch = float(z)
            break
    # shoulders: going up from the armpits, where the cut narrows to the neck
    z_shoulder = z0 + 0.818 * H
    chest_g = m["chest"]
    lv = dict(lv)
    # where the arms never join the torso's cut (arms held well away, or a body built of parts), the
    # armpits are read as the top of the torso: below it, whatever measure() found
    top = [z for z in zs_grid[zs_grid > lv["waist"]] if (lp := torso_loop(z)) is not None and tape(lp) >= 0.55 * chest_g]
    if top and lv["armpits"] > max(top) - 0.05:
        lv["armpits"] = max(max(top) - 0.05, lv["waist"] + 0.1)
    for z in zs_grid[zs_grid > lv["armpits"]]:
        lp = torso_loop(z)
        if lp is not None and tape(lp) < 0.55 * chest_g:
            z_shoulder = float(z) - step
            break
    z_waist = lv["waist"]
    z_hip = z_waist - 0.03
    z_chest = max(lv["armpits"] - 0.04, z_waist + 0.06)
    z_knee, z_ankle = z0 + 0.285 * H, z0 + 0.04 * H

    def box_over(zlo, zhi, loop_at=torso_loop, centre=axis):
        """The largest box (with the body's aspect at each cut) inside every cut from zlo to zhi."""
        sizes = []
        for z in np.linspace(zlo + 0.005, zhi - 0.005, 7):
            lp = loop_at(z)
            if lp is None or (centre is not None and not surrounds(lp)):
                continue  # a leg's cut below the crotch: the box cannot sit there
            sizes.append(_inscribed(lp, centre if centre is not None else lp.mean(axis=0)))
        return tuple(np.min(sizes, axis=0)) if sizes else (0.03, 0.03)

    def outer_over(zlo, zhi):
        """Half extents of the body's cuts from zlo to zhi about its axis: its reach, for laying out."""
        ext = [np.abs(lp - axis).max(axis=0) for z in np.linspace(zlo + 0.005, zhi - 0.005, 7) if (lp := torso_loop(z)) is not None]
        return tuple(float(v) for v in np.max(ext, axis=0)) if ext else (0.1, 0.07)

    # anchors (inside the body) and layout sizes (the body's reach): the frame's torso, waist and pelvis
    # are the reach, as on the box mannequin, where the boxes are the body
    # (the torso anchor stops at the armpits: above them the cut takes in the arms and then narrows to the neck)
    z_arm = max(lv["armpits"], z_chest + 0.03)
    anchor = {"torso": box_over(z_chest, z_arm), "waist": box_over(z_hip, z_chest), "pelvis": box_over(z_crotch, z_hip)}
    torso = outer_over(z_chest, lv["armpits"])
    waist = outer_over(z_hip, z_chest)
    pelvis = outer_over(z_crotch, z_hip)

    # legs: the two loops at mid thigh
    zt = 0.5 * (z_crotch + z_knee)
    legs = sorted(at(zt), key=tape)[-2:]
    leg_x = float(np.mean([abs(lp.mean(axis=0)[0] - cx) for lp in legs])) if len(legs) == 2 else 0.037 * H + 0.03
    def leg_loop(z):  # the loop of the left leg (x > axis) at this height
        cand = [lp for lp in at(z) if lp.mean(axis=0)[0] > cx + 0.02]
        return max(cand, key=tape) if cand else None

    leg_ab = (0.037 * H, 0.04 * H)
    if legs:  # the thigh's reach about its own centre, for laying trouser legs around it
        ext = [(lp.max(axis=0) - lp.min(axis=0)) / 2 for z in np.linspace(z_knee + 0.01, z_crotch - 0.01, 7) if (lp := leg_loop(z)) is not None]
        if ext:
            leg_ab = tuple(float(v) for v in np.max(ext, axis=0))

    # arms: loops beside the torso between waist and armpits give the arm's line and thickness
    arm_pts, arm_g, arm_z = [], [], []
    for z in zs_grid[(zs_grid > z_waist) & (zs_grid < lv["armpits"])]:
        t = torso_loop(z)
        for lp in at(z):
            c = lp.mean(axis=0)
            if lp is not t and c[0] - cx > 0.1 and 0.12 < tape(lp) < 0.45:
                arm_pts.append((c[0] - cx, c[1], z))
                arm_g.append(tape(lp))
                arm_z.append(z)
    # every arm cut above the crotch (the left arm, mirrored for the right): centre and reach from it
    arm_all = []
    for z in zs_grid[(zs_grid > z_crotch) & (zs_grid < lv["armpits"])]:
        t = torso_loop(z)
        for lp in at(z):
            c = lp.mean(axis=0)
            if lp is not t and c[0] - cx > 0.1:
                arm_all.append(((float(c[0] - cx), float(c[1]), float(z)), float(np.linalg.norm(lp - c, axis=1).max())))
    phi = math.radians(m["arm_angle"])
    arm_r = float(np.median(arm_g) / (2 * math.pi)) if arm_g else 0.026 * H
    z_joint = z_shoulder - arm_r
    line = None
    if len(arm_pts) >= 3:  # the upper arm's centre line through its cuts (it may reach forward as well as out)
        a = np.array(arm_pts)
        a = a[a[:, 2] >= np.median(a[:, 2])]  # the upper half: below it the elbow bends
        mid = a.mean(axis=0)
        d = np.linalg.svd(a - mid)[2][0]
        d = d if d[2] < 0 else -d
        if d[2] < -0.2:
            line = (mid, d)
    if line is not None:
        mid, d = line
        j_local = mid + d * (z_joint - mid[2]) / d[2]  # where the line reaches the shoulder joint's height
        reach, y_joint = float(j_local[0]), float(j_local[1])
    else:
        reach, y_joint, d = torso[0] + arm_r, cy, np.array([math.cos(phi), 0.0, -math.sin(phi)])
    if line is None or abs(y_joint - cy) > torso[1]:  # a bent arm's line can miss the shoulder: keep it level
        y_joint = cy
    out_x = float(np.abs(points[:, 0] - cx).max())
    arm_len = float(max((out_x - reach) / max(math.cos(phi), 0.2), 0.3 * H))
    joints, dirs, parts = {}, {}, []
    for part, zlo, zhi in (("torso", z_chest, z_arm), ("waist", z_hip, z_chest), ("pelvis", z_crotch, z_hip)):
        hx, hy = anchor[part]
        parts.append((part, (cx, cy, 0.5 * (zlo + zhi)), (INSET * hx, INSET * hy, 0.5 * (zhi - zlo) - 0.004), (0.0, 0.0, 0.0)))
    neck_top = z_shoulder + 0.05 * H
    nx, ny = box_over(z_shoulder + 0.01, neck_top)
    parts.append(("neck", (cx, cy, 0.5 * (z_shoulder + 0.01 + neck_top)), (INSET * nx, INSET * ny, 0.5 * (neck_top - z_shoulder - 0.01) - 0.004), (0, 0, 0)))
    d_l = np.asarray(d, float) / np.linalg.norm(d)
    for side, sx in (("l", 1.0), ("r", -1.0)):
        j = np.array([cx + sx * reach, y_joint, z_joint])
        dv = d_l * (sx, 1.0, 1.0)
        joints[side], dirs[side] = j, dv
        ay = np.cross((0.0, 0.0, 1.0), dv)
        ay /= np.linalg.norm(ay)
        rot = euler_from_matrix(np.column_stack([dv, ay, np.cross(dv, ay)]))
        del rot  # arms and legs need no anchors: nothing hangs from them, and the body holds the cloth

    # the body's reach from its axis at each height (arms left out): what start poses must clear
    rad = np.zeros(len(zs_grid))
    for i, (z, loops) in enumerate(zip(zs_grid, cuts, strict=True)):
        keep = []
        t = max(loops, key=tape) if loops else None
        for lp in loops:
            c = lp.mean(axis=0)
            arm = lp is not t and abs(c[0] - cx) > 0.1 and z > z_crotch
            if not arm:
                keep.append(lp)
        if keep:
            rad[i] = max(float(np.linalg.norm(lp - axis, axis=1).max()) for lp in keep)

    # the head, for laying out a hood around it: its bounding box (used for layout only, not built)
    head = points[points[:, 2] > neck_top]
    if len(head):
        lo, hi = head.min(axis=0), head.max(axis=0)
        parts.append(("head", tuple((lo + hi) / 2), tuple((hi - lo) / 2), (0, 0, 0)))

    class MeshFrame(Frame):
        layout_only = ("head",)
        crotch_blend = (-0.035, 0.0)

        def waist_quarter(self, o, sx, sy, z):  # the body's own cut (its hull, so a navel is bridged)
            lp = torso_loop(z)
            if lp is None:
                return Frame.waist_quarter(self, o, sx, sy, z)
            from scipy.spatial import ConvexHull

            h = lp[ConvexHull(lp).vertices] - axis
            ang = np.arctan2(h[:, 1], h[:, 0])
            rad = np.hypot(h[:, 0], h[:, 1])
            k = np.argsort(ang)
            ang, rad = np.concatenate([ang[k] - 2 * np.pi, ang[k], ang[k] + 2 * np.pi]), np.tile(rad[k], 3)
            t0 = math.atan2(sy, 0.0)  # the centre line
            t1 = 0.0 if sx > 0 else math.pi  # the side
            if t1 - t0 > math.pi:
                t1 -= 2 * math.pi
            if t0 - t1 > math.pi:
                t1 += 2 * math.pi
            th = np.linspace(t0, t1, 13)
            r = np.interp(th, ang, rad) + o  # (a polygon's radius between its corners runs a little inside: o covers it)
            q = np.column_stack([r * np.cos(th), r * np.sin(th)])
            q[0, 0], q[-1, 1] = 0.0, 0.0
            return q + axis - (cx, cy)

        def arm_reach(self, side, t0, t1):  # the arm's cuts down to the hand: an elbow may bend away from the line
            j, d = self.joints[side], self.arm_dir[side]
            best = Frame.arm_reach(self, side, t0, t1)
            for c, r in arm_all:
                c = np.array([cx + (c[0] if side == "l" else -c[0]), c[1], c[2]])
                t = float(np.dot(c - j, d))
                if t0 - 0.03 <= t <= t1 + 0.03:
                    best = max(best, float(np.linalg.norm(c - j - t * d)) + r)
            return best

        def leg_at(self, z):  # the leg's own cut at this height (the legs lean out on a real body)
            i = int(np.clip(np.searchsorted(leg_z, z), 0, len(leg_z) - 1)) if len(leg_z) else -1
            if i < 0:
                return Frame.leg_at(self, z)
            j = max(i - 1, 0)
            w = 0.0 if leg_z[i] == leg_z[j] else float(np.clip((z - leg_z[j]) / (leg_z[i] - leg_z[j]), 0, 1))
            return tuple(float(v) for v in leg_tab[j] * (1 - w) + leg_tab[i] * w)

        def body_radius(self, z):  # noqa: D401 - same meaning as Frame.body_radius
            return np.interp(np.asarray(z, float), zs_grid, rad, left=0.0, right=0.0)

    # garments are laid on superellipses (power 4) around the mannequin's boxes, 2**0.25 past the box:
    # the frame's boxes are the ones whose superellipse is the body's own reach
    k = 2**-0.25
    leg_z, leg_tab = [], []
    for z in zs_grid[(zs_grid > z0 + 0.02) & (zs_grid < z_crotch - 0.01)]:
        lp = leg_loop(z)
        if lp is not None:
            lo_, hi_ = lp.min(axis=0), lp.max(axis=0)
            c_ = (lo_ + hi_) / 2
            leg_z.append(float(z))
            leg_tab.append(np.array([c_[0] - cx, c_[1], k * (hi_[0] - lo_[0]) / 2, k * (hi_[1] - lo_[1]) / 2]))
    leg_z = np.array(leg_z)
    torso, waist, pelvis = ((k * a, k * b) for a, b in (torso, waist, pelvis))
    leg_ab = (k * leg_ab[0], k * leg_ab[1])
    return MeshFrame(cx, cy, z_shoulder, z_waist, z_crotch, z_knee, z_ankle, torso, waist, pelvis, z_chest, z_hip, arm_r,
                     joints, dirs, arm_len, (leg_x, leg_ab[0], leg_ab[1]), parts), m  # fmt: skip

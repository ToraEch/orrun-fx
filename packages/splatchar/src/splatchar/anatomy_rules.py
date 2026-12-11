# SPDX-License-Identifier: GPL-3.0-or-later
"""The anatomy validator: rules that keep a body buildable, human or alien.

Every rule measures geometry instead of trusting labels. A muscle's action is
read from how its length changes when a joint turns (its moment arm), not from
its ``group``. So a biceps placed behind the elbow is caught, an alien's third
arm must bring muscles that actually move it, and a human must also agree with
the atlas and with population ranges.

Rules for every body plan (structural):
  joint_spec_joint      a joint spec names a joint the skeleton lacks
  muscle_crosses_nothing a muscle's ends do not move relative to each other
  dof_unactuated        a degree of freedom has no muscle turning it one way (error at rest and mid-range)
  dof_weak              ... or only near one end of its range (warning)
  muscle_unanchored     an attachment is far from the bone of its joint
  muscle_through_bone   a muscle's belly runs inside a bone (error at rest, warning in extreme poses)
  muscle_overlap        one muscle's belly runs inside another
  muscle_outside_skin   a muscle pokes through the skin (muscle_shallow: no room for fat)
  muscle_overstretch    a muscle would have to stretch or shorten past what fibres can at a joint limit
  muscle_volume         stored rest volume disagrees with the drawn shape
  muscle_asymmetric / muscle_unpaired   left and right sides disagree

Extra rules for the human body plan (population data):
  joint_limit_beyond_human  a joint limit exceeds normal human range of motion
  muscle_action_mismatch    a known muscle moves a joint the wrong way (atlas)
  muscle_unknown            a muscle is not in the atlas (warning)
  segment_proportion        a limb segment is far from human proportions
"""

from __future__ import annotations

import json
from functools import cache
from importlib import resources

import numpy as np

from .issues import Issue
from .muscles import MuscleField, path_points, pose_world, resample_path, triangles, vertex_normals
from .skeleton import mirror_name

# Normal adult active range of motion, degrees from the anatomical position, (min, max).
# Values follow the AAOS normal ranges (Greene and Heckman 1994) and the AMA Guides,
# rounded; negative is the opposite motion (extension, adduction, external rotation,
# supination, plantarflexion, eversion).
HUMAN_ROM: dict[str, dict[str, tuple[float, float]]] = {
    "shoulder": {"flexion": (-60, 180), "abduction": (-40, 180), "internal_rotation": (-90, 70)},
    "elbow": {"flexion": (-10, 150), "pronation": (-80, 80)},
    "forearm": {"pronation": (-80, 80)},
    "wrist": {"flexion": (-70, 80), "radial_deviation": (-30, 20)},
    "hip": {"flexion": (-30, 120), "abduction": (-30, 45), "internal_rotation": (-45, 40)},
    "knee": {"flexion": (-10, 135), "internal_rotation": (-30, 30)},
    "ankle": {"dorsiflexion": (-50, 20), "inversion": (-15, 35)},
    "spine": {"flexion": (-25, 80), "lateral_flexion": (-35, 35), "rotation": (-45, 45)},
    "neck": {"flexion": (-55, 45), "lateral_flexion": (-45, 45), "rotation": (-80, 80)},
}
ROM_SLACK = 15.0  # degrees past the normal range that flexible people reach

# Segment length as a share of standing height (Drillis and Contini 1966), by the role of
# the joint at the segment's top.
HUMAN_SEGMENTS = {"shoulder": 0.186, "elbow": 0.146, "hip": 0.245, "knee": 0.246}
SEGMENT_WARN = (0.75, 1.3)  # ratio to the mean that is unusual
SEGMENT_ERROR = (0.5, 2.0)  # ratio that no human has

ROLE_GROUPS = {"elbow": {"elbow", "forearm"}, "forearm": {"elbow", "forearm"}}

MOMENT_ARM_MIN = 0.002  # metres; below this a muscle barely turns the joint
FIBRE_RANGE = (0.45, 1.8)  # belly length / rest belly length a muscle can reach
ANCHOR_TOLERANCE = 0.03  # metres beyond the bone surface an attachment may sit (tendon, aponeurosis)
DELTA = np.radians(2.0)


@cache
def muscle_atlas() -> dict:
    return json.loads(resources.files("splatchar").joinpath("data/muscle_atlas.json").read_text())["muscles"]


def base_name(name: str) -> str:
    return name[:-2] if name.endswith((".L", ".R")) else name


# ---------------------------------------------------------------- geometry helpers
def crossed_joints(sk, origin: str, insertion: str) -> list[str]:
    """Joints whose rotation moves the insertion relative to the origin."""

    def chain(j):
        out = []
        i = sk.index(j)
        while i >= 0:
            out.append(i)
            i = sk.parents[i]
        return out

    a, b = chain(origin), chain(insertion)
    common = next(x for x in a if x in b) if set(a) & set(b) else -1
    crossed = [x for x in a if x != common and (common < 0 or a.index(x) < a.index(common))]
    crossed += [x for x in b if x != common and (common < 0 or b.index(x) < b.index(common))]
    return [sk.joints[x] for x in crossed]


def moment_arm(ch, m, joint: str, dof: str, base: dict | None = None, at: float = 0.0) -> float:
    """-dL/dtheta in metres: positive when the muscle shortens as the dof angle grows."""
    sk = ch.skeleton

    def length(angle):
        ang = {j: dict(v) for j, v in (base or {}).items()}
        ang.setdefault(joint, {})[dof] = angle
        p = path_points(sk, m, pose_world(ch, ang))
        return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())

    a = np.radians(at)
    return -(length(np.degrees(a + DELTA)) - length(np.degrees(a - DELTA))) / (2 * DELTA)


def _segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)


def _closed(tris: np.ndarray) -> bool:
    e = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    return bool((counts == 2).all())


def winding_number(points: np.ndarray, verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Generalised winding number (Jacobson et al. 2013): about 1 inside a closed mesh,
    about 0 outside; sums over overlapping closed shells."""
    out = np.zeros(len(points))
    A0, B0, C0 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    for s in range(0, len(points), 256):
        p = points[s : s + 256, None, :]
        a, b, c = A0[None] - p, B0[None] - p, C0[None] - p
        la, lb, lc = (np.linalg.norm(x, axis=2) for x in (a, b, c))
        det = np.einsum("pti,pti->pt", a, np.cross(b, c))
        den = (
            la * lb * lc
            + np.einsum("pti,pti->pt", a, b) * lc
            + np.einsum("pti,pti->pt", b, c) * la
            + np.einsum("pti,pti->pt", c, a) * lb
        )
        out[s : s + 256] = 2 * np.arctan2(det, den).sum(1) / (4 * np.pi)
    return out


def signed_volume(pts: np.ndarray, tris: np.ndarray) -> float:
    """Volume enclosed by the faces about their centroid: negative when they face inward."""
    c = pts.mean(0)
    p = pts[tris] - c
    return float(np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() / 6)


class SkinDepth:
    """Signed depth of points under a body's skin (positive inside, metres)."""

    def __init__(self, body):
        self.pts = np.asarray(body.points, np.float64)
        self.tris = triangles(body)
        self.closed = _closed(self.tris)
        if self.closed:
            # overlapping shells (a chest and an arm): only points on the union's boundary count
            self.outer = self.pts[winding_number(self.pts, self.pts, self.tris) < 1.0]
        else:
            self.outer = self.pts
            self.normals = vertex_normals(self.pts, self.tris)
        self.volume = signed_volume(self.pts, self.tris)

    def __call__(self, samples: np.ndarray) -> np.ndarray:
        dist = np.linalg.norm(samples[:, None, :] - self.outer[None, :, :], axis=2)
        d = dist.min(1)
        if self.closed:
            inside = winding_number(samples, self.pts, self.tris) > 0.5
        else:  # open surface: side of the nearest vertex's normal
            near = dist.argmin(1)
            inside = np.einsum("ij,ij->i", samples - self.pts[near], self.normals[near]) < 0
        return np.where(inside, d, -d)


# ---------------------------------------------------------------- the checks
def check_character(ch) -> list[Issue]:
    out: list[Issue] = []

    def err(code, path, msg):
        out.append(Issue(code, "error", str(path), msg))

    def warn(code, path, msg):
        out.append(Issue(code, "warning", str(path), msg))

    sk = ch.skeleton
    names = set(sk.joints)
    for js in ch.joint_specs:
        if js.joint not in names:
            err("joint_spec_joint", js.joint, f"joint spec for {js.joint!r}, which the skeleton does not have")
    specs = {js.joint: js for js in ch.joint_specs if js.joint in names}
    human = ch.body_plan == "human"
    muscles = list(ch.muscles)
    if muscles and not any(js.dofs for js in specs.values()):
        warn("no_joint_specs", "/", "no joint degrees of freedom are declared; joint and action rules were skipped")

    field = MuscleField(ch)
    rest = field.at_pose()
    bones = field.bones

    # what each muscle crosses
    crosses = {}
    for m in muscles:
        crossed = crossed_joints(sk, m.origin_joint, m.insertion_joint)
        crosses[m.name] = crossed
        moving = [j for j in crossed if j in specs and specs[j].dofs] if specs else crossed
        if not crossed or (specs and not moving and any(js.dofs for js in specs.values())):
            err(
                "muscle_crosses_nothing",
                m.name,
                f"{m.name} spans no joint that moves ({m.origin_joint} to {m.insertion_joint}), so it can move nothing",
            )

    # every degree of freedom needs a muscle on each side
    for j, js in specs.items():
        for d in js.dofs:
            users = [m for m in muscles if j in crosses[m.name]]
            span = d.max_deg - d.min_deg
            probes = [("rest", 0.0, True), ("mid-range", d.min_deg + 0.5 * span, True)]
            probes += [
                ("near minimum", d.min_deg + 0.15 * span, False),
                ("near maximum", d.max_deg - 0.15 * span, False),
            ]
            for label, angle, hard in probes:
                arms = {m.name: moment_arm(ch, m, j, d.name, at=angle) for m in users}
                for sign, word in ((1, "positive"), (-1, "negative")):
                    if not any(sign * a >= MOMENT_ARM_MIN for a in arms.values()):
                        msg = f"nothing turns {j} {d.name} in the {word} direction at {label} ({angle:.0f} deg)"
                        (err if hard else warn)("dof_unactuated" if hard else "dof_weak", j, msg)

    # attachments sit on their bones
    for m in muscles:
        p = path_points(sk, m, sk.bind)
        for end, joint, point in (("origin", m.origin_joint, p[0]), ("insertion", m.insertion_joint, p[-1])):
            segs = [(a, b, r) for owner, ji, a, b, r in bones if sk.joints[ji] == joint]
            if not segs:
                continue
            gap = min(float(_segment_distance(point[None], a, b)[0]) - r for a, b, r in segs)
            if gap > ANCHOR_TOLERANCE:
                err(
                    "muscle_unanchored",
                    m.name,
                    f"{m.name} {end} is {gap * 100:.1f} cm from the surface of the {joint} bone",
                )

    # bellies: inside bone, inside each other, inside the skin
    owners = rest.owner
    bone_rows = [r for r, o in enumerate(owners) if o.startswith("bone:")]
    t_belly = np.linspace(0.3, 0.7, 7)
    axes = {m.name: resample_path(path_points(sk, m, sk.bind), t_belly) for m in muscles}
    if bone_rows:
        for m in muscles:
            d = np.stack([_rows(rest, [r], axes[m.name]) for r in bone_rows]).min(0)
            if (d < 0).any():
                err("muscle_through_bone", m.name, f"{m.name} runs through bone at rest")
    for m in muscles:
        for n in muscles:
            if n.name == m.name:
                continue
            rows = [r for r, o in enumerate(owners) if o == n.name]
            if (_rows(rest, rows, axes[m.name]) < 0).sum() >= 3:
                err("muscle_overlap", m.name, f"the belly of {m.name} runs inside {n.name}")
    if len(ch.body.points) > 3 and muscles:
        fat = ch.body.fat_thickness
        min_fat = float(np.min(fat)) if fat is not None and len(fat) else 0.0
        skin = SkinDepth(ch.body)
        if skin.volume < 0:
            err(
                "skin_inside_out",
                "/",
                "the body's faces point inward; normals, relighting and depth checks will be wrong",
            )
        rings = {m.name: _surface_samples(rest, m.name) for m in muscles}
        all_depth = skin(np.concatenate(list(rings.values())))
        at = 0
        for m in muscles:
            depth = all_depth[at : at + len(rings[m.name])]
            at += len(rings[m.name])
            if not len(depth):
                continue
            if depth.min() < -0.001:
                err(
                    "muscle_outside_skin",
                    m.name,
                    f"{m.name} pokes {-depth.min() * 1000:.0f} mm through the skin",
                )
            elif depth.min() < 0.5 * min_fat:
                warn("muscle_shallow", m.name, f"{m.name} leaves less than half the fat layer under the skin")

    # stored volume matches the shape
    for m in muscles:
        geo = field.rest_volume[m.name]
        from .muscles import SAMPLES, _profile, profile_volume

        drawn = profile_volume(_profile(m.radii, np.linspace(0, 1, SAMPLES)), field.rest_length[m.name])
        if m.rest_volume and not 0.75 < geo / max(drawn, 1e-12) < 1.33:
            err(
                "muscle_volume",
                m.name,
                f"{m.name} stores {geo * 1e6:.0f} cm3 but its shape holds {drawn * 1e6:.0f} cm3",
            )

    # joint limits: fibres must reach, bellies must not pass through bone
    wraps: dict[str, list[str]] = {}
    for j, js in specs.items():
        users = [m for m in muscles if j in crosses[m.name]]
        for d in js.dofs:
            for angle in (d.min_deg, d.max_deg):
                if angle == 0:
                    continue
                f = field.at_pose(pose_world(ch, {j: {d.name: angle}}))
                for m in users:
                    st = f.muscles[m.name]
                    if not FIBRE_RANGE[0] <= st.belly_ratio <= FIBRE_RANGE[1]:
                        err(
                            "muscle_overstretch",
                            m.name,
                            f"at {j} {d.name} {angle:.0f} deg, {m.name}'s belly would be {st.belly_ratio:.2f} "
                            f"times its rest length (fibres reach {FIBRE_RANGE[0]}-{FIBRE_RANGE[1]})",
                        )
                    if bone_rows:
                        ax = resample_path(path_points(sk, m, pose_world(ch, {j: {d.name: angle}})), t_belly)
                        bd = np.stack([_rows(f, [r], ax) for r in bone_rows]).min(0)
                        if (bd < 0).sum() >= 2:
                            wraps.setdefault(m.name, []).append(f"{j} {d.name} {angle:.0f}")
    for name, poses in wraps.items():
        warn(
            "muscle_wraps_bone",
            name,
            f"{name} cuts through bone at {', '.join(poses)} deg; it needs a via point or wrap surface there",
        )

    # left and right agree
    by_name = {m.name: m for m in muscles}
    sides = {n[-2:] for n in by_name if n.endswith((".L", ".R"))}
    for m in muscles:
        other = mirror_name(m.name)
        if other == m.name:
            continue
        if other not in by_name:
            if len(sides) == 2:
                warn("muscle_unpaired", m.name, f"{m.name} has no {other}")
            continue
        if m.name.endswith(".R"):
            continue
        o = by_name[other]
        mir = np.array([-1.0, 1.0, 1.0])
        ok = (
            len(m.radii) == len(o.radii)
            and np.allclose(m.radii, o.radii, rtol=0.1, atol=1e-3)
            and np.allclose(np.asarray(m.origin_offset) * mir, o.origin_offset, atol=0.01)
            and np.allclose(np.asarray(m.insertion_offset) * mir, o.insertion_offset, atol=0.01)
        )
        if not ok:
            warn("muscle_asymmetric", m.name, f"{m.name} and {other} differ by more than 10 percent or 1 cm")

    if human:
        _human_rules(ch, specs, muscles, crosses, err, warn)
    return out


def _rows(f, rows, pts) -> np.ndarray:
    from .muscles import round_cone_sdf

    if not rows:
        return np.full(len(pts), np.inf)
    return np.min([round_cone_sdf(pts, f.a[r], f.b[r], f.ra[r], f.rb[r]) for r in rows], axis=0)


def _surface_samples(f, name: str, around: int = 8) -> np.ndarray:
    """Points on a muscle's surface: rings around each segment's middle."""
    out = []
    for r, o in enumerate(f.owner):
        if o != name:
            continue
        a, b = f.a[r], f.b[r]
        c = 0.5 * (a + b)
        rad = 0.5 * (f.ra[r] + f.rb[r])
        ax = b - a
        if np.linalg.norm(ax) < 1e-9:
            continue
        ax = ax / np.linalg.norm(ax)
        u = np.cross(ax, [0.0, 0.0, 1.0] if abs(ax[2]) < 0.9 else [1.0, 0.0, 0.0])
        u /= np.linalg.norm(u)
        v = np.cross(ax, u)
        ang = np.linspace(0, 2 * np.pi, around, endpoint=False)
        out.append(c + rad * (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v))
    return np.concatenate(out) if out else np.zeros((0, 3))


def _human_rules(ch, specs, muscles, crosses, err, warn):
    # ranges of motion
    for j, js in specs.items():
        rom = HUMAN_ROM.get(js.role, {})
        for d in js.dofs:
            if d.name not in rom:
                continue
            lo, hi = rom[d.name]
            a_lo, a_hi = d.min_deg + d.rest_deg, d.max_deg + d.rest_deg
            if a_lo < lo - ROM_SLACK or a_hi > hi + ROM_SLACK:
                err(
                    "joint_limit_beyond_human",
                    j,
                    f"{j} {d.name} reaches {a_lo:.0f} to {a_hi:.0f} deg; humans reach about {lo} to {hi}",
                )
    # muscle actions against the atlas
    atlas = muscle_atlas()
    for m in muscles:
        entry = atlas.get(base_name(m.name))
        if entry is None:
            warn("muscle_unknown", m.name, f"{m.name} is not in the human muscle atlas; its actions are unchecked")
            continue
        for role, actions in entry["actions"].items():
            group = ROLE_GROUPS.get(role, {role})
            for j in crosses[m.name]:
                js = specs.get(j)
                if js is None or js.role not in group:
                    continue
                dofs = {d.name for d in js.dofs}
                for dof, sign in actions.items():
                    if dof not in dofs:
                        continue
                    arm = moment_arm(ch, m, j, dof)
                    if sign * arm < MOMENT_ARM_MIN / 2:
                        verb = "+" if sign > 0 else "-"
                        err(
                            "muscle_action_mismatch",
                            m.name,
                            f"{m.name} should drive {j} {verb}{dof} but its moment arm is {arm * 1000:+.1f} mm; "
                            "check its attachments and via points",
                        )
    # proportions
    height = ch.measurements.get("height_cm")
    if height:
        H = height / 100.0
        sk = ch.skeleton
        pos = sk.bind[:, :3, 3]
        for j, js in specs.items():
            mean = HUMAN_SEGMENTS.get(js.role)
            if mean is None:
                continue
            i = sk.index(j)
            kids = [c for c, p in enumerate(sk.parents) if p == i]
            if not kids:
                continue
            length = max(float(np.linalg.norm(pos[c] - pos[i])) for c in kids)
            ratio = length / (mean * H)
            if not SEGMENT_ERROR[0] <= ratio <= SEGMENT_ERROR[1]:
                err("segment_proportion", j, f"{j} segment is {ratio:.2f} times the human mean for its height")
            elif not SEGMENT_WARN[0] <= ratio <= SEGMENT_WARN[1]:
                warn("segment_proportion", j, f"{j} segment is {ratio:.2f} times the human mean for its height")

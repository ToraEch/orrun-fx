# SPDX-License-Identifier: GPL-3.0-or-later
"""The anatomy stand-in: a left arm and chest with real shoulder and elbow anatomy.

The stub arm (``stub.py``) is a bare tube with two muscles so the other layers can
start. This one is what the anatomy core is tested on until the MHR body lands:
chest, scapula (as extra bone segments on the clavicle joint), humerus and
forearm, fourteen muscles placed from standard anatomy (see
``data/muscle_atlas.json``), joint degrees of freedom with human limits, and a
skin that is shrink-wrapped around the muscles with a fat layer on top.

Coordinates are the package's: metres, Z up, the character faces -Y, its left
is +X, A-pose (the arm hangs 45 degrees from horizontal).
"""

from __future__ import annotations

import numpy as np

from .anatomy import Dof, FatLayer, JointSpec, Muscle, Organ
from .muscles import MuscleField
from .package import Body, Character
from .skeleton import Skeleton
from .stub import ARM_DIR, LOWER, SHOULDER, UPPER

LAT = np.array([ARM_DIR[2] * -1, 0.0, ARM_DIR[0]])  # in the arm's frontal plane, pointing up and out
FRONT = np.array([0.0, -1.0, 0.0])
ELBOW = SHOULDER + ARM_DIR * UPPER
WRIST = ELBOW + ARM_DIR * LOWER
CHEST = np.array([0.0, 0.0, 1.30])
CLAVICLE = np.array([0.02, -0.04, 1.43])  # sternal end

FUSIFORM = np.array([0.25, 0.8, 1.0, 0.75, 0.2])
CONVERGENT = np.array([1.0, 0.95, 0.75, 0.45, 0.2])  # broad origin, narrow insertion (pectoralis, latissimus)


def H(t, lat=0.0, front=0.0):
    """A point on the humerus: t metres down the shaft, then lateral and forward."""
    return SHOULDER + ARM_DIR * t + LAT * lat + FRONT * front


def F(t, lat=0.0, front=0.0):
    """A point on the forearm, from the elbow."""
    return ELBOW + ARM_DIR * t + LAT * lat + FRONT * front


def arm_skeleton() -> Skeleton:
    joints = ["root", "spine01", "clavicle.L", "upperarm01.L", "lowerarm01.L", "wrist.L", "ribcage"]
    pos = [np.zeros(3), CHEST, CLAVICLE, SHOULDER, ELBOW, WRIST, CHEST]
    bind = np.stack([np.eye(4)] * len(pos))
    bind[:, :3, 3] = pos
    return Skeleton(joints, [-1, 0, 1, 2, 3, 4, 1], bind)


def rib_segments(levels: int = 7) -> list:
    """Rib arcs both sides, from the spine round to the sternum, in the ribcage frame."""
    segs = []
    for r in range(levels):
        z_back = 0.13 - 0.045 * r
        a = 0.085 + 0.045 * np.sin(np.pi * (r + 1.5) / (levels + 2))  # widest mid-chest
        b = 0.075 + 0.02 * np.sin(np.pi * (r + 1.5) / (levels + 2))
        th = np.linspace(np.pi / 2 - 0.25, -np.pi / 2 + 0.3, 7)  # back to front, left side
        drop = 0.05 + 0.01 * r  # ribs slope down toward the front
        for side in (1.0, -1.0):
            pts = [
                (side * a * np.cos(t), 0.005 + b * np.sin(t), z_back - drop * (1 - (t + np.pi / 2) / np.pi)) for t in th
            ]
            segs += list(zip(pts[:-1], pts[1:], strict=True))
    return segs


def arm_joint_specs() -> list[JointSpec]:
    """Degrees of freedom of the stand-in. Positive angles move the way the dof is named."""
    flex_elbow = np.cross(ARM_DIR, FRONT)  # rotating the forearm toward the front
    scapula = [  # scapular spine and lateral border, in the clavicle's bind frame
        ((0.19, 0.02, 1.47), (0.07, 0.09, 1.41)),
        ((0.165, 0.04, 1.40), (0.09, 0.09, 1.25)),
        ((0.07, 0.09, 1.41), (0.09, 0.09, 1.25)),
    ]
    return [
        JointSpec(
            "spine01",
            "spine",
            [],
            bone_radius=0.018,
            # vertebral column and sternum, in the spine joint's bind frame
            extra_segments=[((0.0, 0.07, -0.30), (0.0, 0.07, 0.17)), ((0.0, -0.075, -0.05), (0.0, -0.075, 0.12))],
        ),
        JointSpec(
            "clavicle.L",
            "girdle",
            [],
            bone_radius=0.008,
            extra_segments=[(tuple(np.subtract(a, CLAVICLE)), tuple(np.subtract(b, CLAVICLE))) for a, b in scapula],
        ),
        JointSpec(
            "upperarm01.L",
            "shoulder",
            [
                Dof("flexion", (-1.0, 0.0, 0.0), -50.0, 160.0),
                Dof("abduction", (0.0, -1.0, 0.0), -45.0, 120.0, rest_deg=45.0),
                Dof("internal_rotation", tuple(ARM_DIR), -80.0, 65.0),
            ],
            bone_radius=0.011,
        ),
        JointSpec(
            "lowerarm01.L",
            "elbow",
            [Dof("flexion", tuple(flex_elbow), 0.0, 145.0), Dof("pronation", tuple(ARM_DIR), -75.0, 75.0)],
            bone_radius=0.010,
        ),
        JointSpec("wrist.L", "wrist", []),  # the stand-in has no hand yet
        JointSpec("ribcage", "other", [], bone_radius=0.007, extra_segments=rib_segments()),
    ]


def arm_organs() -> list[Organ]:
    """Chest and upper-abdomen organs, in the spine01 frame (chest centre at Z = 1.30)."""
    S = "spine01"
    return [
        # the thoracic and abdominal wall under the ribs: two columns make an oval cross-section
        *(
            Organ(f"body_wall.{side}", S,
                  np.array([(0.045, 0.005, 0.15), (0.055, 0.005, 0.05), (0.055, 0.0, -0.08), (0.05, -0.005, -0.25)])
                  * (sx, 1.0, 1.0),
                  [0.07, 0.097, 0.1, 0.085], kind="cavity", density=1000.0, softness=0.5)
            for side, sx in (("L", 1.0), ("R", -1.0))
        ),
        Organ("lung.L", S, [(0.055, 0.01, 0.13), (0.075, 0.01, 0.03), (0.075, 0.02, -0.07)], [0.03, 0.05, 0.045],
              kind="lung", density=300.0, softness=0.6),
        Organ("lung.R", S, [(-0.055, 0.01, 0.13), (-0.075, 0.01, 0.03), (-0.075, 0.02, -0.07)], [0.03, 0.05, 0.045],
              kind="lung", density=300.0, softness=0.6),
        Organ("heart", S, [(-0.005, -0.02, 0.01), (0.025, -0.035, -0.04)], [0.042, 0.035],
              kind="heart", density=1060.0, softness=0.2),
        Organ("liver", S, [(-0.06, 0.0, -0.17), (0.0, -0.01, -0.18), (0.05, -0.02, -0.19)], [0.055, 0.045, 0.025],
              kind="liver", density=1060.0, softness=0.4),
        Organ("stomach", S, [(0.07, -0.02, -0.16), (0.04, -0.045, -0.22)], [0.035, 0.03],
              kind="stomach", density=1000.0, softness=0.7),
    ]  # fmt: skip


def arm_fat() -> FatLayer:
    """Thicker over the chest and belly, thin over the forearm."""
    # organs sit inside the body wall and never shape the skin themselves: only the wall carries fat
    by = {f"organ:{o.name}": 0.012 if o.kind == "cavity" else 0.0 for o in arm_organs()}
    # ribs and spine lie inside the body wall: no fat of their own, so they never ripple the skin
    by.update({"bone:ribcage": 0.0, "bone:spine01": 0.0, "pectoralis_major.L": 0.010, "latissimus_dorsi.L": 0.010})
    by.update({"bone:lowerarm01.L": 0.005, "brachioradialis.L": 0.005, "pronator_teres.L": 0.005, "supinator.L": 0.005})
    return FatLayer(default=0.007, by_owner=by, skin_blend=0.02)


def _m(name, o_joint, i_joint, sk, o, i, peak, profile=FUSIFORM, via=(), **kw) -> Muscle:
    pos = {j: sk.bind[k, :3, 3] for k, j in enumerate(sk.joints)}
    kind = kw.pop("profile_name", "fusiform")
    return Muscle(
        name,
        o_joint,
        i_joint,
        profile=kind,
        origin_offset=tuple(np.asarray(o) - pos[o_joint]),
        insertion_offset=tuple(np.asarray(i) - pos[i_joint]),
        radii=np.asarray(profile) * peak,
        via=[(j, tuple(np.asarray(p) - pos[j])) for j, p in via],
        **kw,
    )


def arm_muscles(sk: Skeleton) -> list[Muscle]:
    C, U, L, S = "clavicle.L", "upperarm01.L", "lowerarm01.L", "spine01"
    dt = H(0.13, 0.016, 0.0)  # deltoid tuberosity
    return [
        # shoulder: deltoid in three parts, wrapping the humeral head, blending at the tuberosity
        _m(
            "deltoid_anterior.L",
            C,
            U,
            sk,
            (0.13, -0.03, 1.45),
            dt + FRONT * 0.006,
            0.014,
            via=[(U, H(0.02, 0.02, 0.04))],
            group="flexor",
            tendon_fraction=0.15,
            blend_radius=0.012,
        ),
        _m(
            "deltoid_middle.L",
            C,
            U,
            sk,
            (0.195, 0.0, 1.47),
            dt,
            0.015,
            via=[(U, H(0.03, 0.045, 0.0))],
            group="abductor",
            tendon_fraction=0.15,
            blend_radius=0.012,
        ),
        _m(
            "deltoid_posterior.L",
            C,
            U,
            sk,
            (0.14, 0.05, 1.46),
            dt - FRONT * 0.006,
            0.014,
            via=[(U, H(0.02, 0.02, -0.04))],
            group="extensor",
            tendon_fraction=0.15,
            blend_radius=0.012,
        ),
        # rotator cuff
        _m(
            "supraspinatus.L",
            C,
            U,
            sk,
            (0.10, 0.055, 1.46),
            H(0.0, 0.026, 0.004),
            0.009,
            via=[(C, (0.165, 0.025, 1.48))],
            group="abductor",
            tendon_fraction=0.3,
        ),
        _m(
            "infraspinatus.L",
            C,
            U,
            sk,
            (0.10, 0.095, 1.33),
            H(0.01, 0.012, -0.024),
            0.011,
            via=[(C, (0.15, 0.065, 1.39))],
            group="external_rotator",
            tendon_fraction=0.25,
        ),
        _m(
            "subscapularis.L",
            C,
            U,
            sk,
            (0.10, 0.06, 1.34),
            H(0.012, -0.004, 0.024),
            0.010,
            via=[(C, (0.15, 0.01, 1.37))],
            group="internal_rotator",
            tendon_fraction=0.25,
        ),
        # chest and back onto the humerus
        _m(
            "pectoralis_major.L",
            S,
            U,
            sk,
            (0.03, -0.10, 1.34),
            H(0.07, 0.008, 0.014),
            0.016,
            profile=CONVERGENT,
            profile_name="convergent",
            group="adductor",
            tendon_fraction=0.1,
        ),
        _m(
            "latissimus_dorsi.L",
            S,
            U,
            sk,
            (0.03, 0.10, 1.12),
            H(0.05, -0.008, 0.012),
            0.012,
            profile=CONVERGENT,
            profile_name="convergent",
            via=[(S, (0.13, 0.075, 1.27))],
            group="adductor",
            tendon_fraction=0.15,
        ),
        # upper arm onto the forearm
        _m(
            "biceps_brachii.L",
            C,
            L,
            sk,
            (0.165, -0.04, 1.43),
            F(0.04, -0.012, 0.004),
            0.015,
            via=[(U, H(0.06, 0.0, 0.036)), (U, H(0.24, 0.0, 0.036))],
            group="flexor",
            tendon_fraction=0.35,
        ),
        _m(
            "brachialis.L",
            U,
            L,
            sk,
            H(0.14, 0.0, 0.016),
            F(0.035, 0.0, 0.008),
            0.009,
            via=[(U, H(0.26, 0.0, 0.018))],
            group="flexor",
            tendon_fraction=0.15,
        ),
        _m(
            "triceps_brachii.L",
            C,
            L,
            sk,
            (0.155, 0.035, 1.395),
            F(-0.02, 0.0, -0.016),
            0.016,
            via=[(U, H(0.10, 0.0, -0.030)), (U, H(0.25, 0.0, -0.026))],
            group="extensor",
            tendon_fraction=0.3,
        ),
        _m(
            "brachioradialis.L",
            U,
            L,
            sk,
            H(0.21, 0.022, 0.006),
            F(0.25, 0.012, 0.006),
            0.010,
            via=[(L, F(0.05, 0.02, 0.022))],
            group="flexor",
            tendon_fraction=0.4,
        ),
        _m(
            "pronator_teres.L",
            U,
            L,
            sk,
            H(0.29, -0.03, 0.006),
            F(0.11, 0.02, 0.008),
            0.007,
            via=[(L, F(0.05, 0.0, 0.017))],
            group="pronator",
            tendon_fraction=0.2,
        ),
        _m(
            "supinator.L",
            U,
            L,
            sk,
            H(0.29, 0.028, -0.006),
            F(0.06, 0.0, 0.012),
            0.006,
            group="supinator",
            tendon_fraction=0.1,
        ),
    ]


# ---------------------------------------------------------------- skin
def _shell(centres, radial, rings, segs, base_r, field, fat, owners, s_max=0.14):
    """A closed tube: rings of points around ``centres`` along unit ``radial`` directions,
    pushed out until they clear the field by the fat thickness. Returns (points, quads, caps)."""
    R = np.empty((rings, segs))
    for r in range(rings):
        dirs = radial[r]
        s = np.linspace(0.0, s_max, 71)
        p = centres[r][None, None, :] + s[None, :, None] * dirs[:, None, :]
        d = field.sdf(p.reshape(-1, 3), owners).reshape(segs, len(s))
        need = np.where(d < fat + 0.002, s[None, :], 0.0).max(1) + 0.003
        R[r] = np.maximum(base_r[r], need)
    # smooth without dropping below what the muscles need
    need = R.copy()
    for _ in range(12):
        Rs = 0.25 * (np.roll(R, 1, 1) + np.roll(R, -1, 1)) + 0.5 * R
        Rs[1:-1] = 0.5 * Rs[1:-1] + 0.25 * (Rs[:-2] + Rs[2:])
        R = np.maximum(Rs, need)
    pts = centres[:, None, :] + R[:, :, None] * radial
    pts = pts.reshape(-1, 3)
    quads = []
    for r in range(rings - 1):
        for q in range(segs):
            i0, i1 = r * segs + q, r * segs + (q + 1) % segs
            quads.append([i0, i0 + segs, i1 + segs, i1])
    # caps: a centre point fanned to each end ring
    caps_pts = np.stack([centres[0], centres[-1]])
    return pts, np.array(quads), caps_pts


def _closed_tube(pts, quads, caps_pts, rings, segs, base):
    """Faces of a tube plus fan caps, all with outward winding, offset by ``base``."""
    counts, idx = [], []
    for q in quads:
        counts.append(4)
        idx.extend((q + base).tolist())
    c0, c1 = base + len(pts), base + len(pts) + 1
    last = (rings - 1) * segs
    for q in range(segs):
        a, b = q, (q + 1) % segs
        counts.append(3)
        idx.extend([c0, base + a, base + b])
        counts.append(3)
        idx.extend([c1, base + last + b, base + last + a])
    return np.vstack([pts, caps_pts]), counts, idx


def _orient_outward(points, counts, idx):
    """Flip the winding of any closed shell whose faces point inward (signed volume < 0)."""
    from .package import Body

    b = Body(points, np.array(counts), np.array(idx))
    from .muscles import triangles

    t = triangles(b)
    p = points[t]
    vol = np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() / 6
    if vol < 0:
        out, at = [], 0
        for c in counts:
            out.extend(idx[at : at + c][::-1])
            at += c
        return out
    return idx


def arm_body(sk: Skeleton, muscles: list[Muscle], specs: list[JointSpec], segs: int = 24):
    """Chest and arm shells shrink-wrapped around the muscles, with skin weights and fat."""
    proto = Character(
        "proto", Body(np.zeros((1, 3)), np.array([3]), np.array([0, 0, 0])), sk, muscles, joint_specs=specs
    )
    field = MuscleField(proto).at_pose()
    arm_bones = {"bone:upperarm01.L", "bone:lowerarm01.L"}
    arm_owners = {m.name for m in muscles if "upperarm01.L" in (m.insertion_joint, m.origin_joint)} | arm_bones
    arm_owners |= {m.name for m in muscles if m.insertion_joint == "lowerarm01.L"}
    chest_owners = set(field.owner) - arm_bones
    # chest: elliptic cylinder around the spine, Z from 1.02 to 1.52
    zr = np.linspace(1.02, 1.52, 16)
    a = np.linspace(0, 2 * np.pi, segs, endpoint=False)
    ell = np.stack([0.15 * np.cos(a), 0.105 * np.sin(a), np.zeros_like(a)], 1)
    rad = ell / np.linalg.norm(ell, axis=1, keepdims=True)
    base = np.linalg.norm(ell, axis=1)
    taper = 1.0 - 0.25 * np.clip((zr - 1.44) / 0.08, 0, 1)  # narrow towards the neck
    chest_pts, chest_quads, chest_caps = _shell(
        np.stack([np.zeros_like(zr), np.zeros_like(zr), zr], 1),
        np.repeat(rad[None], len(zr), 0),
        len(zr),
        segs,
        taper[:, None] * base[None, :],
        field,
        0.012,
        chest_owners,
        s_max=0.20,
    )
    # arm: from inside the chest, out along the arm axis to the wrist
    t = np.concatenate([np.linspace(-0.14, 0.0, 5, endpoint=False), np.linspace(0.0, UPPER + LOWER, 30)])
    cen = SHOULDER + t[:, None] * ARM_DIR
    side = np.cross(ARM_DIR, FRONT)
    side /= np.linalg.norm(side)
    up = np.cross(side, ARM_DIR)
    ring = np.cos(a)[:, None] * side + np.sin(a)[:, None] * up
    arm_base = 0.040 * (1.0 - 0.35 * np.clip(t / (UPPER + LOWER), 0, 1))
    arm_pts, arm_quads, arm_caps = _shell(
        cen,
        np.repeat(ring[None], len(t), 0),
        len(t),
        segs,
        np.repeat(arm_base[:, None], segs, 1),
        field,
        0.006,
        arm_owners,
    )
    p1, c1, i1 = _closed_tube(chest_pts, chest_quads, chest_caps, len(zr), segs, 0)
    i1 = _orient_outward(p1, c1, i1)
    p2, c2, i2 = _closed_tube(arm_pts, arm_quads, arm_caps, len(t), segs, 0)
    i2 = _orient_outward(p2, c2, i2)
    points = np.vstack([p1, p2])
    counts = np.array(c1 + c2)
    idx = np.array(i1 + [i + len(p1) for i in i2])
    # skin weights: chest on the spine; arm blends clavicle -> upper arm -> forearm
    J = {j: k for k, j in enumerate(sk.joints)}
    n1 = len(p1)
    ji = np.zeros((len(points), 3), np.int64)
    jw = np.zeros((len(points), 3))
    ji[:n1] = [J["spine01"], J["clavicle.L"], J["upperarm01.L"]]
    jw[:n1, 0] = 1.0
    ta = (p2 - SHOULDER) @ ARM_DIR
    w_up = np.clip((ta + 0.03) / 0.08, 0, 1)
    w_up = w_up * w_up * (3 - 2 * w_up)
    w_fore = np.clip((ta - (UPPER - 0.05)) / 0.10, 0, 1)
    w_fore = w_fore * w_fore * (3 - 2 * w_fore)
    ji[n1:] = [J["clavicle.L"], J["upperarm01.L"], J["lowerarm01.L"]]
    jw[n1:] = np.stack([1 - w_up, w_up * (1 - w_fore), w_fore], 1)
    fat = np.r_[np.full(n1, 0.012), np.full(len(p2), 0.006)]
    return Body(points, counts, idx, ji, jw, fat_thickness=fat)


def anatomy_arm(name: str = "AnatomyArm", splats: bool = True) -> Character:
    """The anatomy stand-in character: chest, scapula, arm, fourteen muscles, joint limits."""
    sk = arm_skeleton()
    specs = arm_joint_specs()
    muscles = arm_muscles(sk)
    body = arm_body(sk, muscles, specs)
    ch = Character(
        name,
        body,
        sk,
        muscles,
        body_model="stub",
        measurements={"height_cm": 175.0},
        source="splatchar anatomy stand-in arm",
        joint_specs=specs,
        body_plan="human",
        organs=arm_organs(),
        fat_layer=arm_fat(),
    )
    if splats:
        from .muscles import triangles
        from .splats import bind

        tris = triangles(body)
        p = body.points[tris]
        centre = p.mean(1)
        e1 = p[:, 1] - p[:, 0]
        n = np.cross(e1, p[:, 2] - p[:, 0])
        area = 0.5 * np.linalg.norm(n, axis=1)
        keep = area > 1e-9
        tris, centre, area = tris[keep], centre[keep], area[keep]
        size = np.sqrt(area) * 0.6
        k = len(tris)
        from .splats import matrix_to_quat, triangle_frames

        R, _ = triangle_frames(body.points, tris)
        ch.splats = bind(
            body.points,
            tris,
            centre + 0.0005 * R[:, :, 2],
            matrix_to_quat(R),
            np.stack([size, size, np.zeros(k)], 1),
            np.full(k, 0.95),
            np.tile([0.56, 0.38, 0.30], (k, 1)),
            roughness=np.full(k, 0.45),
            specular=np.full(k, 0.5),
        )
    return ch


# ---------------------------------------------------------------- creatures
def _mirror_point(p):
    return (-p[0], p[1], p[2])


def _mirror_axis(a):  # rotation axes are pseudovectors: mirror in X flips the other two components
    return (a[0], -a[1], -a[2])


def limbed_creature(pairs: int = 2, spacing: float = 0.22, name: str = "FourArms") -> Character:
    """A creature with ``pairs`` of arms down its chest, both sides, each a copy of the
    stand-in arm with its girdle and muscles: the limb-module idea in miniature.
    Its skin is one rough blob, enough for the structural rules."""
    from .preview import sphere_mesh

    base_sk, base_specs = arm_skeleton(), arm_joint_specs()
    base_muscles = arm_muscles(base_sk)
    limb = ["clavicle.L", "upperarm01.L", "lowerarm01.L", "wrist.L"]
    joints, parents, pos = ["root", "spine01"], [-1, 0], [np.zeros(3), CHEST]
    # a longer sternum and column so every pair of girdle muscles has bone to anchor on
    extra = spacing * (pairs - 1)
    specs = [
        JointSpec(
            "spine01",
            "spine",
            [],
            bone_radius=0.018,
            extra_segments=[
                ((0.0, 0.07, -0.30 - extra), (0.0, 0.07, 0.17)),
                ((0.0, -0.09, -0.05 - extra), (0.0, -0.09, 0.12)),
            ],
        )
    ]
    muscles = []
    for k in range(pairs):
        tag = "" if k == 0 else f"_{k + 1}"
        drop = np.array([0.0, 0.0, -spacing * k])
        for side in ("L", "R"):
            mir = side == "R"

            def nm(j, tag=tag, side=side):
                return j[:-2] + tag + "." + side

            def place(p, mir=mir, drop=drop):
                p = np.asarray(p, np.float64) + drop
                return np.array(_mirror_point(p)) if mir else p

            for j in limb:
                bj = base_sk.index(j)
                joints.append(nm(j))
                parent = base_sk.joints[base_sk.parents[bj]]
                parents.append(joints.index(nm(parent)) if parent in limb else 1)
                pos.append(place(base_sk.bind[bj, :3, 3]))
                s = next(x for x in base_specs if x.joint == j)
                specs.append(
                    JointSpec(
                        nm(j),
                        s.role,
                        [
                            Dof(d.name, _mirror_axis(d.axis) if mir else d.axis, d.min_deg, d.max_deg, d.rest_deg)
                            for d in s.dofs
                        ],
                        bone_radius=s.bone_radius,
                        extra_segments=[
                            (_mirror_point(a), _mirror_point(b)) if mir else (a, b) for a, b in s.extra_segments
                        ],
                    )
                )
            for m in base_muscles:

                def off(o, mir=mir):
                    return _mirror_point(o) if mir else tuple(o)

                def jn(j):
                    return j if j == "spine01" else nm(j)

                muscles.append(
                    Muscle(
                        nm(m.name),
                        jn(m.origin_joint),
                        jn(m.insertion_joint),
                        # spine attachments move down with the limb pair; limb ones are already local
                        origin_offset=off(
                            np.add(m.origin_offset, drop) if m.origin_joint == "spine01" else m.origin_offset
                        ),
                        insertion_offset=off(m.insertion_offset),
                        profile=m.profile,
                        radii=m.radii.copy(),
                        blend_radius=m.blend_radius,
                        group=m.group,
                        tendon_fraction=m.tendon_fraction,
                        via=[(jn(j), off(np.add(o, drop) if j == "spine01" else o)) for j, o in m.via],
                    )
                )
    bind = np.stack([np.eye(4)] * len(pos))
    bind[:, :3, 3] = pos
    sk = Skeleton(joints, parents, bind)
    centre = CHEST + np.array([0.0, 0.0, 0.05 - spacing * (pairs - 1) / 2])
    pts, tris = sphere_mesh(centre, 0.75 + spacing * pairs / 2, 16)
    # weld the sphere's pole rows so the blob is closed
    pts, tris = _weld(pts, tris)
    n = len(pts)
    body = Body(
        pts,
        np.full(len(tris), 3),
        tris.ravel(),
        np.zeros((n, 1), np.int64) + 1,
        np.ones((n, 1)),
        fat_thickness=np.full(n, 0.01),
    )
    return Character(
        name,
        body,
        sk,
        muscles,
        body_model="custom",
        source="splatchar limbed creature",
        joint_specs=specs,
        body_plan="creature",
    )


def _weld(pts, tris, tol=1e-9):
    key = np.round(pts / 1e-6).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first)
    remap = np.empty(len(order), np.int64)
    remap[order] = np.arange(len(order))
    new_pts = pts[np.sort(first)]
    t = remap[inv.ravel()][tris]
    keep = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])
    return new_pts, t[keep]

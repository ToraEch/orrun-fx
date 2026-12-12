# SPDX-License-Identifier: GPL-3.0-or-later
"""A full human body: Z-Anatomy's bones, muscles and organs on Meta MHR's skeleton.

Two data files ship with the package:

* ``data/mhr_neutral.json``: MHR's neutral body (identity 0, the zero pose, which is an
  A-pose), LOD 4, in the package frame. Apache-2.0, Meta.
* ``data/zanatomy_mhr.json``: every Z-Anatomy bone, muscle and organ the project may use,
  retargeted onto that skeleton and reduced to round-cone chains by
  ``tools/zanatomy/build_body.py``. CC BY-SA 4.0 (Z-Anatomy, based on BodyParts3D). The
  non-commercial Z-Anatomy parts (internal ear, kidney) are not in it.

``zanatomy_body()`` turns them into a ``Character``: MHR's 127 joints with human
degrees of freedom and limits, real bone shapes, 645 muscle strands that cross joints,
passive muscle tissue (face, intercostals, short spinal muscles) and organs as field
volumes, and a fat layer. Its field body (``body.BodyField``) is the whole person.
"""

from __future__ import annotations

import json
from functools import cache
from importlib import resources

import numpy as np

from .anatomy import Dof, FatLayer, JointSpec, Muscle, Organ
from .anatomy_rules import crossed_joints
from .muscles import path_points, resample_path
from .package import Body, Character
from .skeleton import Skeleton

MHR_FILE = "data/mhr_neutral.json"
ANATOMY_FILE = "data/zanatomy_mhr.json"

FRONT = np.array([0.0, -1.0, 0.0])
UP = np.array([0.0, 0.0, 1.0])
LEFT = np.array([1.0, 0.0, 0.0])


# A full body has thousands of overlapping parts; each smooth union adds a little bulge, so the
# blend radius is smaller than the 2 cm used for the stub arm.
SKIN_BLEND = 0.008


@cache
def _load(name: str) -> dict:
    return json.loads(resources.files("splatchar").joinpath(name).read_text())


def mhr_neutral() -> tuple[Skeleton, Body, float]:
    """MHR's neutral skeleton and LOD 4 body, and its height in cm."""
    d = _load(MHR_FILE)
    bind = np.tile(np.eye(4), (len(d["joints"]), 1, 1))
    bind[:, :3, :] = np.array(d["bind"])
    sk = Skeleton(list(d["joints"]), [int(p) for p in d["parents"]], bind)
    faces = np.array(d["faces"], np.int64)
    body = Body(
        points=np.array(d["points"], np.float64),
        face_counts=np.full(len(faces), 3),
        face_indices=faces.ravel(),
        joint_indices=np.array(d["joint_indices"], np.int64),
        joint_weights=np.array(d["joint_weights"], np.float64),
    )
    return sk, body, float(d["height_cm"])


# ---------------------------------------------------------------- degrees of freedom
def _unit(v) -> np.ndarray:
    v = np.asarray(v, np.float64)
    return v / np.linalg.norm(v)


def _mirror_axis(a: np.ndarray) -> np.ndarray:
    """An axis of rotation reflected through the X = 0 plane (rotation axes are pseudovectors)."""
    return np.array([a[0], -a[1], -a[2]])


def _left_dofs(pos: dict[str, np.ndarray]) -> dict[str, tuple[str, list[tuple[str, np.ndarray, float, float, float]]]]:
    """{left joint: (role, [(dof, world axis, min, max, rest)])} at MHR's rest pose.

    Positive angles move the way the dof is named; ranges are relative to the rest pose,
    whose own angle is ``rest`` (the A-pose arm is already abducted, the elbow bent)."""
    p = {k[2:]: v for k, v in pos.items() if k.startswith("l_")}
    arm = _unit(p["lowarm"] - p["uparm"])
    fore = _unit(p["wrist"] - p["lowarm"])
    elbow_rest = float(np.degrees(np.arccos(np.clip(arm @ fore, -1, 1))))
    abd_rest = float(np.degrees(np.arccos(np.clip(-arm @ UP, -1, 1))))  # out from hanging straight down
    thigh = _unit(p["lowleg"] - p["upleg"])
    hip_abd = float(np.degrees(np.arccos(np.clip(-thigh @ UP, -1, 1))))
    shank = _unit(p["talocrural"] - p["lowleg"])
    hand = _unit(p["middle1"] - p["wrist"])
    across = _unit(p["index1"] - p["pinky1"])
    palm = _unit(np.cross(hand, across))  # the way the palm faces
    clav = _unit(p["uparm"] - p["clavicle"])
    foot = _unit(p["ball"] - p["talocrural"])
    toe = _unit(p["toe_end"] - p["ball"]) if "toe_end" in p else foot
    out = {
        "clavicle": (
            "girdle",
            [("elevation", np.cross(clav, UP), -10, 40, 0), ("protraction", np.cross(clav, FRONT), -15, 25, 0)],
        ),
        "uparm": (
            "shoulder",
            [
                ("flexion", -LEFT, -50, 160, 0),
                ("abduction", FRONT, -abd_rest, 170 - abd_rest, abd_rest),
                ("internal_rotation", arm, -80, 65, 0),
            ],
        ),
        "lowarm": (
            "elbow",
            [
                ("flexion", np.cross(arm, fore), -elbow_rest, 145 - elbow_rest, elbow_rest),
                ("pronation", fore, -75, 75, 0),
            ],
        ),
        "wrist": ("wrist", [("flexion", np.cross(hand, palm), -65, 75, 0), ("radial_deviation", palm, -28, 18, 0)]),
        "upleg": (
            "hip",
            [
                ("flexion", -LEFT, -25, 115, 0),
                ("abduction", FRONT, -25 - hip_abd, 40 - hip_abd, hip_abd),
                ("internal_rotation", thigh, -40, 35, 0),
            ],
        ),
        "lowleg": ("knee", [("flexion", np.cross(shank, -FRONT), 0, 135, 0)]),
        "talocrural": ("ankle", [("dorsiflexion", np.cross(foot, UP), -45, 18, 0)]),
        "subtalar": ("ankle", [("inversion", np.cross(-UP, -LEFT), -12, 30, 0)]),
        "ball": ("toe", [("flexion", np.cross(toe, -UP), -50, 35, 0)]),
    }
    for f in ("index", "middle", "ring", "pinky"):
        for k, (lo, hi) in zip("123", ((-25, 85), (0, 100), (0, 75)), strict=True):
            nxt = {"1": "2", "2": "3", "3": "_null"}[k]
            seg = _unit(p[f"{f}{nxt}"] - p[f"{f}{k}"])
            out[f"{f}{k}"] = ("finger", [("flexion", np.cross(seg, palm), lo, hi, 0)])
    for k, (lo, hi) in zip("123", ((-15, 45), (-5, 55), (-10, 75)), strict=True):
        nxt = {"1": "2", "2": "3", "3": "_null"}[k]
        seg = _unit(p[f"thumb{nxt}"] - p[f"thumb{k}"])
        dofs = [("flexion", np.cross(seg, palm), lo, hi, 0)]
        if k == "1":
            dofs.append(("abduction", np.cross(seg, across), -10, 45, 0))
        out[f"thumb{k}"] = ("finger", dofs)
    return out


def _named_dof(name, axis, lo, hi, rest, bind) -> Dof:
    local = bind[:3, :3].T @ _unit(axis)
    return Dof(name, tuple(float(x) for x in np.round(local, 6)), float(lo), float(hi), float(round(rest, 2)))


CENTRAL = {
    "c_spine0": ("spine", [("flexion", LEFT, -10, 20), ("lateral_flexion", -FRONT, -8, 8), ("rotation", UP, -5, 5)]),
    "c_spine1": ("spine", [("flexion", LEFT, -10, 25), ("lateral_flexion", -FRONT, -10, 10), ("rotation", UP, -8, 8)]),
    "c_spine2": ("spine", [("flexion", LEFT, -8, 20), ("lateral_flexion", -FRONT, -10, 10), ("rotation", UP, -15, 15)]),
    "c_spine3": ("spine", [("flexion", LEFT, -8, 15), ("lateral_flexion", -FRONT, -8, 8), ("rotation", UP, -15, 15)]),
    "c_neck": ("neck", [("flexion", LEFT, -30, 25), ("lateral_flexion", -FRONT, -20, 20), ("rotation", UP, -45, 45)]),
    "c_head": ("neck", [("flexion", LEFT, -25, 20), ("lateral_flexion", -FRONT, -15, 15), ("rotation", UP, -30, 30)]),
    "c_jaw": ("other", [("depression", LEFT, -2, 25)]),
}


def mhr_joint_specs(sk: Skeleton, anatomy: dict | None = None) -> list[JointSpec]:
    """Human joint specs for MHR's skeleton, with Z-Anatomy bone shapes when ``anatomy`` is given."""
    pos = {j: sk.bind[i][:3, 3] for i, j in enumerate(sk.joints)}
    lpos = {k: v for k, v in pos.items() if k.startswith("l_")}
    feet = _load(MHR_FILE)["points"]
    pts = np.array(feet)
    foot = pts[(pts[:, 0] > 0.05) & (pts[:, 2] < 0.06)]
    lpos["l_toe_end"] = foot[np.argmin(foot[:, 1])]
    left = _left_dofs(lpos)
    specs: dict[str, JointSpec] = {}
    for j, (role, dofs) in CENTRAL.items():
        b = sk.bind[sk.index(j)]
        specs[j] = JointSpec(j, role, [_named_dof(n, ax, lo, hi, 0.0, b) for n, ax, lo, hi in dofs])
    for short, (role, dofs) in left.items():
        for side in "lr":
            j = f"{side}_{short}"
            b = sk.bind[sk.index(j)]
            specs[j] = JointSpec(
                j,
                role,
                [
                    _named_dof(n, ax if side == "l" else _mirror_axis(ax), lo, hi, rest, b)
                    for n, ax, lo, hi, rest in dofs
                ],
            )
    chains = (anatomy or {}).get("bones", {})
    for j, lst in chains.items():
        spec = specs.get(j) or JointSpec(j, "other")
        spec.bone_chains = [(np.array(c["points"]), np.array(c["radii"])) for c in lst]
        spec.__post_init__()
        specs[j] = spec
    return list(specs.values())


# ---------------------------------------------------------------- the character
def zanatomy_body(name: str = "ZAnatomyMHR", fat: float = 0.006, detail: str = "full") -> Character:
    """MHR's neutral body with Z-Anatomy's full muscle, bone and organ set (CC BY-SA 4.0 data).
    ``detail="background"`` gives the reduced body for background characters (see ``reduce_detail``)."""
    if detail not in ("full", "background"):
        raise ValueError("detail must be 'full' or 'background'")
    sk, body, height = mhr_neutral()
    data = _load(ANATOMY_FILE)
    muscles = [
        Muscle(
            m["name"],
            m["origin_joint"],
            m["insertion_joint"],
            tuple(m["origin_offset"]),
            tuple(m["insertion_offset"]),
            profile="fusiform",
            radii=np.array(m["radii"]),
            blend_radius=0.006,
            via=[(j, tuple(off)) for j, off in m["via"]],
        )
        for m in data["muscles"]
    ]
    organs = [
        Organ(
            o["name"],
            o["joint"],
            np.array(o["points"]),
            np.array(o["radii"]),
            kind=o["kind"],
            density=float(o["density"]),
            softness=float(o["softness"]),
            blend_radius=0.006,
        )
        for o in data["organs"]
    ]
    organs += [
        Organ(
            p["name"],
            p["joint"],
            np.array(p["points"]),
            np.array(p["radii"]),
            kind="muscle",
            density=1060.0,
            softness=0.4,
            blend_radius=0.006,
        )
        for p in data["passive"]
    ]
    # a muscle that crosses no joint that moves (MHR has no joint between its bones) is passive tissue
    specs = mhr_joint_specs(sk, data)
    moving = {js.joint for js in specs if js.dofs}
    kept = []
    for m in muscles:
        if any(j in moving for j in crossed_joints(sk, m.origin_joint, m.insertion_joint)):
            kept.append(m)
            continue
        path = resample_path(path_points(sk, m, sk.bind), np.linspace(0, 1, len(m.radii)))
        b = sk.bind[sk.index(m.origin_joint)]
        local = (path - b[:3, 3]) @ b[:3, :3]
        organs.append(
            Organ(
                m.name, m.origin_joint, local, m.radii, kind="muscle", density=1060.0, softness=0.4, blend_radius=0.006
            )
        )
    muscles = kept
    # organs sit deep and never shape the skin, except the eyes under their lids; bones keep fat
    # (skull, shins, knuckles shape it) and the fit thins it where muscles cover them
    by_owner = {f"organ:{o.name}": 0.0 for o in organs if o.kind != "muscle"}
    by_owner.update({f"organ:{o.name}": 0.002 for o in organs if o.name.startswith("eyeball")})
    ch = Character(
        name,
        body,
        sk,
        muscles,
        body_model="mhr",
        measurements={"height_cm": height},
        source="Meta MHR neutral body (Apache-2.0) with Z-Anatomy anatomy (CC BY-SA 4.0), see data/zanatomy_mhr.json",
        joint_specs=specs,
        body_plan="human",
        organs=organs,
        fat_layer=FatLayer(default=fat, by_owner=by_owner, skin_blend=SKIN_BLEND),
    )
    return reduce_detail(ch) if detail == "background" else ch


# ---------------------------------------------------------------- level of detail
def simplify_chain(points: np.ndarray, radii: np.ndarray, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """A round-cone chain with points dropped while it stays within ``tol`` of the original."""
    from .muscles import simplify_chain_indices

    keep = simplify_chain_indices(points, radii, tol)
    return np.asarray(points)[keep], np.asarray(radii)[keep]


def reduce_detail(ch: Character, tol: float = 0.003, deep_tol: float = 0.006) -> Character:
    """A cheaper field body for background characters: each muscle gets as few round cones as keep
    its rest shape within ``tol`` (via points stay), and bone,
    organ and passive-muscle chains simplified to within ``tol`` (``deep_tol`` for buried organs,
    which only shape the skin through what covers them). Joints, muscles and owners are unchanged,
    so posing, fat and the simulation contract stay the same."""
    import copy
    import dataclasses

    out = copy.deepcopy(ch)
    out.muscle_tolerance = tol
    fat = out.fat_layer or FatLayer()
    if fat.by_row:  # per-row fat belongs to the full rows: keep each part's mean
        by = dict(fat.by_owner)
        by.update({o: float(np.mean(v)) for o, v in fat.by_row.items()})
        fat = out.fat_layer = FatLayer(default=fat.default, by_owner=by, skin_blend=fat.skin_blend)
    specs = []
    for js in out.joint_specs:
        if js.bone_chains:
            js = dataclasses.replace(js, bone_chains=[simplify_chain(p, r, tol) for p, r in js.bone_chains])
        specs.append(js)
    out.joint_specs = specs
    for o in out.organs:
        if len(o.points) > 2:
            buried = fat.thickness(f"organ:{o.name}") <= 0.0
            o.points, o.radii = simplify_chain(o.points, o.radii, deep_tol if buried else tol)
    return out

# SPDX-License-Identifier: GPL-3.0-or-later
"""Outfits from a short spec: a pattern program in the spirit of GarmentCode.

An ``Outfit`` names a body (a few measurements) and the pieces worn on it:
tops (shirt, tunic, dress, robe), skirts, capes and belts, plus rigid items
hung from the belt (pouch, sheath, canteen). ``dress`` drafts real flat
sewing patterns for each piece from the body's measurements, places the
panels around a box mannequin in layers (inner pieces first, each one clear
of the layers under it), sews them and pins or ties what needs holding.

The spec is plain data, so an agent can write it from a sentence or a
picture (see ``describe.parse_outfit`` for plain English and docs/CLOTH.md
for the schema).

Coordinates: z up, the character faces -y and stands on z = 0 at
``Body.position``. The character's left is +x. Angles around the body are in
degrees from the front: +90 is the character's left hip, -90 the right.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields
from dataclasses import replace as dc_replace

import numpy as np

from ..scene.scene import AnimatedBox, Attachment, Garment, Hardware, Keyframe, Panel, Scene, Seam, Strap
from . import materials as mats
from .pattern import _row_extent, ring_length, arrange, default_edge_counts, euler_from_matrix, euler_matrix, place

GAP = 0.004  # between mannequin parts (colliders must not overlap)
PANTS_MAX_RES = 0.04  # metres: trousers are meshed at least this finely
LAYER_GAP = 0.018  # radial clearance between a garment's start pose and what is under it
LENGTHS = ("waist", "hip", "thigh", "knee", "calf", "ankle")
SLEEVES = ("none", "short", "elbow", "long")
NECKLINES = ("round", "v", "boat")
FITS = {"fitted": 0.06, "regular": 0.10, "loose": 0.16}
ITEM_KINDS = ("pouch", "sheath", "canteen")
GARMENT_KINDS = ("top", "skirt", "pants", "cape", "belt")
COLLARS = ("none", "stand")
RISES = {"low": 0.03, "mid": 0.06, "high": 0.10}  # waistband height above the hips
DEFAULT_LENGTH = {"pants": "ankle"}  # everything else defaults to hip length
DEFAULT_RISE = {"skirt": "low", "pants": "mid"}


class OutfitError(ValueError):
    pass


# -- spec ---------------------------------------------------------------------------------
@dataclass
class Body:
    """Measurements in metres (circumferences for chest, waist and hips)."""

    height: float = 1.75
    chest: float = 0.96
    waist: float = 0.80
    hips: float = 0.98
    arm_angle: float = 45.0  # A-pose: degrees below horizontal
    position: tuple[float, float] = (0.0, 0.0)


@dataclass
class Item:
    """A rigid piece hung from the belt."""

    kind: str  # pouch, sheath (knife, tool, dagger) or canteen (flask, bottle)
    material: str | None = None  # rigid material; default per kind
    side: str = "auto"  # left, right, front, back or auto


@dataclass
class Piece:
    """One garment. Fields that do not apply to a kind are ignored."""

    kind: str  # top, skirt, pants, cape or belt
    material: str | None = None  # sheet material; default per kind
    length: str | None = None  # one of LENGTHS (tops, skirts, trousers, capes); default per kind
    sleeves: str = "long"  # tops
    neckline: str = "round"  # tops
    fit: str = "regular"  # tops, skirts and trousers: ease around the body
    flare: float | None = None  # extra hem width per side per metre of length; default per kind and length
    buckle: str | None = "brass"  # belts: rigid material of the buckle, or None
    items: list[Item] = field(default_factory=list)  # belts
    sleeve_fit: str | None = None  # tops: ease in the sleeves (fitted, regular, loose); default the top's fit
    collar: str = "none"  # tops: none or stand
    hood: bool = False  # tops: a two-piece hood sewn into the neckline
    rise: str | None = None  # skirts and trousers: where the waistband sits (low, mid, high); default per kind

    def __post_init__(self) -> None:
        if self.length is None:
            self.length = DEFAULT_LENGTH.get(self.kind, "hip")
        if self.rise is None:
            self.rise = DEFAULT_RISE.get(self.kind, "mid")


@dataclass
class Outfit:
    name: str = "character"
    body: Body = field(default_factory=Body)
    pieces: list[Piece] = field(default_factory=list)
    resolution: float = 0.03
    motion: str = "still"  # still or sway
    # a mesh body in the scene (import_character) to dress instead of the box mannequin: the body is then
    # measured from it, garments are placed around it, and only hidden anchors stand inside it
    character: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Outfit:
        d = dict(d)
        _only(d, cls, "outfit")
        body = d.pop("body", None) or {}
        if isinstance(body, dict):
            _only(body, Body, "body")
            body = Body(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in body.items()})
        pieces = []
        for p in d.pop("pieces", []) or []:
            if isinstance(p, Piece):
                pieces.append(p)
                continue
            p = dict(p)
            _only(p, Piece, "piece")
            items = []
            for it in p.pop("items", []) or []:
                if isinstance(it, dict):
                    _only(it, Item, "item")
                    it = Item(**it)
                items.append(it)
            pieces.append(Piece(**p, items=items))
        out = cls(body=body, pieces=pieces, **d)
        validate(out)
        return out


def outfit_schema() -> dict:
    """JSON Schema of an outfit spec, for an agent (or a vision model reading a picture) to fill in."""
    sheets, rigids = sorted(mats.SHEETS), sorted(mats.RIGIDS)
    piece = {
        "type": "object",
        "required": ["kind"],
        "additionalProperties": False,
        "properties": {
            "kind": {"enum": list(GARMENT_KINDS)},
            "material": {"enum": [*sheets, None], "description": "sheet material; default per kind"},
            "length": {"enum": list(LENGTHS), "description": "hem level; trousers: thigh (shorts) to ankle"},
            "sleeves": {"enum": list(SLEEVES), "description": "tops"},
            "neckline": {"enum": list(NECKLINES), "description": "tops"},
            "fit": {"enum": list(FITS), "description": "ease around the body: tops, skirts, trousers"},
            "sleeve_fit": {"enum": [*FITS, None], "description": "tops; default the top's fit"},
            "collar": {"enum": list(COLLARS), "description": "tops; not with a hood"},
            "hood": {"type": "boolean", "description": "tops; not with a collar"},
            "rise": {"enum": [*RISES, None], "description": "skirts and trousers: where the waistband sits"},
            "flare": {"type": ["number", "null"], "minimum": 0.0, "maximum": 0.6,
                      "description": "extra hem width per side per metre of length"},
            "buckle": {"enum": [*rigids, None], "description": "belts: buckle material, or none"},
            "items": {"type": "array", "maxItems": 5, "description": "belts: what hangs from it", "items": {
                "type": "object", "required": ["kind"], "additionalProperties": False, "properties": {
                    "kind": {"enum": list(ITEM_KINDS)}, "material": {"enum": [*rigids, None]},
                    "side": {"enum": ["auto", "left", "right", "front", "back"]}}}},
        },
    }  # fmt: skip
    body = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "height": {"type": "number", "minimum": 1.2, "maximum": 2.3},
            **{k: {"type": "number", "minimum": 0.5, "maximum": 1.6, "description": "circumference, m"}
               for k in ("chest", "waist", "hips")},
            "arm_angle": {"type": "number", "minimum": 10, "maximum": 80, "description": "degrees below horizontal"},
            "position": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
        },
    }  # fmt: skip
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Orrun FX outfit",
        "description": "One of each garment kind at most; trousers and a skirt not together.",
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "name": {"type": "string", "pattern": "^[A-Za-z0-9_]+$"},
            "body": body,
            "pieces": {"type": "array", "items": piece},
            "resolution": {"type": "number", "minimum": 0.015, "maximum": 0.08},
            "motion": {"enum": ["still", "sway"]},
            "character": {"type": ["string", "null"], "description": "a mesh body from import_character to dress"},
        },
    }


def _only(d: dict, cls, what: str) -> None:
    allowed = {f.name for f in fields(cls)}
    extra = sorted(set(d) - allowed)
    if extra:
        raise OutfitError(f"{what}: unknown field(s) {extra}; allowed: {sorted(allowed)}")


DEFAULT_SHEET = {"top": "linen", "skirt": "wool", "pants": "cotton", "cape": "wool", "belt": "leather"}
DEFAULT_RIGID = {"pouch": "leather", "sheath": "leather", "canteen": "aluminium"}


def validate(o: Outfit) -> None:
    if not o.name or not o.name.replace("_", "").isalnum():
        raise OutfitError("outfit name must be letters, digits and underscores")
    b = o.body
    if not 1.2 <= b.height <= 2.3:
        raise OutfitError("body height must be between 1.2 and 2.3 m")
    for k in ("chest", "waist", "hips"):
        if not 0.5 <= getattr(b, k) <= 1.6:
            raise OutfitError(f"body {k} must be a circumference between 0.5 and 1.6 m")
    if not 10.0 <= b.arm_angle <= 80.0:
        raise OutfitError("arm_angle must be between 10 and 80 degrees below horizontal")
    if not 0.015 <= o.resolution <= 0.08:
        raise OutfitError("resolution must be between 0.015 and 0.08 m")
    if o.motion not in ("still", "sway"):
        raise OutfitError("motion must be 'still' or 'sway'")
    kinds = [p.kind for p in o.pieces]
    for p in o.pieces:
        if p.kind not in GARMENT_KINDS:
            raise OutfitError(f"unknown piece kind {p.kind!r}; choose from {list(GARMENT_KINDS)}")
        if p.length not in LENGTHS:
            raise OutfitError(f"{p.kind}: length must be one of {list(LENGTHS)}")
        if p.sleeves not in SLEEVES:
            raise OutfitError(f"{p.kind}: sleeves must be one of {list(SLEEVES)}")
        if p.neckline not in NECKLINES:
            raise OutfitError(f"{p.kind}: neckline must be one of {list(NECKLINES)}")
        if p.fit not in FITS:
            raise OutfitError(f"{p.kind}: fit must be one of {list(FITS)}")
        if p.sleeve_fit is not None and p.sleeve_fit not in FITS:
            raise OutfitError(f"{p.kind}: sleeve_fit must be one of {list(FITS)}")
        if p.collar not in COLLARS:
            raise OutfitError(f"{p.kind}: collar must be one of {list(COLLARS)}")
        if p.rise not in RISES:
            raise OutfitError(f"{p.kind}: rise must be one of {list(RISES)}")
        if p.kind == "top" and p.hood and p.collar != "none":
            raise OutfitError("top: a hood and a collar together are not supported; pick one")
        if p.kind != "top" and (p.hood or p.collar != "none"):
            raise OutfitError(f"{p.kind}: hoods and collars go on tops")
        if p.flare is not None and not 0.0 <= p.flare <= 0.6:
            raise OutfitError(f"{p.kind}: flare must be between 0 and 0.6")
        m = p.material or DEFAULT_SHEET[p.kind]
        if m not in mats.SHEETS:
            raise OutfitError(f"{p.kind}: unknown sheet material {m!r}; choose from {sorted(mats.SHEETS)}")
        if p.kind == "belt" and p.buckle is not None and p.buckle not in mats.RIGIDS:
            raise OutfitError(f"belt buckle: unknown rigid material {p.buckle!r}; choose from {sorted(mats.RIGIDS)}")
        if p.items and p.kind != "belt":
            raise OutfitError("items hang from a belt: put them in the belt's items")
        for it in p.items:
            if it.kind not in ITEM_KINDS:
                raise OutfitError(f"unknown item {it.kind!r}; choose from {list(ITEM_KINDS)}")
            if it.side not in ("auto", "left", "right", "front", "back"):
                raise OutfitError("item side must be auto, left, right, front or back")
            im = it.material or DEFAULT_RIGID[it.kind]
            if im not in mats.RIGIDS:
                raise OutfitError(f"{it.kind}: unknown rigid material {im!r}; choose from {sorted(mats.RIGIDS)}")
    for k in GARMENT_KINDS:
        if kinds.count(k) > 1:
            raise OutfitError(f"one {k} per outfit for now (layered duplicates are on the roadmap)")
    if "pants" in kinds and "skirt" in kinds:
        raise OutfitError("trousers and a skirt together are not supported yet")
    for p in o.pieces:
        if p.kind == "pants" and p.length in ("waist", "hip"):
            raise OutfitError("trousers: length must be thigh (shorts), knee, calf or ankle")
    if sum(len(p.items) for p in o.pieces) > 5:
        raise OutfitError("at most 5 items on a belt")


# -- mannequin ------------------------------------------------------------------------------
@dataclass
class Frame:
    """Key levels and sizes of the box mannequin, all in world metres."""

    cx: float
    cy: float
    z_shoulder: float
    z_waist: float
    z_crotch: float
    z_knee: float
    z_ankle: float
    torso: tuple[float, float]  # half width, half depth (chest)
    waist: tuple[float, float]
    pelvis: tuple[float, float]
    z_chest: float  # bottom of the chest box, top of the waist box
    z_hip: float  # top of the pelvis box: a belt rests on this ledge
    arm_r: float  # half thickness of the upper arm
    joints: dict[str, np.ndarray]  # "l"/"r": shoulder joint
    arm_dir: dict[str, np.ndarray]  # "l"/"r": unit vector from shoulder to wrist
    arm_len: float
    leg: tuple[float, float, float]  # thigh centre |x| from the body axis, half width, half depth
    parts: list[tuple[str, tuple, tuple, tuple]]  # (part, centre, half_extents, euler degrees)

    def hem_z(self, length: str) -> float:
        return {
            "waist": self.z_waist - 0.02,
            "hip": self.z_crotch + 0.02,
            "thigh": 0.5 * (self.z_crotch + self.z_knee),
            "knee": self.z_knee,
            "calf": 0.5 * (self.z_knee + self.z_ankle),
            "ankle": self.z_ankle + 0.03,
        }[length]

    # trouser rows go from lying under the body (the crotch extension) to around the hips between these
    # heights about the crotch: quickly on the box mannequin, whose pelvis box ends at the crotch; more
    # gently on a real body (a quick turn folds the extension over itself)
    crotch_blend = (-0.005, 0.002)

    def waist_quarter(self, o: float, sx: float, sy: float, z: float) -> np.ndarray:
        """A quarter of the waist's outline at height z, pushed out by o, about the body axis: from the
        centre line (front or back, ``sy``) round to the side (``sx``)."""
        return _waist_quarter(*self.waist, o, sx, sy)

    def arm_path(self, side: str) -> np.ndarray | None:
        """The arm's centre line from the shoulder joint, as rows of (distance along it, x, y, z, reach
        from it), where the arm is not simply straight along ``arm_dir`` (None: it is)."""
        return None

    def arm_reach(self, side: str, t0: float, t1: float) -> float:
        """How far the arm reaches from its line (joint along arm_dir) between t0 and t1 along it."""
        return self.arm_r * math.sqrt(2.0)  # the box arm's corners

    def leg_at(self, z: float) -> tuple[float, float, float, float]:
        """The left thigh's box at height z: centre |x| from the body axis, centre y, half width, half depth."""
        return self.leg[0], self.cy, self.leg[1], self.leg[2]

    def body_radius(self, z: np.ndarray) -> np.ndarray:
        """Largest distance from the body axis of the torso, pelvis, neck and legs at each height (arms excluded)."""
        z = np.asarray(z, float)
        r = np.full(z.shape, 0.0)
        r = np.where((z >= self.z_chest) & (z <= self.z_shoulder + 0.01), np.hypot(*self.torso), r)
        r = np.where((z >= self.z_hip) & (z < self.z_chest), np.hypot(*self.waist), r)
        r = np.where((z >= self.z_crotch) & (z < self.z_hip), np.hypot(*self.pelvis), r)
        r = np.where(z > self.z_shoulder + 0.01, 0.075, r)
        leg = np.hypot(self.leg[0] + self.leg[1], self.leg[2])
        return np.where(z < self.z_crotch, leg, r)


def frame(b: Body) -> Frame:
    H = b.height
    cx, cy = b.position
    zs, zw, zc, zk, za = 0.818 * H, 0.62 * H, 0.47 * H, 0.285 * H, 0.04 * H
    # a box whose perimeter is the circumference, 1.6 times as wide as deep
    torso = (b.chest * 0.1538, b.chest * 0.0962)
    waist = (b.waist * 0.1538, b.waist * 0.0962)
    pelvis = (b.hips * 0.1538, b.hips * 0.0962)
    zch, zh = 0.70 * H, zw - 0.03  # the waist box runs from the hip ledge to the chest
    ar = 0.026 * H  # upper arm half thickness (0.045 at 1.75 m)
    fr = 0.88 * ar
    phi = math.radians(b.arm_angle)
    parts = [
        ("torso", (cx, cy, 0.5 * (zch + GAP + zs)), (torso[0], torso[1], 0.5 * (zs - zch - GAP)), (0.0, 0.0, 0.0)),
        ("waist", (cx, cy, 0.5 * (zh + GAP + zch)), (waist[0], waist[1], 0.5 * (zch - zh - GAP)), (0.0, 0.0, 0.0)),
        ("pelvis", (cx, cy, 0.5 * (zc + zh)), (pelvis[0], pelvis[1], 0.5 * (zh - zc)), (0.0, 0.0, 0.0)),
    ]
    neck_top = 0.87 * H
    parts.append(("neck", (cx, cy, 0.5 * (zs + GAP + neck_top)), (0.029 * H, 0.029 * H, 0.5 * (neck_top - zs - GAP)), (0, 0, 0)))
    parts.append(("head", (cx, cy + 0.01, 0.5 * (neck_top + GAP + H)), (0.043 * H, 0.054 * H, 0.5 * (H - neck_top - GAP)), (0, 0, 0)))
    joints, dirs = {}, {}
    upper, fore = 0.186 * H, 0.146 * H + 0.04 * H
    for side, sx in (("l", 1.0), ("r", -1.0)):
        j = np.array([cx + sx * (torso[0] + ar + GAP), cy, zs - ar - GAP])
        d = np.array([sx * math.cos(phi), 0.0, -math.sin(phi)])
        joints[side], dirs[side] = j, d
        rot = (0.0, math.degrees(phi), 0.0) if sx > 0 else (0.0, -math.degrees(phi), 0.0)
        parts.append((f"upper_arm_{side}", tuple(j + d * upper / 2), (upper / 2, ar, ar), rot))
        parts.append((f"forearm_{side}", tuple(j + d * (upper + GAP + fore / 2)), (fore / 2, fr, fr), rot))
    # legs stand a little apart (a 6 cm gap between the thighs), so trouser legs can close around each one
    leg_a, leg_b = 0.037 * H, 0.04 * H
    leg_x = leg_a + 0.03
    for side, sx in (("l", 1.0), ("r", -1.0)):
        x = cx + sx * leg_x
        parts.append((f"thigh_{side}", (x, cy, 0.5 * (zk + GAP + zc - GAP)), (leg_a, leg_b, 0.5 * (zc - zk - 2 * GAP)), (0, 0, 0)))
        parts.append((f"shin_{side}", (x, cy, 0.5 * (za + zk)), (0.8 * leg_a, 0.8 * leg_b, 0.5 * (zk - za)), (0, 0, 0)))
    return Frame(cx, cy, zs, zw, zc, zk, za, torso, waist, pelvis, zch, zh, ar, joints, dirs, upper + GAP + fore,
                 (leg_x, leg_a, leg_b), parts)  # fmt: skip


def _rz(deg: float) -> np.ndarray:
    return euler_matrix((0.0, 0.0, deg))


def motion_keys(kind: str) -> list[tuple[float, tuple[float, float, float], float]]:
    """Root motion as (time, offset, yaw degrees). 'sway' waits for sewing, then steps aside, turns and settles."""
    if kind == "still":
        return [(0.0, (0.0, 0.0, 0.0), 0.0)]
    return [(0.0, (0, 0, 0), 0.0), (1.0, (0, 0, 0), 0.0), (1.6, (0.2, 0.0, 0.0), 12.0), (2.3, (-0.08, 0.0, 0.0), -8.0),
            (2.8, (0, 0, 0), 0.0)]  # fmt: skip


def mannequin(o: Outfit, f: Frame | None = None) -> tuple[Frame, list[AnimatedBox]]:
    """The mannequin's boxes. ``f`` is a frame read off a real body (cloth/fit.mesh_frame): then the boxes
    are anchors inside that body, and parts it lays out only (its head) are not built."""
    f = f or frame(o.body)
    root = np.array([f.cx, f.cy, 0.0])
    boxes = []
    for part, c, he, rot in f.parts:
        if part in getattr(f, "layout_only", ()):
            continue
        keys = []
        for t, off, yaw in motion_keys(o.motion):
            rz = _rz(yaw)
            p = root + np.asarray(off) + rz @ (np.asarray(c) - root)
            keys.append(Keyframe(t, tuple(float(x) for x in p), euler_from_matrix(rz @ euler_matrix(rot))))
        boxes.append(AnimatedBox(f"{o.name}_{part}", tuple(float(x) for x in he), keys))
    return f, boxes


# -- layering -------------------------------------------------------------------------------
class Profile:
    """How far out each layer reaches at each height: the body first, then each garment placed."""

    def __init__(self, f: Frame):
        self.z = np.linspace(0.0, f.z_shoulder + 0.25, 600)
        self.r = f.body_radius(self.z)

    def need(self, z_of_v, r_of_v, v: np.ndarray) -> float:
        """Smallest scale on ``r_of_v`` that clears this profile (with LAYER_GAP) over the heights of v."""
        z, r = z_of_v(v), r_of_v(v)
        inner = np.interp(z, self.z, self.r)
        return float(np.max((inner + LAYER_GAP) / np.maximum(r, 1e-9)))

    def add(self, z_of_v, r_of_v, v: np.ndarray) -> None:
        z, r = z_of_v(v), r_of_v(v)
        order = np.argsort(z)
        lo, hi = z[order[0]], z[order[-1]]
        span = (self.z >= lo) & (self.z <= hi)
        self.r = np.where(span, np.maximum(self.r, np.interp(self.z, z[order], r[order])), self.r)


def _frame_matrix(x, y, z) -> tuple[float, float, float]:
    return euler_from_matrix(np.column_stack([x, y, z]))


def _wrap_panel(name, outline, material, f: Frame, front: bool, R: float, apex: float | None, z_top_v: float, z_top: float):
    """A panel centred on u = 0, rolled around the body axis (cylinder, or cone with apex) on the front or back."""
    up = np.array([0.0, 0.0, 1.0])
    out = np.array([0.0, -1.0, 0.0]) if front else np.array([0.0, 1.0, 0.0])
    x = np.cross(up, out)
    rot = _frame_matrix(x, up, out)
    # radius at v = 0 for place(): for a cone R is given at v = 0 too
    ref = place(np.array([[0.0, z_top_v]]), (0.0, 0.0, 0.0), rot, R, apex)[0]
    pos = (float(f.cx + out[0] * R), float(f.cy + out[1] * R), float(z_top - ref[2]))
    return Panel(name, [tuple(map(float, p)) for p in outline], position=pos, rotation=rot, wrap_radius=float(R), material=material,
                 cone_apex=apex)  # fmt: skip


def _cone_r(R0: float, apex: float | None):
    """Radius at v of a panel rolled with wrap radius R0 (at v = 0) and an optional cone apex."""
    if apex is None:
        return lambda v: np.full(np.shape(v), R0)
    k = R0 / apex
    return lambda v: k * (apex - np.asarray(v))


def _cone_z(R0: float, apex: float | None, z_base: float):
    if apex is None:
        return lambda v: z_base + np.asarray(v)
    k = R0 / apex
    c = math.sqrt(1.0 - k * k)
    return lambda v: z_base + apex - (apex - np.asarray(v)) * c


# -- pieces ---------------------------------------------------------------------------------
@dataclass
class Built:
    garments: list[Garment] = field(default_factory=list)
    straps: list[Strap] = field(default_factory=list)
    hardware: list[Hardware] = field(default_factory=list)
    attachments: list[Attachment] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _edges(names: list[str]) -> dict[str, int]:
    return {n: i for i, n in enumerate(names)}


def _neck(half: float, h: float, depth: float, kind: str, n: int = 4) -> list[tuple[float, float]]:
    """Neckline points strictly between (half, h) and (-half, h), right to left."""
    if kind == "v":
        return [(0.0, h - depth)]
    if kind == "boat":
        depth = min(depth, 0.03)
    pts = []
    for i in range(1, n):
        a = math.pi * i / n
        pts.append((half * math.cos(a), h - depth * math.sin(a)))
    return pts


def _top(o: Outfit, p: Piece, f: Frame, prof: Profile, out: Built) -> None:
    h_res = o.resolution
    mat = p.material or DEFAULT_SHEET["top"]
    W = o.body.chest / 2 + FITS[p.fit]
    z_top = f.z_shoulder + 0.04
    z_hem = f.hem_z(p.length)
    # the length is measured down the front from the shoulder seam, which ends up on top of the
    # shoulders: the panel also has to reach over the shoulder, half the body's depth
    h = z_top - z_hem + f.torso[1]
    z_top += max(0.0, 0.03 - (z_top - h))  # a floor-length cut starts a little higher, clear of the floor
    drop = 0.03
    neck_half = {"round": 0.08, "v": 0.08, "boat": 0.12}[p.neckline] * o.body.height / 1.75
    depth_f = {"round": 0.09, "v": 0.15, "boat": 0.03}[p.neckline]
    depth_b = 0.03
    sleeves = p.sleeves != "none"
    # shoulder point: with sleeves just past the body's edge, so the cap sits on the arm; without, just
    # inside it, so the shoulder seam does not catch on the arm while it closes
    shoulder_x = f.torso[0] + (0.035 if sleeves else -0.012)
    inset = max(0.02, W / 2 - shoulder_x)
    # sleeve cut first: the armhole is drafted to take the sleeve cap
    arm_perim = 8 * f.arm_r
    wc = arm_perim * {"fitted": 1.2, "regular": 1.3, "loose": 1.5}[p.sleeve_fit or p.fit]
    cap_h = 0.08
    cap = math.hypot(wc / 2, cap_h)
    dv = math.sqrt(max(cap * cap - inset * inset, 0.0)) if sleeves else 0.20
    dv = max(dv, 0.15)
    va = h - drop - dv
    if va < 0.08:
        raise OutfitError(f"top: length {p.length!r} is too short for the armholes")
    flare = p.flare if p.flare is not None else {"waist": 0.0, "hip": 0.0, "thigh": 0.03, "knee": 0.08, "calf": 0.12, "ankle": 0.15}[p.length]
    fh = flare * va
    hw = W / 2
    pts_common = lambda depth: [  # noqa: E731
        (-hw - fh, 0.0), (hw + fh, 0.0), (hw, va), (hw - inset, h - drop), (neck_half, h),
        *_neck(neck_half, h, depth, p.neckline), (-neck_half, h), (-(hw - inset), h - drop), (-hw, va),
    ]  # fmt: skip
    nn = len(_neck(neck_half, h, depth_f, p.neckline))
    names = ["hem", "side_p", "arm_p", "shoulder_p", *[f"neck{i}" for i in range(nn + 1)], "shoulder_n", "arm_n", "side_n"]
    E = _edges(names)
    apex = (va + hw * va / fh) if fh > 1e-6 else None  # the side seams are generators of the cone
    v = np.linspace(0.0, h, 60)

    def shape(R_):
        return _cone_r(R_, apex), _cone_z(R_, apex, 0.0)

    # find the smallest wrap radius (at the hem) that clears what is under the top; the cone's
    # height mapping depends on it only weakly, so a few rounds settle it
    R = 0.15
    for _ in range(5):
        r_of, z_of = shape(R)
        zoff = z_top - float(z_of(np.array([h]))[0])
        need = prof.need(lambda vv: z_of(vv) + zoff, r_of, v)
        # the front and back must each wrap under half way round at the armpit, so the side seams have a gap
        r_arm = float(r_of(np.array([va]))[0])
        need = max(need, hw / (0.46 * math.pi) / r_arm)
        R *= need
    r_of, z_of = shape(R)
    zoff = z_top - float(z_of(np.array([h]))[0])
    front = _wrap_panel("front", pts_common(depth_f), mat, f, True, R, apex, h, z_top)
    back = _wrap_panel("back", pts_common(depth_b), mat, f, False, R, apex, h, z_top)
    if float(z_of(np.array([0.0]))[0]) + zoff < 0.02:
        raise OutfitError(f"top: length {p.length!r} reaches the floor on this body")
    panels = [front, back]
    # front +u is the character's left (+x); back +u is the right
    seams = [
        Seam("front", E["side_p"], "back", E["side_n"]), Seam("front", E["side_n"], "back", E["side_p"]),
        Seam("front", E["shoulder_p"], "back", E["shoulder_n"]), Seam("front", E["shoulder_n"], "back", E["shoulder_p"]),
    ]  # fmt: skip
    if sleeves:
        t0 = 0.09  # the sleeve starts this far down the arm, clear of the body; the seams pull it up
        length = {"short": 0.16 * o.body.height / 1.75, "elbow": 0.30 * o.body.height / 1.75, "long": f.arm_len - 0.20}[p.sleeves]
        wrist = wc * (0.85 if p.sleeves == "long" else 0.97)
        q = [(-wrist / 2, 0.0), (wrist / 2, 0.0), (wc / 2, length), (0.0, length + cap_h), (-wc / 2, length)]
        for side in ("l", "r"):
            j, d = f.joints[side], f.arm_dir[side]
            # a short sleeve's hem starts above the belt line, so a belt can start inside it
            hem_low = j[2] + d[2] * (t0 + length + cap_h) - wc / (2 * math.pi) * math.sqrt(max(1 - d[2] ** 2, 0.0))
            t_side = max(0.03, t0 - max(0.0, f.z_hip + 0.07 - hem_low) / max(-d[2], 0.2)) if p.sleeves == "short" else t0
            # the sleeve starts as a tube around the arm's line, wide enough for a bent arm too
            r_s = max(f.arm_reach(side, t_side, t_side + length + cap_h) + 0.02, wc / (2 * math.pi * 0.9))
            n = np.array([-d[2], 0.0, d[0]]) if d[0] > 0 else np.array([d[2], 0.0, -d[0]])
            n = (n if n[2] > 0 else -n) / np.linalg.norm(n)  # up and out
            yv = -d
            xv = np.cross(yv, n)
            rot = _frame_matrix(xv, yv, n)
            pos = j + d * (t_side + length + cap_h) + n * r_s
            sleeve = Panel(f"sleeve_{side}", [tuple(map(float, x)) for x in q], position=tuple(map(float, pos)),
                           rotation=rot, wrap_radius=r_s, material=mat)  # fmt: skip
            path = f.arm_path(side)
            if path is not None:
                # on a real arm the tube follows the arm's own line, round the elbow: the row at pattern
                # height v goes round the arm (t_side + length + cap_h - v) along it from the shoulder
                hem = t_side + length + cap_h
                along = np.unique(np.concatenate([path[:, 0], [max(t_side - 0.04, 0.0), min(hem + 0.04, path[-1, 0])]]))
                along = along[(along >= t_side - 0.04) & (along <= hem + 0.04)]
                sleeve.spine = [
                    (round(float(hem - a), 5), *(round(float(np.interp(a, path[:, 0], path[:, k])), 5) for k in (1, 2, 3))) for a in along
                ]  # fmt: skip
            panels.append(sleeve)
            seams.append(Seam(f"sleeve_{side}", 1, f"sleeve_{side}", 4))  # underarm
            # cap halves to the front and back armholes of this side
            arm_front = "arm_p" if side == "l" else "arm_n"
            arm_back = "arm_n" if side == "l" else "arm_p"
            cap_pts = arrange(np.array(q, float), sleeve)
            mid2 = 0.5 * (cap_pts[2] + cap_pts[3])  # edge 2 runs from q2 to q3
            mid3 = 0.5 * (cap_pts[3] + cap_pts[4])
            to_front = mid2[1] < mid3[1]  # (not against the body's axis: an arm may reach forward)
            seams.append(Seam(f"sleeve_{side}", 2 if to_front else 3, "front", E[arm_front]))
            seams.append(Seam(f"sleeve_{side}", 3 if to_front else 2, "back", E[arm_back]))
    _orient(panels, seams)  # the collar's and hood's seams are oriented by construction below
    neck = {"front": [], "back": []}  # (edge index, length) of each neckline edge, from the panel's +u end
    for pn, depth in (("front", depth_f), ("back", depth_b)):
        pts = np.array(pts_common(depth), float)
        for i in range(nn + 1):
            e = E[f"neck{i}"]
            neck[pn].append((e, float(np.linalg.norm(pts[(e + 1) % len(pts)] - pts[e]))))
    r_neck = float(r_of(np.array([h]))[0])
    if p.collar == "stand":
        _collar(o, mat, f, neck, r_neck, z_top, panels, seams)
    if p.hood:
        _hood(o, mat, f, neck, z_top, panels, seams, prof)
    g = Garment(f"{o.name}_top", panels, seams, resolution=h_res, sew_time=1.0 if p.hood else 0.7)
    out.garments.append(g)
    prof.add(lambda vv: z_of(vv) + zoff, r_of, v)


def _collar(o: Outfit, mat: str, f: Frame, neck: dict, r_neck: float, z_top: float, panels: list, seams: list) -> None:
    """A stand (mandarin) collar: a front and a back band, joined at the shoulders.

    Each band's bottom edge is cut in segments as long as the neckline edges it is sewn to, and its top
    is a little shorter, so the band stands up and leans in to the neck. It starts rolled around the
    body just above the neckline.
    """
    hc = 0.045 * o.body.height / 1.75
    for pn, front in (("front", True), ("back", False)):
        lengths = [ln for _, ln in neck[pn]]
        L = sum(lengths)
        Lt = 0.9 * L
        # bottom from -u to +u; the neckline edges run from +u, so bottom edge j takes neckline edge m-1-j
        cuts = np.concatenate([[0.0], np.cumsum(lengths[::-1])]) - L / 2
        outline = [(float(u), 0.0) for u in cuts] + [(Lt / 2, hc), (-Lt / 2, hc)]
        name = f"collar_{pn}"
        panels.append(_wrap_panel(name, outline, mat, f, front, r_neck, None, hc, z_top + 0.015 + hc))
        m = len(lengths)
        for j in range(m):
            # the band's edge runs to +u and the neckline's to -u
            seams.append(Seam(name, j, pn, neck[pn][m - 1 - j][0], reverse=True))
    m = len(neck["front"])
    # front +u is the character's left; back +u is the right: the bands' ends meet left to left, one
    # end running up and the other down
    seams.append(Seam("collar_front", m, "collar_back", m + 2, reverse=True))
    seams.append(Seam("collar_front", m + 2, "collar_back", m, reverse=True))


def _hood(o: Outfit, mat: str, f: Frame, neck: dict, z_top: float, panels: list, seams: list, prof: Profile) -> None:
    """A two-piece hood: each half's bottom edge is cut in segments as long as the neckline edges from
    the centre front, over the shoulder, to the centre back on its side, and the halves are sewn along
    the back and over the crown. They start upright on either side of the head.
    """
    k = len(neck["front"]) // 2
    sc = o.body.height / 1.75
    head = next(pt for pt in f.parts if pt[0] == "head")
    (hx, hy, hz), (ha, hb, hh) = head[1], head[2]
    # front +u is the character's left; back +u is the right. Each half's run from the centre front:
    halves = {
        "l": [*neck["front"][:k][::-1], *neck["back"][k:][::-1]],
        "r": [*neck["front"][k:], *neck["back"][:k]],
    }
    Lh = sum(ln for _, ln in halves["l"])
    D = max(0.30 * sc, 2 * hb + 0.08, Lh + 0.05)  # front to back
    # neckline to over the crown, measured from the lowest the neckline sits (the front of a round neck)
    Hh = max(0.40 * sc, hz + hh - f.z_shoulder + 0.14)
    # the back of the hood rounds over the back of the head to the crown and comes forward to the face
    back = [(Lh + 0.02, 0.08 * sc), (D, 0.20 * sc), (D, Hh - 0.12 * sc), (0.75 * D, Hh - 0.015), (0.40 * D, Hh), (0.03, Hh - 0.04)]
    y_face = hy - hb - 0.025
    xh = ha + 0.03
    rot = _frame_matrix(np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]))
    for side, sx in (("l", 1.0), ("r", -1.0)):
        cuts = np.concatenate([[0.0], np.cumsum([ln for _, ln in halves[side]])])
        outline = [(float(u), 0.0) for u in cuts] + back
        pos = (float(f.cx + sx * xh), float(y_face), float(z_top + 0.02))
        panels.append(Panel(f"hood_{side}", outline, position=pos, rotation=rot, material=mat))
        for j, (e, _) in enumerate(halves[side]):
            # the hood's edges run from the centre front to the back; the left half takes the neckline
            # edges against their direction, the right half along it
            seams.append(Seam(f"hood_{side}", j, "front" if j < k else "back", e, reverse=side == "l"))
    n = 2 * k
    for e in range(n, n + len(back)):  # from the centre back up over the crown to the face
        seams.append(Seam("hood_l", e, "hood_r", e, reverse=False))
    # what goes on over the top (a cape) clears the hood
    r_hood = float(np.hypot(xh, max(abs(y_face - f.cy), abs(y_face + D - f.cy)))) + 0.01
    v = np.linspace(0.0, Hh, 20)
    prof.add(lambda vv: z_top + 0.02 + np.asarray(vv), lambda vv: np.full(np.shape(vv), r_hood), v)


def _orient(panels: list[Panel], seams: list[Seam]) -> None:
    """Set each seam's direction from where its two edges start: the nearer ends are sewn together."""
    pos = {}
    for p in panels:
        pos[p.name] = arrange(np.array(p.outline, float), p)
    for s in seams:
        pa, pb = pos[s.a], pos[s.b]
        a0, a1 = pa[s.a_edge], pa[(s.a_edge + 1) % len(pa)]
        b0, b1 = pb[s.b_edge], pb[(s.b_edge + 1) % len(pb)]
        s.reverse = bool(np.linalg.norm(a0 - b1) + np.linalg.norm(a1 - b0) < np.linalg.norm(a0 - b0) + np.linalg.norm(a1 - b1))


def _skirt(o: Outfit, p: Piece, f: Frame, prof: Profile, out: Built, waist_box: str) -> None:
    mat = p.material or DEFAULT_SHEET["skirt"]
    z_top = f.z_hip + RISES[p.rise]  # the waistband sits on the waist, above the hips
    z_hem = f.hem_z(p.length if p.length != "waist" else "hip")
    h = z_top - z_hem
    if h < 0.15:
        raise OutfitError("skirt: too short")
    flare = p.flare if p.flare is not None else {"fitted": 0.12, "regular": 0.25, "loose": 0.4}[p.fit]
    # waist radius just clear of the hips; each panel takes under half of the waist so the side seams start open
    v = np.linspace(0.0, h, 60)
    R_w = float(np.max(np.interp(np.linspace(z_hem, z_top, 60), prof.z, prof.r))) + LAYER_GAP
    for _ in range(4):
        ww = 0.49 * math.pi * R_w
        fh = flare * h
        apex = h + ww * h / fh if fh > 1e-6 else None
        R0 = R_w * apex / (apex - h) if apex else R_w  # radius at the hem
        r_of, z_of = _cone_r(R0, apex), _cone_z(R0, apex, 0.0)
        zoff = z_top - float(z_of(np.array([h]))[0])
        need = prof.need(lambda vv: z_of(vv) + zoff, r_of, v)
        if need <= 1.0 + 1e-6:
            break
        R_w *= need
    outline = [(-ww - fh, 0.0), (ww + fh, 0.0), (ww, h), (-ww, h)]
    E = _edges(["hem", "side_p", "waist", "side_n"])
    front = _wrap_panel("front", outline, mat, f, True, R0, apex, h, z_top)
    back = _wrap_panel("back", outline, mat, f, False, R0, apex, h, z_top)
    seams = [Seam("front", E["side_p"], "back", E["side_n"]), Seam("front", E["side_n"], "back", E["side_p"])]
    _orient([front, back], seams)
    g = Garment(f"{o.name}_skirt", [front, back], seams, resolution=o.resolution, sew_time=0.5)
    out.garments.append(g)
    # waistband: the waist (all but its corners, which the side seams close) is pinned to the waist
    # and gathered in to it while sewing, like a drawstring
    _waistband(g, [("front", E["waist"]), ("back", E["waist"])], waist_box, f, out)
    prof.add(lambda vv: z_of(vv) + zoff, r_of, v)


def _waist_quarter(a: float, b: float, o: float, sx: float, sy: float) -> np.ndarray:
    """A quarter of the waist box's outline pushed out by ``o``: from the centre line (front or back,
    ``sy``) round the corner to the side (``sx``)."""
    corner = [(sx * (a + o * math.sin(t)), sy * (b + o * math.cos(t))) for t in np.linspace(0.0, math.pi / 2, 7)]
    return np.array([(0.0, sy * (b + o)), *corner, (sx * (a + o), 0.0)])


def _waistband(g: Garment, edges: list[tuple[str, int]], box: str, f: Frame, out: Built) -> None:
    """Pin waist edges to the waist box and draw them onto it while sewing, like a drawstring.

    The panels start around the hips with their waists too wide for the waist. Each waist point slides
    to the waist box's outline (pushed out 1.2 cm), at the same share of the way along as it is along
    its edge, so the waist is neither gathered nor stretched between the pins, and every panel covers
    its share of the body (a skirt panel half of it, a trouser panel a quarter), so the side seams
    meet. The end points stay free for the seams.
    """
    from .pattern import build_garment

    gm = build_garment(g.panels, g.seams, g.resolution)
    names = [p.name for p in g.panels]
    z_box = 0.5 * (f.z_hip + GAP + f.z_chest)
    for pn, e in edges:
        ids = gm.panel_edges[names.index(pn)][e]
        x = gm.positions[ids, 0] - f.cx
        sy = -1.0 if pn.startswith("front") else 1.0
        zw = float(gm.positions[ids, 2].mean())
        if np.ptp(np.sign(np.round(x, 3))) > 1:  # spans both sides: a half panel, side to side
            path = np.vstack([f.waist_quarter(0.012, -1.0, sy, zw)[::-1], f.waist_quarter(0.012, 1.0, sy, zw)[1:]])
            if x[0] > x[-1]:
                path = path[::-1]
        else:  # a quarter: from the centre line to the side
            sx = 1.0 if x.mean() > 0 else -1.0
            path = f.waist_quarter(0.012, sx, sy, zw)
            if abs(x[0]) > abs(x[-1]):
                path = path[::-1]
        run = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(gm.rest[ids], axis=0), axis=1))])
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
        t = run / run[-1] * arc[-1]
        px, py = np.interp(t, arc, path[:, 0]), np.interp(t, arc, path[:, 1])
        for i in range(1, len(ids) - 1):
            target = (float(px[i]), float(py[i]), float(gm.positions[ids[i], 2] - z_box))
            out.attachments.append(Attachment(g.name, f"{pn}:{e}:{i}", box, slide_to=tuple(round(v, 5) for v in target)))


def _pants(o: Outfit, p: Piece, f: Frame, prof: Profile, out: Built, waist_box: str) -> None:
    """Trousers: a front and a back panel per leg, rolled around the body before sewing.

    The inseams close between the legs and the crotch seams under the hips. The waist is gathered onto
    the waist like the skirt's.
    """
    mat = p.material or DEFAULT_SHEET["pants"]
    ease = {"fitted": 0.02, "regular": 0.05, "loose": 0.10}[p.fit]
    X, la, lb = f.leg
    z_top = f.z_hip + RISES[p.rise]
    z_hem = f.hem_z(p.length)
    L = f.z_crotch - z_hem  # inseam
    if L < 0.08:
        raise OutfitError("trousers: too short")
    rise_hip, rise = f.z_hip - f.z_crotch, z_top - f.z_crotch
    t = (f.z_crotch - z_hem) / max(f.z_crotch - f.z_ankle, 1e-6)  # how far down the leg the hem is
    thigh = 4 * (la + lb) / 2 + ease  # front (or back) half of the leg, at the crotch
    shin = 4 * 0.8 * (la + lb) / 2 + ease
    hem_w = thigh + (shin - thigh) * min(t, 1.0) + (p.flare or 0.0) * L
    c = 0.006  # the centre seams start this far from the middle
    hip_out = o.body.hips / 4 + ease * 0.6
    waist_out = o.body.waist / 4 + 0.02  # the waistband is drawn 1.2 cm outside the waist
    # The crotch extension (past the centre line, as on a paper pattern) is the cloth that goes under
    # the body from the crotch point to the front or back. It is as long as the hips are deep, and
    # it starts out laid under the hips (see the seat ring below). The back takes a little more (seat).
    seat = {"front": 0.0, "back": 0.03}
    drop = 0.04  # the crotch point hangs this far below the hips
    pa, pb = f.pelvis
    ha, hb = pa * 2**0.25 + LAYER_GAP, pb * 2**0.25 + LAYER_GAP
    ext = hb
    outlines = {}
    for side in ("front", "back"):
        width = thigh + seat[side]
        x = [
            (max(X - hem_w / 2, c + 0.01), 0.0), (max(X + hem_w / 2, c + 0.01 + hem_w), 0.0), (c + width - 0.5 * ext, L),
            (max(hip_out, c + width - 0.5 * ext), L + rise_hip), (waist_out, L + rise), (c, L + rise), (c, L + 0.45 * rise),
            (c, L + 0.05), (c - 0.3 * ext, L + 0.004), (c - ext, L - 0.005), (c - ext, L - drop),
        ]  # fmt: skip
        outlines[side] = x
    E = _edges(["hem", "out_low", "out_hip", "out_waist", "waist", "centre", "crotch", "crotch_turn", "crotch_under", "crotch_low", "inseam"])
    v = np.linspace(0.0, L + rise, 60)
    R = float(np.max(np.interp(np.linspace(z_hem, z_top, 60), prof.z, prof.r))) + LAYER_GAP
    widest = max(abs(u) for u, _ in outlines["back"])
    R = max(R, widest / (0.46 * math.pi))
    # Each panel starts with its rows laid around the body's parts: below the crotch around its own
    # leg, so the inseam begins between the legs instead of having to pass between them while sewing,
    # and from the tops of the thighs up around the hips, blending between the two in the crotch. The
    # rings hug the boxes (superellipses), so the two legs' rings do not touch.
    ta, tb = la * 2**0.25 + 0.008, lb * 2**0.25 + 0.012
    if X - ta < 0.004:
        raise OutfitError("trousers: the legs are too close together to dress")
    # angles (degrees, 0 = +x, 90 = back) at a row's smallest and largest u
    legs = {("front", "l"): (180.0, 360.0), ("back", "l"): (0.0, 180.0), ("front", "r"): (180.0, 360.0), ("back", "r"): (0.0, 180.0)}
    hips = {("front", "l"): (270.0, 360.0), ("back", "l"): (0.0, 90.0), ("front", "r"): (180.0, 270.0), ("back", "r"): (90.0, 180.0)}
    # the seat ring, just under the hips, starts (or ends) with the crotch extension laid from under
    # the middle of the body out to the front or back
    lead = {("front", "l"): (0.97, 0.0), ("back", "l"): (0.0, 0.97), ("front", "r"): (0.0, 0.97), ("back", "r"): (0.97, 0.0)}
    panels = []
    for leg, sx in (("l", 1.0), ("r", -1.0)):
        for side, front in (("front", True), ("back", False)):
            # front panels: u is world x; back panels: u is -x
            sign = sx if front else -sx
            outline = [(sign * xx, vv) for xx, vv in outlines[side]]
            pn = _wrap_panel(f"{side}_{leg}", outline, mat, f, front, R, None, L + rise, z_top)
            lx, ly, a, b = f.leg_at(f.z_crotch - drop - 0.035)
            leg_ring = (f.cx + sx * lx, ly, a * 2**0.25 + 0.008, b * 2**0.25 + 0.012, *legs[side, leg])
            # each half's ring sits a little to its own side, so the two halves' crotch extensions,
            # which lie on the middle plane, start apart
            hip_ring = (f.cx + sx * 0.004, f.cy, ha, hb, *hips[side, leg])
            seat_ring = (*hip_ring, *lead[side, leg])
            # the seat ring is made deep enough for its widest row, so every row across the crotch is laid
            # on the same path: rows on paths of different depths fold the crotch extension over itself
            widest_row = max(np.subtract(*_row_extent(outline, vv)[::-1]) for vv in np.linspace(L - drop, L, 9))
            d = hb
            while ring_length((*seat_ring[:3], d, *seat_ring[4:])) < widest_row and d < 4 * hb:
                d *= 1.02
            seat_ring = (*seat_ring[:3], d, *seat_ring[4:])
            lo_b, hi_b = f.crotch_blend
            # down the leg the rows follow the leg, which on a real body leans out towards the feet
            lower = []
            for vv in np.linspace(0.0, L - drop - 0.07, 5) if L - drop - 0.07 > 0.05 else []:
                lx, ly, a, b = f.leg_at(z_hem + vv)
                lower.append((float(vv), f.cx + sx * lx, ly, a * 2**0.25 + 0.008, b * 2**0.25 + 0.012, *legs[side, leg]))
            pn.rings = [*lower, (L - drop - 0.035, *leg_ring), (L - drop, *seat_ring), (L + lo_b, *seat_ring), (L + hi_b, *hip_ring)]
            panels.append(pn)
    seams = []
    for leg in ("l", "r"):
        for e in ("out_low", "out_hip", "out_waist", "inseam"):
            seams.append(Seam(f"front_{leg}", E[e], f"back_{leg}", E[e]))
    for side in ("front", "back"):
        for e in ("centre", "crotch", "crotch_turn", "crotch_under", "crotch_low"):
            seams.append(Seam(f"{side}_l", E[e], f"{side}_r", E[e]))
    _orient(panels, seams)
    # the cloth between the legs has to fold through the gap between the thighs: coarser triangles than
    # this lock up there while the waistband draws in
    g = Garment(f"{o.name}_pants", panels, seams, resolution=min(o.resolution, PANTS_MAX_RES), sew_time=0.8)
    out.garments.append(g)
    _waistband(g, [(pn.name, E["waist"]) for pn in panels], waist_box, f, out)
    prof.add(lambda vv: z_hem + np.asarray(vv), lambda vv: np.full(np.shape(vv), R), v)


def _cape(o: Outfit, p: Piece, f: Frame, prof: Profile, out: Built, torso_box: str) -> None:
    mat = p.material or DEFAULT_SHEET["cape"]
    z_top = f.z_shoulder + 0.06
    z_hem = f.hem_z(p.length if p.length != "waist" else "hip")
    k = p.flare if p.flare is not None else 0.3  # sine of the cone's half angle
    k = min(max(k, 0.05), 0.6)
    half_angle = math.radians(62.0)  # covers the back, clear of the arms
    cos_a = math.sqrt(1 - k * k)
    Ls = (z_top - z_hem) / cos_a  # slant length
    r_top = 0.2
    for _ in range(6):
        rho_t = r_top / k
        rho_b = rho_t + Ls
        apex = rho_b
        R0 = k * rho_b
        r_of, z_of = _cone_r(R0, apex), _cone_z(R0, apex, 0.0)
        h_c = Ls
        zoff = z_top - float(z_of(np.array([h_c]))[0])
        v = np.linspace(0.0, h_c, 60)
        need = prof.need(lambda vv: z_of(vv) + zoff, r_of, v)
        if need <= 1.0 + 1e-6:
            break
        r_top *= need * 1.001
    phi = k * half_angle  # flat sector half angle
    n_arc = 8
    hem = [(rho_b * math.sin(a), apex - rho_b * math.cos(a)) for a in np.linspace(-phi, phi, n_arc + 1)]
    top = [(rho_t * math.sin(a), apex - rho_t * math.cos(a)) for a in np.linspace(phi, -phi, n_arc + 1)]
    outline = hem + top
    panel = _wrap_panel("cape", outline, mat, f, False, R0, apex, h_c, z_top)
    g = Garment(f"{o.name}_cape", [panel], [], resolution=o.resolution, sew_time=0.0)
    out.garments.append(g)
    first_top = n_arc + 1  # edges from top[0] to top[-1]
    for e in range(first_top, first_top + n_arc):
        out.attachments.append(Attachment(g.name, f"cape:{e}", torso_box))
    prof.add(lambda vv: z_of(vv) + zoff, r_of, v)


SLOTS = {"left": [100.0, 60.0, 140.0], "right": [-100.0, -60.0, -140.0], "front": [-25.0, 25.0], "back": [180.0, 155.0, -155.0]}
AUTO = [-50.0, 100.0, -110.0, 55.0, 160.0]
ITEM_SIZE = {"pouch": (0.055, 0.025, 0.06), "sheath": (0.02, 0.012, 0.11), "canteen": (0.05, 0.03, 0.075)}
ITEM_DENSITY = {"pouch": 600.0, "sheath": None, "canteen": 1050.0}  # filled pouch, full canteen (kg/m^3 overall)


def _belt(o: Outfit, p: Piece, f: Frame, prof: Profile, out: Built) -> None:
    """A belt round the hips. With a buckle the band is threaded through it, as a real belt is.

    The buckle is a frame (cloth/hardware.py) standing at the front across the belt, its opening along
    the belt. One end of the band is tied to the frame's bar; the band goes once round the body and its
    other end passes out through the opening and on over the first end, a little further out, and the
    band is held to the frame where it passes through it, as a prong through a hole holds a real belt.
    Sewing shrinks the band to the waist, so the belt cinches. Without a buckle the two ends are sewn
    together.
    """
    mat = p.material or DEFAULT_SHEET["belt"]
    hb = 0.04
    zc = f.z_hip + hb / 2 + 0.006  # just above the hip ledge it settles on
    z_lo, z_hi = zc - hb / 2, zc + hb / 2
    zz = np.linspace(z_lo, z_hi, 10)
    R = float(np.max(np.interp(zz, prof.z, prof.r))) + LAYER_GAP
    # cinch to the waist plus room for what lies between (the top gathers into folds under it)
    target = 4 * (f.waist[0] + f.waist[1]) + 0.25
    up = np.array([0.0, 0.0, 1.0])
    out_v = np.array([0.0, 1.0, 0.0])
    rot = _frame_matrix(np.cross(up, out_v), up, out_v)
    if p.buckle:
        rise, tail, bar, gap = 0.009, 0.07, 0.004, 0.007
        # the band's line: from its tied end just past the buckle, once round the back, out through
        # the buckle (rising by ``rise`` as it comes to the front) and on over its first end
        s_a = gap / R  # angle from the front of the tied end
        phis = np.linspace(s_a, 2 * math.pi + tail / (R + rise), 400)
        ramp = np.clip((phis - (2 * math.pi - 0.45)) / 0.35, 0.0, 1.0)
        r = R + rise * (3 * ramp**2 - 2 * ramp**3)
        path = np.column_stack([f.cx + r * np.sin(phis), f.cy - r * np.cos(phis)])  # angle 0 = front, +x next
        L_ring = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
        L = L_ring - 1e-4
        shrink = min(1.0, max(0.5, target / (L - tail)))
        outline = [(-L / 2, 0.0), (L / 2, 0.0), (L / 2, hb), (-L / 2, hb)]
        panel = Panel("band", outline, position=(f.cx, f.cy + R, z_lo), rotation=rot, material=mat,
                      path=[tuple(round(float(c), 6) for c in q) for q in path])  # fmt: skip
        g = Garment(f"{o.name}_belt", [panel], [], resolution=min(o.resolution, 0.02), sew_time=0.6, shrink_weft=shrink)
        out.garments.append(g)
        # the frame: standing across the belt at the front, its opening along the belt (local z = +x),
        # the band's width along local x (up), and the tail centred in its opening (local y = out, -y)
        he = (hb / 2 + bar + 0.004, bar + 0.006, 0.002)
        name = f"{o.name}_buckle"
        frot = euler_from_matrix(np.column_stack([up, -out_v, np.cross(up, -out_v)]))
        out.hardware.append(Hardware(name, (f.cx, f.cy - (R + rise), zc), he, frot, material=p.buckle, shape="frame",
                                     bar=bar))  # fmt: skip
        out.attachments.append(Attachment(g.name, "band:3", name))  # the tied end
        s_through = float(np.interp(2 * math.pi, phis, np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])))
        out.attachments.append(Attachment(g.name, f"band:@{s_through / L:.5f}", name))  # held where it goes through
        rad = np.hypot(path[:, 0] - f.cx, path[:, 1] - f.cy)
    else:
        L = 0.97 * 2 * math.pi * R  # leaves a gap at the front where the ends are sewn
        shrink = min(1.0, max(0.5, target / L))
        outline = [(-L / 2, 0.0), (L / 2, 0.0), (L / 2, hb), (-L / 2, hb)]
        panel = Panel("band", outline, position=(f.cx, f.cy + R, z_lo), rotation=rot, wrap_radius=R, material=mat)
        g = Garment(f"{o.name}_belt", [panel], [Seam("band", 1, "band", 3)], resolution=min(o.resolution, 0.02),
                    sew_time=0.6, shrink_weft=shrink)  # fmt: skip
        _orient([panel], g.seams)
        out.garments.append(g)
        path = None
    # belt items: tied to the points of the belt's lower edge behind them
    n = default_edge_counts(outline, g.resolution)[0]
    us = -L / 2 + L * np.arange(n + 1) / n
    if path is None:
        ang_of_u = 180.0 + np.degrees(us / R)  # degrees from the front; u = 0 is at the back, +u towards the right
    else:  # along the threaded band: the angle of its line there (the tail, past a full turn, is left out)
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
        x, y = np.interp(us + L / 2, arc, path[:, 0]) - f.cx, np.interp(us + L / 2, arc, path[:, 1]) - f.cy
        ang_of_u = np.degrees(np.arctan2(x, -y))
    ang_of_u = (ang_of_u + 180.0) % 360.0 - 180.0
    if path is not None:
        ang_of_u[np.interp(us + L / 2, arc, rad) > R + 1e-4] = np.nan  # never tie an item to the tail
    used: list[float] = []
    for i, it in enumerate(p.items):
        pool = AUTO if it.side == "auto" else SLOTS[it.side]
        ang = next((a for a in pool if all(abs(_adiff(a, u)) > 30 for u in used)), None)
        if ang is None:
            raise OutfitError(f"no room left on the belt for the {it.kind}")
        used.append(ang)
        _item(o, it, i, ang, R, z_lo, g.name, ang_of_u, out, f)


def _adiff(a: float, b: float) -> float:
    return (a - b + 180.0) % 360.0 - 180.0


def _item(o: Outfit, it: Item, i: int, ang: float, R: float, z_belt_lo: float, belt: str, ang_of_u, out: Built, f: Frame):
    he = ITEM_SIZE[it.kind]
    material = it.material or DEFAULT_RIGID[it.kind]
    a = math.radians(ang)
    d = np.array([math.sin(a), -math.cos(a), 0.0])  # outward at this angle
    c = np.array([f.cx, f.cy, 0.0])
    yaw = ang  # turn the item so its thin side faces out
    name = f"{o.name}_{it.kind}{i}"
    ring_he = (0.012, 0.004, 0.010)
    half_w = he[0] if it.kind != "canteen" else ring_he[0]
    reach = math.degrees(half_w / R)
    ks = [k for k, u in enumerate(ang_of_u) if abs(_adiff(u, ang)) <= reach]
    if not ks:
        ks = [int(np.nanargmin(np.abs([_adiff(u, ang) for u in ang_of_u])))]
    if it.kind in ("pouch", "sheath"):
        overlap = 0.02  # the item's top rises this far up the front of the belt
        pos = c + d * (R + 0.006 + he[1]) + np.array([0, 0, z_belt_lo + overlap - he[2]])
        out.hardware.append(Hardware(name, tuple(map(float, pos)), he, (0.0, 0.0, yaw), material=material,
                                     density=ITEM_DENSITY[it.kind]))  # fmt: skip
        out.attachments += [Attachment(belt, f"band:0:{k}", name) for k in ks]
        return
    # canteen: a ring tied to the belt, a short strap from the ring, the canteen on its end
    ring = f"{name}_ring"
    rpos = c + d * (R + 0.006 + ring_he[1]) + np.array([0, 0, z_belt_lo - ring_he[2] + 0.004])
    out.hardware.append(Hardware(ring, tuple(map(float, rpos)), ring_he, (0.0, 0.0, yaw), material="steel"))
    out.attachments += [Attachment(belt, f"band:0:{k}", ring) for k in ks]
    s0 = rpos - np.array([0, 0, ring_he[2] + 0.003])
    s1 = s0 - np.array([0, 0, 0.12])
    across = np.array([math.cos(a), math.sin(a), 0.0])  # tangent to the belt
    strap = f"{name}_strap"
    out.straps.append(Strap(strap, tuple(map(float, s0)), tuple(map(float, s1)), width=0.015, material="leather",
                            across=tuple(map(float, across)), resolution=0.01))  # fmt: skip
    cpos = c + d * (R + 0.006 + he[1]) + np.array([0, 0, s1[2] - he[2] - 0.003])
    out.hardware.append(Hardware(name, tuple(map(float, cpos)), he, (0.0, 0.0, yaw), material=material,
                                 density=ITEM_DENSITY[it.kind]))  # fmt: skip
    out.attachments += [Attachment(strap, "start", ring), Attachment(strap, "end", name)]


ORDER = {"pants": 0, "skirt": 0, "top": 1, "belt": 2, "cape": 3}


def build(o: Outfit, f: Frame | None = None) -> tuple[list[AnimatedBox], Built]:
    """Draft, place and connect every piece; inner layers first. ``f``: a frame read off a real body."""
    validate(o)
    f, boxes = mannequin(o, f)
    prof = Profile(f)
    out = Built()
    for p in sorted(o.pieces, key=lambda p: ORDER[p.kind]):
        if p.kind == "top":
            _top(o, p, f, prof, out)
        elif p.kind == "skirt":
            _skirt(o, p, f, prof, out, f"{o.name}_waist")
        elif p.kind == "pants":
            _pants(o, p, f, prof, out, f"{o.name}_waist")
        elif p.kind == "belt":
            _belt(o, p, f, prof, out)
        elif p.kind == "cape":
            _cape(o, p, f, prof, out, f"{o.name}_torso")
    return boxes, out


def owned(scene: Scene, name: str) -> list[str]:
    """Names of the scene objects an outfit called ``name`` made."""
    return [n for n in scene.object_names() if n.startswith(f"{name}_")]


def character_frame(scene: Scene, o: Outfit) -> Frame | None:
    """For an outfit on a real character: its frame read off the body mesh, with o.body set to its measures."""
    if not o.character:
        return None
    from ..solvers.cloth_zozo import body_frames
    from .fit import mesh_frame

    mc = next((m for m in scene.mesh_colliders if m.name == o.character), None)
    if mc is None:
        raise OutfitError(f"no mesh body {o.character!r} in the scene; add it with import_character")
    times, frames, tris, _ = body_frames(dc_replace(mc, hold=0.0))
    if o.motion != "still":
        raise OutfitError("an outfit on a real character is dressed still; the character's own animation moves it")
    try:
        f, m = mesh_frame(frames[0], tris)
    except ValueError as e:
        raise OutfitError(f"cannot measure {o.character!r}: {e}") from None
    if f.arm_path("l") is None:
        for p in o.pieces:
            if p.kind == "top" and p.sleeves in ("elbow", "long"):
                # without the arm's own line a sleeve starts as a straight tube, which a bent elbow leaves
                raise OutfitError(f"{o.character!r}: its arms could not be followed, so {p.sleeves} sleeves cannot be laid; use short or none")
    m.pop("levels")
    o.body = Body(**{**m, "position": tuple(m["position"])})
    f.motion = (mc, times, frames) if len(times) > 1 else None
    return f


def follow_body(boxes: list[AnimatedBox], mc, times: np.ndarray, frames: np.ndarray, hold: float) -> None:
    """Key the anchor boxes to ride an animated body: hold the first pose for ``hold`` seconds (the
    outfit is sewn on then), then follow the shot.

    Each box takes the rigid motion that best fits the body's points around it (the torso's for the
    torso box, the hips' for the pelvis box), so a waistband slid onto the waist anchor, or a cape
    pinned to the torso anchor, goes where that part of the body goes.
    """
    from ..solvers.cloth_zozo import _best_fit

    mc.hold = float(hold)
    t = np.concatenate([[0.0], np.asarray(times, float) + hold])
    rest = frames[0]
    for b in boxes:
        c = np.asarray(b.keys[0].position, float)
        he = np.asarray(b.half_extents, float)
        reach = 2.5 * max(he[0], he[1]) + 0.05
        near = (np.abs(rest[:, 2] - c[2]) <= he[2] + 0.01) & (np.hypot(rest[:, 0] - c[0], rest[:, 1] - c[1]) < reach)
        if near.sum() < 4:
            raise OutfitError(f"cannot follow the body around {b.name!r}: too few of its points are near it")
        r0 = rest[near]
        m0 = r0.mean(axis=0)
        keys = [Keyframe(0.0, b.keys[0].position, b.keys[0].rotation)]
        for tk, fk in zip(t[1:], frames, strict=True):
            r, ctr = _best_fit(r0 - m0, fk[near])
            pos = r @ (c - m0) + ctr
            rot = euler_from_matrix(r @ euler_matrix(b.keys[0].rotation))
            keys.append(Keyframe(round(float(tk), 6), tuple(round(float(v), 6) for v in pos), tuple(round(float(v), 4) for v in rot)))
        b.keys = keys


def dress(scene: Scene, o: Outfit, replace: bool = True) -> dict:
    """Add the mannequin (or, on a real character, its hidden anchors) and the outfit to ``scene``."""
    f = character_frame(scene, o)
    boxes, b = build(o, f)
    motion = getattr(f, "motion", None)
    if motion is not None:  # an animated character: sew the outfit on its first pose, then play the shot
        mc, times, frames = motion
        follow_body(boxes, mc, times, frames, max((g.sew_time for g in b.garments), default=0.0) + 0.5)
        b.notes.append(f"{mc.name!r} holds its first pose for {mc.hold:.1f} s while the outfit is sewn on, then its shot plays")
    old = owned(scene, o.name)
    if old and not replace:
        raise OutfitError(f"the scene already holds {o.name!r}; pass replace or pick another name")
    for n in old:
        scene.remove(n)
    scene.attachments = [a for a in scene.attachments if not a.object.startswith(f"{o.name}_")]
    new = [*boxes, *b.garments, *b.straps, *b.hardware]
    taken = set(scene.object_names())
    for obj in new:
        if obj.name in taken:
            raise OutfitError(f"object {obj.name!r} already exists")
        scene.add(obj)
    scene.attachments += b.attachments
    if not any(r["source"] == "anim" and r["target"] == "cloth" for r in scene.coupling):
        scene.coupling.append({"source": "anim", "target": "cloth", "mode": "one_way"})
    return {
        "outfit": o.to_dict(),
        "body": [x.name for x in boxes],
        "garments": [g.name for g in b.garments],
        "straps": [s.name for s in b.straps],
        "hardware": [h.name for h in b.hardware],
        "attachments": len(b.attachments),
        "notes": b.notes,
    }


def clearance(scene: Scene, h: float | None = None) -> dict:
    """Start-pose clearances: the closest points between different cloth objects, and cloth inside a body box.

    A contact solver refuses a start pose with overlaps, so ``dress`` is checked with this in the tests.
    """
    from scipy.spatial import cKDTree

    from .pattern import build_garment

    pts, owner = [], []
    for g in scene.garments:
        gm = build_garment(g.panels, g.seams, h or g.resolution)
        pts.append(gm.positions)
        owner += [g.name] * len(gm.positions)
    for s in scene.straps:
        pts.append(np.linspace(s.start, s.end, 10))
        owner += [s.name] * 10
    x = np.concatenate(pts)
    owner = np.array(owner)
    tree = cKDTree(x)
    worst_pair = (np.inf, None)
    for i, j in tree.query_pairs(0.05):
        if owner[i] != owner[j]:
            d = float(np.linalg.norm(x[i] - x[j]))
            if d < worst_pair[0]:
                worst_pair = (d, (owner[i], owner[j]))
    inside = []
    for box in scene.animated_boxes:
        k = box.keys[0]
        local = (x - np.asarray(k.position)) @ euler_matrix(k.rotation)
        hit = np.all(np.abs(local) < np.asarray(box.half_extents) + 0.003, axis=1)
        if hit.any():
            inside += [(box.name, n) for n in sorted(set(owner[hit]))]
    return {"closest": worst_pair[0], "between": worst_pair[1], "inside": inside}

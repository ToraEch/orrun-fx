# SPDX-License-Identifier: GPL-3.0-or-later
"""Age, sex and health on top of inheritance.

Every member is inherited as a neutral adult (age 30, sex 0, average weight, fitness and
health). Its own sliders are applied afterwards, so a child, a grandparent, an
opposite-sex sibling, a soldier brother and a sick sister all still read as the same
family. A founder made from an aged or heavy body is neutralised first (the sliders run
backwards), so what its children inherit is the person, not the age or the lifestyle.

Sliders: ``age`` (years, 0..100), ``sex`` (-1 female .. +1 male; 0 is halfway), ``weight``
(-1 thin .. +1 heavy), ``fitness`` (-1 .. +1 muscular), ``frailty`` (0 healthy .. 1 ill).

These are anthropometric approximations, not a fitted model: growth and head-size curves
from paediatric growth charts, standard child face proportions (the lower face and nose
grow last), and the well-known ageing changes (ears and nose keep growing, jowls drop,
height falls a few centimetres, hair greys). Sex differences are the textbook ones (brow
ridge, jaw, chin, nose size, shoulders against hips, about 13 cm of height). Every number
lives in this file and can be tuned. Each slider is an edit that runs exactly backwards,
so neutralising and reapplying returns the same body.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

NEUTRAL = {"age": 30.0, "sex": 0.0, "weight": 0.0, "fitness": 0.0, "frailty": 0.0}
RANGES = {"age": (0.0, 100.0), "sex": (-1.0, 1.0), "weight": (-1.0, 1.0), "fitness": (-1.0, 1.0), "frailty": (0.0, 1.0)}
LABELS = {
    "age": "Age (years)",
    "sex": "Sex (-1 female .. +1 male)",
    "weight": "Weight (-1 thin .. +1 heavy)",
    "fitness": "Fitness (-1 .. +1 muscular)",
    "frailty": "Ill health (0 .. 1)",
}

# fraction of adult standing height by age (growth charts; slow loss after 50)
HEIGHT_FRACTION = [
    (0, 0.30),
    (1, 0.43),
    (2, 0.50),
    (4, 0.59),
    (6, 0.67),
    (8, 0.74),
    (10, 0.80),
    (12, 0.86),
    (14, 0.93),
    (16, 0.97),
    (18, 1.0),
    (50, 1.0),
    (70, 0.98),
    (90, 0.955),
    (100, 0.95),
]
# head size as a fraction of the adult head (head circumference charts)
HEAD_FRACTION = [
    (0, 0.62),
    (1, 0.80),
    (2, 0.85),
    (4, 0.89),
    (6, 0.92),
    (8, 0.94),
    (10, 0.96),
    (12, 0.97),
    (14, 0.98),
    (16, 0.99),
    (18, 1.0),
    (100, 1.0),
]
# leg length relative to the adult's leg-to-height share (children are long in the trunk)
LEG_FRACTION = [(0, 0.72), (2, 0.80), (6, 0.88), (10, 0.93), (14, 0.97), (18, 1.0), (100, 1.0)]
# lower face (jaw, chin, nose) size relative to the rest of the child's head
LOWER_FACE = [(0, 0.72), (2, 0.78), (6, 0.85), (10, 0.90), (14, 0.95), (18, 1.0), (100, 1.0)]
SEX_HEIGHT_M = 0.065  # half the adult male-female mean difference
HIP_HEIGHT = 0.53  # crotch height as a share of standing height on the neutral body


def _interp(table, x):
    xs, ys = zip(*table, strict=True)
    return float(np.interp(x, xs, ys))


def vertex_normals(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    p = points[faces]
    fn = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    n = np.zeros_like(points)
    for k in range(3):
        np.add.at(n, faces[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


@dataclass
class Edit:
    """Per unit of a slider: scale a soft region about its centre and move it, or push it along the normals."""

    mask: np.ndarray
    scale: tuple = (1.0, 1.0, 1.0)
    offset: tuple = (0.0, 0.0, 0.0)
    push: float = 0.0  # metres along the outward normal

    def apply(self, p: np.ndarray, a: float, faces: np.ndarray) -> np.ndarray:
        if a == 0:
            return p
        w = self.mask[:, None]
        if self.push:
            p = p + w * vertex_normals(p, faces) * (self.push * a)
        if self.scale != (1.0, 1.0, 1.0) or self.offset != (0.0, 0.0, 0.0):
            c = (p * w).sum(0) / max(float(self.mask.sum()), 1e-12)
            s = np.asarray(self.scale, np.float64) ** a
            p = p + w * ((p - c) * (s - 1.0) + np.asarray(self.offset, np.float64) * a)
        return p


class Sliders:
    """Shared driver: ``_apply`` runs forwards (or as a reverse first guess); ``apply`` refines the reverse."""

    names: tuple[str, ...] = tuple(NEUTRAL)

    def apply(self, points: np.ndarray, height: float, mods: dict, inverse: bool = False) -> tuple[np.ndarray, float]:
        """Neutral adult body and height -> the member's body and standing height (or backwards).

        Backwards runs every edit in reverse as a first guess, then refines it until running forwards
        again lands on the given body (to well under a millimetre)."""
        p, h = self._apply(points, height, mods, inverse)
        if not inverse:
            return p, h
        q = np.asarray(points, np.float64).copy()
        q[:, 2] -= q[:, 2].min()
        for _ in range(12):
            f, _ = self._apply(p, h, mods, False)
            err = q - f
            if np.abs(err).max() < 1e-6:
                break
            p = p + err
            p[:, 2] -= p[:, 2].min()
            p *= h / float(p[:, 2].max())
        return p, h

    def _run(self, edits, p, a, inverse):
        seq = reversed(edits) if inverse else edits
        for e in seq:
            p = e.apply(p, -a if inverse else a, self.faces)
        return p

    def check(self, mods: dict | None) -> dict:
        out = check_modifiers(mods)
        bad = set(out) - set(self.names)
        if bad:
            raise ValueError(f"this species has no {sorted(bad)} slider; it has {list(self.names)}")
        return out

    def colours(self, values: dict, mods: dict, inverse: bool = False) -> dict:
        return dict(values)

    def to_json(self) -> dict:
        return {k: {"neutral": NEUTRAL[k], "range": list(RANGES[k]), "label": LABELS[k]} for k in self.names}


class HumanModifiers(Sliders):
    """The sliders for MHR-topology humans. Built once per species from its masks."""

    def __init__(self, species):
        from .species import ellipsoid_masks

        self.species = species
        self.faces = species.faces
        g = {n: species.groups[i] for i, n in enumerate(species.group_names)}
        m = species.masks
        head = g["head"]
        body = 1.0 - head
        b = species.base
        # body regions on the neutral MHR (metres, Z up, front -Y); paired ones are mirrored
        ells = {
            "shoulders": [((0.16, 0.0, 1.42), (0.06, 0.08, 0.05))],
            "chest": [((0.08, -0.08, 1.28), (0.08, 0.06, 0.07))],
            "belly": [((0.0, -0.11, 1.04), (0.12, 0.08, 0.10))],
            "hips": [((0.15, 0.0, 0.90), (0.06, 0.10, 0.08))],
            "thighs": [((0.10, 0.0, 0.70), (0.07, 0.08, 0.14))],
            "upper_arms": [((0.27, -0.02, 1.32), (0.07, 0.06, 0.07))],
            "neck": [((0.0, 0.0, 1.48), (0.06, 0.06, 0.04))],
            "back": [((0.0, 0.10, 1.20), (0.14, 0.06, 0.18))],
        }
        bm, _ = ellipsoid_masks(b, ells, body)
        face, _ = ellipsoid_masks(
            b,
            {
                "cheeks": [((0.05, -0.085, 1.575), (0.022, 0.02, 0.02))],
                "under_chin": [((0.0, -0.08, 1.505), (0.04, 0.03, 0.02))],
                "temples": [((0.07, -0.06, 1.66), (0.015, 0.02, 0.02))],
            },
            head,
        )
        r = {**bm, **face}
        limbs = g["l_arm"] + g["r_arm"] + g["l_leg"] + g["r_leg"]
        self.sex_edits = [
            Edit(m["brow"], offset=(0.0, -0.0015, 0.0)),
            Edit(m["jaw_chin"], scale=(1.06, 1.0, 1.05)),
            Edit(m["nose_bridge"] + m["nose_tip"], scale=(1.05, 1.05, 1.05)),
            Edit(m["lips"], scale=(1.0, 1.0, 0.93)),
            Edit(m["cheekbones"], push=-0.0008),
            Edit(r["shoulders"] + r["chest"], scale=(1.05, 1.0, 1.0)),
            Edit(r["hips"], scale=(0.95, 1.0, 1.0)),
            Edit(r["neck"], push=0.003),
            Edit(r["upper_arms"], push=0.002),
        ]
        self.weight_edits = [
            Edit(r["belly"], push=0.024),
            Edit(r["hips"] + r["thighs"], push=0.012),
            Edit(r["upper_arms"] + r["back"] + r["chest"], push=0.008),
            Edit(r["neck"] + r["under_chin"], push=0.008),
            Edit(r["cheeks"], push=0.004),
        ]
        self.fitness_edits = [
            Edit(r["shoulders"] + r["chest"] + r["upper_arms"], push=0.008),
            Edit(r["thighs"], push=0.005),
            Edit(r["belly"], push=-0.006),
            Edit(r["neck"], push=0.003),
        ]
        self.frailty_edits = [
            Edit(r["cheeks"], push=-0.004),
            Edit(r["temples"], push=-0.002),
            Edit(m["eyes"], push=-0.0015),
            Edit(limbs * (1.0 - r["shoulders"]), push=-0.005),
            Edit(r["belly"] + r["chest"], push=-0.006),
        ]
        self.old_edits = [  # per unit of old age (0 at 40, 1 at 80)
            Edit(m["ears"], scale=(1.10, 1.10, 1.12)),
            Edit(m["nose_tip"], scale=(1.06, 1.06, 1.05), offset=(0.0, 0.0, -0.001)),
            Edit(m["jaw_chin"], offset=(0.0, 0.0, -0.003)),
            Edit(r["cheeks"], offset=(0.0, 0.0, -0.002)),
            Edit(m["lips"], scale=(1.0, 1.0, 0.88)),
        ]
        self.head = head
        self.lower_face = m["jaw_chin"] + m["nose_tip"] + m["nose_bridge"] + m["philtrum"] + m["lips"]
        self.base_height = species.base_height

    # ---------------------------------------------------------------- shape
    def _child(self, p, age, inverse):
        """Child proportions: bigger head, smaller lower face, shorter legs. Height is handled by the caller."""
        if age >= 18:
            return p
        f = _interp(HEIGHT_FRACTION, age)
        head_rel = _interp(HEAD_FRACTION, age) / f  # head size relative to the body, before the uniform scale
        legs = _interp(LEG_FRACTION, age)
        lower = _interp(LOWER_FACE, age)
        if inverse:
            head_rel, legs, lower = 1.0 / head_rel, 1.0 / legs, 1.0 / lower
        steps = [
            lambda q: Edit(self.lower_face, scale=(lower,) * 3).apply(q, 1.0, self.faces),
            lambda q: self._scale_head(q, head_rel),
            lambda q: self._legs(q, legs),
        ]
        for s in reversed(steps) if inverse else steps:
            p = s(p)
        return p

    def _scale_head(self, p, s):
        w = self.head[:, None]
        z0 = float(p[self.head > 0.5, 2].min())  # scale about the base of the skull so the neck stays put
        c = np.array([0.0, float((p[:, 1] * self.head).sum() / self.head.sum()), z0])
        return p + w * (p - c) * (s - 1.0)

    def _legs(self, p, k):
        z = p[:, 2] - p[:, 2].min()
        zh = HIP_HEIGHT * (p[:, 2].max() - p[:, 2].min())
        z2 = np.where(z < zh, z * k, z - zh * (1.0 - k))
        return np.column_stack([p[:, 0], p[:, 1], z2 + p[:, 2].min()])

    def _apply(self, points, height, mods, inverse):
        v = {**NEUTRAL, **{k: float(x) for k, x in (mods or {}).items()}}
        age, old = v["age"], float(np.clip((v["age"] - 40.0) / 40.0, 0.0, 1.5))
        p = np.asarray(points, np.float64).copy()
        stages = [
            ("sex", lambda q, inv: self._run(self.sex_edits, q, v["sex"], inv)),
            ("weight", lambda q, inv: self._run(self.weight_edits, q, v["weight"], inv)),
            ("fitness", lambda q, inv: self._run(self.fitness_edits, q, v["fitness"], inv)),
            ("frailty", lambda q, inv: self._run(self.frailty_edits, q, v["frailty"], inv)),
            ("old", lambda q, inv: self._run(self.old_edits, q, old, inv)),
            ("child", lambda q, inv: self._child(q, age, inv)),
        ]
        for _, fn in reversed(stages) if inverse else stages:
            p = fn(p, inverse)
        frac = _interp(HEIGHT_FRACTION, age)
        if inverse:
            h = float(height) / frac - SEX_HEIGHT_M * v["sex"]
        else:
            h = (float(height) + SEX_HEIGHT_M * v["sex"]) * frac
        p[:, 2] -= p[:, 2].min()
        return p * (h / float(p[:, 2].max())), h

    # ---------------------------------------------------------------- colour
    def colours(self, values: dict, mods: dict, inverse: bool = False) -> dict:
        """Skin pallor with ill health; greying hair with age."""
        v = {**NEUTRAL, **{k: float(x) for k, x in (mods or {}).items()}}
        out = dict(values)
        sgn = -1.0 if inverse else 1.0
        if "skin_tone" in out:
            out["skin_tone"] = np.asarray(out["skin_tone"], np.float64) + sgn * v["frailty"] * np.array(
                [5.0, -4.0, -2.0]
            )
        g = float(np.clip((v["age"] - 35.0) / 35.0, 0.0, 1.0)) * 0.85
        if "hair_colour" in out and g > 0:
            grey = np.array([72.0, 0.0, 2.0])
            h = np.asarray(out["hair_colour"], np.float64)
            out["hair_colour"] = (h - g * grey) / (1.0 - g) if inverse else (1.0 - g) * h + g * grey
        return out


def check_modifiers(mods: dict) -> dict:
    out = {}
    for k, x in (mods or {}).items():
        if k not in NEUTRAL:
            raise ValueError(f"unknown slider {k!r}; known: {sorted(NEUTRAL)}")
        lo, hi = RANGES[k]
        if not lo <= float(x) <= hi:
            raise ValueError(f"{k} = {x} is outside [{lo}, {hi}]")
        out[k] = float(x)
    return out


class GenericModifiers(Sliders):
    """Sliders for any species, from its species file's ``sliders`` block (only the sliders it lists):

    ``age``: {"adult_age": years at full size (18), "lifespan": years (80), "head": a region or body-part
    name scaled like a child's head}. ``sex``: {"height": metres between the sexes' means / 2, "regions":
    {region: {"scale": [..], "offset": [..]}} per unit of +1}. ``weight``, ``fitness``, ``frailty``:
    {"push": metres along the normals per unit, outside the head}."""

    def __init__(self, species, cfg: dict):
        self.species = species
        self.faces = species.faces
        self.cfg = cfg
        self.names = tuple(k for k in NEUTRAL if k in cfg)
        head_name = cfg.get("age", {}).get("head", "head")
        if head_name in species.masks:
            self.head = species.masks[head_name]
        elif head_name in species.group_names:
            self.head = species.groups[species.group_names.index(head_name)]
        else:
            self.head = None
        body = np.ones(len(species.base)) if self.head is None else 1.0 - self.head
        self.push = {
            k: [Edit(body, push=float(cfg[k].get("push", 0.01)))] for k in ("weight", "fitness", "frailty") if k in cfg
        }
        self.sex_edits = [
            Edit(species.masks[r], scale=tuple(e.get("scale", (1, 1, 1))), offset=tuple(e.get("offset", (0, 0, 0))))
            for r, e in cfg.get("sex", {}).get("regions", {}).items()
        ]

    def _ages(self, age):
        a = self.cfg.get("age", {})
        adult, life = float(a.get("adult_age", 18.0)), float(a.get("lifespan", 80.0))
        # map the species' age onto the human curves
        return age * 18.0 / adult if age < adult else 18.0 + (age - adult) * 62.0 / max(life - adult, 1e-6)

    def _apply(self, points, height, mods, inverse):
        v = {**NEUTRAL, **{k: float(x) for k, x in (mods or {}).items()}}
        if "age" not in self.cfg:
            v["age"] = NEUTRAL["age"]
        hage = self._ages(v["age"]) if "age" in self.cfg else 30.0
        p = np.asarray(points, np.float64).copy()
        stages = [lambda q, inv: self._run(self.sex_edits, q, v["sex"], inv)]
        for k, edits in self.push.items():
            stages.append(lambda q, inv, k=k, edits=edits: self._run(edits, q, v[k], inv))
        if self.head is not None and hage < 18:
            rel = _interp(HEAD_FRACTION, hage) / _interp(HEIGHT_FRACTION, hage)
            stages.append(lambda q, inv: self._scale_head(q, 1.0 / rel if inv else rel))
        for fn in reversed(stages) if inverse else stages:
            p = fn(p, inverse)
        frac = _interp(HEIGHT_FRACTION, hage)
        dh = float(self.cfg.get("sex", {}).get("height", 0.0)) * v["sex"]
        h = float(height) / frac - dh if inverse else (float(height) + dh) * frac
        p[:, 2] -= p[:, 2].min()
        return p * (h / float(p[:, 2].max())), h

    def _scale_head(self, p, s):
        sel = self.head > 0.5
        z0 = float(p[sel, 2].min()) if sel.any() else float(p[:, 2].min())
        c = np.array([0.0, float((p[:, 1] * self.head).sum() / max(self.head.sum(), 1e-12)), z0])
        return p + self.head[:, None] * (p - c) * (s - 1.0)

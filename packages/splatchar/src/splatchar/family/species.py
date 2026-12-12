# SPDX-License-Identifier: GPL-3.0-or-later
"""Species: which traits a character has, how heritable each is, and how a body mesh splits into them.

A character's shape is a rest mesh on the species' topology (package frame: metres, Z up,
feet on Z = 0). It splits into three layers that are inherited separately:

* **height**, a number in metres. Every other layer is measured on the body scaled to the
  species' base height, so a tall father and a short mother still share a nose.
* **proportions**, one translation per body part (head, neck, torso, arms, hands, legs,
  feet), blended through the skin weights. This is where bone lengths live, and it moves
  the face as one piece, so face regions taken from different parents never tear apart.
* **region details**, the rest of the shape, cut into soft regions (nose tip, philtrum,
  inner eye corners, ears, ...). The region masks add up to one on every vertex, so a body
  is exactly the sum of its regions, and blending each region from a different parent stays
  smooth across the feathered borders.

Colours (Lab), plain numbers, choices and seeds sit beside the shape traits.

Human regions and heritability. The heritable face regions are the ones 3D twin studies
measure (Tsagkrasoulis et al. 2017, TwinsUK: the nose tip, the area above the upper lip,
the cheekbones and the inner eye corners are the most heritable parts of the face). The
numbers below keep that order; their sizes are art-directed defaults, not measured
coefficients. Height (about 0.8), eye colour (about 0.95) and skin pigmentation are among
the best-measured heritable human traits; build is about half heritable.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np

KINDS = ("shape", "proportions", "height", "scalar", "color", "choice", "seed")


@dataclass
class TraitSpec:
    name: str
    kind: str
    heritability: float
    label: str = ""
    sharpness: float = 0.5  # 0: blend parents by weight; 1: take the whole trait from one parent
    mean: Any = None  # species mean for scalar, color and height traits
    sigma: Any = 1.0  # population spread (same units as the trait; shape: multiplier on the variation modes)
    low: Any = None  # clamp for scalar, color and height values
    high: Any = None
    options: tuple[str, ...] = ()  # choice traits

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"trait {self.name!r}: kind must be one of {KINDS}")
        if self.kind == "choice" and not self.options:
            raise ValueError(f"choice trait {self.name!r} needs options")

    def clamp(self, v):
        if self.low is None and self.high is None:
            return v
        return np.clip(v, self.low if self.low is not None else -np.inf, self.high if self.high is not None else np.inf)

    def to_json(self) -> dict:
        d = {
            "name": self.name,
            "kind": self.kind,
            "heritability": self.heritability,
            "label": self.label or self.name.replace("_", " "),
            "sharpness": self.sharpness,
        }
        for k in ("mean", "sigma", "low", "high"):
            v = getattr(self, k)
            if v is not None and self.kind not in ("shape", "proportions"):
                d[k] = np.asarray(v).tolist()
        if self.options:
            d["options"] = list(self.options)
        return d


def height_of(points: np.ndarray) -> float:
    return float(points[:, 2].max() - points[:, 2].min())


@dataclass
class Species:
    """A species' traits, base mesh and region masks. ``masks`` is keyed by shape trait name."""

    name: str
    base: np.ndarray  # (V, 3) the species' mean rest body
    faces: np.ndarray  # (F, 3)
    traits: dict[str, TraitSpec]
    masks: dict[str, np.ndarray]  # shape trait -> (V,) weights; they sum to 1 on every vertex
    groups: np.ndarray  # (G, V) body-part weights for the proportions layer; columns sum to 1
    group_names: list[str]
    modes: np.ndarray | None = None  # (M, V, 3) population variation modes (one sigma each), or None
    source: str = ""
    meta: dict = field(default_factory=dict)
    rig: dict | None = None  # joints, parents, bind (J, 4, 4), joint_indices, joint_weights: for exporting members

    def __post_init__(self):
        self.base = np.asarray(self.base, np.float64)
        self.faces = np.asarray(self.faces, np.int64)
        self.groups = np.asarray(self.groups, np.float64)
        V = len(self.base)
        shape = [n for n, t in self.traits.items() if t.kind == "shape"]
        if sorted(shape) != sorted(self.masks):
            raise ValueError(f"masks {sorted(self.masks)} must match the shape traits {sorted(shape)}")
        total = sum(np.asarray(self.masks[n], np.float64) for n in shape) if shape else np.zeros(V)
        if shape and not np.allclose(total, 1.0, atol=1e-6):
            raise ValueError("region masks must add up to 1 on every vertex")
        if self.groups.shape[1] != V or not np.allclose(self.groups.sum(0), 1.0, atol=1e-6):
            raise ValueError("group weights must be (G, V) and add up to 1 on every vertex")
        self._gsum = np.maximum(self.groups.sum(1), 1e-12)
        self._population = None
        self._sliders = None

    # --- layers
    @property
    def base_height(self) -> float:
        return height_of(self.base)

    def shape_traits(self) -> list[str]:
        return [n for n, t in self.traits.items() if t.kind == "shape"]

    def normalise(self, points: np.ndarray) -> tuple[np.ndarray, float]:
        """Feet on the ground and scaled to the base height. Returns (points, original height)."""
        p = np.asarray(points, np.float64).copy()
        if p.shape != self.base.shape:
            raise ValueError(f"mesh has {p.shape} points; the {self.name} species needs {self.base.shape}")
        p[:, 2] -= p[:, 2].min()
        h = height_of(p)
        return p * (self.base_height / h), h

    def split_deviation(self, dev: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(proportions (G, 3), detail (V, 3)) of a deviation from the base."""
        t = (self.groups @ dev) / self._gsum[:, None]
        return t, dev - self.groups.T @ t

    def decompose(self, points: np.ndarray) -> dict[str, np.ndarray]:
        """A body mesh -> its height, proportions and full detail field (every shape trait reads its region of it)."""
        n, h = self.normalise(points)
        props, detail = self.split_deviation(n - self.base)
        return {"height": np.array([h]), "proportions": props, "detail": detail}

    def compose(self, height: float, proportions: np.ndarray, details: dict[str, np.ndarray]) -> np.ndarray:
        """Height, proportions and one detail field per shape trait -> the body mesh."""
        dev = self.groups.T @ np.asarray(proportions, np.float64)
        for name in self.shape_traits():
            dev = dev + self.masks[name][:, None] * details[name]
        p = self.base + dev
        p[:, 2] -= p[:, 2].min()
        return p * (float(height) / height_of(p))

    def sliders(self):
        """Age, sex and health sliders for this species (``modifiers.py``), built once."""
        if self._sliders is None:
            from .modifiers import GenericModifiers, HumanModifiers

            if not self.has_sliders():
                raise ValueError(f"the {self.name} species has no age, sex or health sliders")
            if self.meta.get("topology") == "mhr":
                self._sliders = HumanModifiers(self)
            else:
                self._sliders = GenericModifiers(self, self.meta["sliders"])
        return self._sliders

    def has_sliders(self) -> bool:
        return self.meta.get("topology") == "mhr" or bool(self.meta.get("sliders"))

    def population(self) -> tuple[np.ndarray, np.ndarray]:
        """Variation modes as (detail fields (M, V, 3), proportions (M, G, 3)); a random combination with
        unit normal weights is one population-scale deviation. Species without measured modes get
        synthetic ones: random resizes of every region, the same for every family, so adding a founder
        never reshuffles existing children."""
        if self._population is None:
            if self.modes is not None:
                modes = self.modes
            else:
                from .demo import demo_body

                k = 16
                modes = np.stack([demo_body(self, 1000 + i) - self.base for i in range(k)]) / np.sqrt(k)
            split = [self.split_deviation(m) for m in modes]
            self._population = (np.stack([s[1] for s in split]), np.stack([s[0] for s in split]))
        return self._population

    def to_json(self) -> dict:
        return {
            "name": self.name,
            "points": len(self.base),
            "base_height_m": round(self.base_height, 4),
            "groups": self.group_names,
            "variation_modes": 0 if self.modes is None else len(self.modes),
            "source": self.source,
            "traits": [t.to_json() for t in self.traits.values()],
        }


# --------------------------------------------------------------------------- human (MHR topology)

# Body parts for the proportions layer, by MHR joint name.
HUMAN_GROUPS = {
    "head": ("c_head", "c_jaw", "c_teeth", "c_tongue", "r_eye", "l_eye"),
    "neck": ("c_neck",),
    "torso": ("body_world", "root", "c_spine", "r_clavicle", "l_clavicle"),
    "l_arm": ("l_uparm", "l_lowarm"),
    "r_arm": ("r_uparm", "r_lowarm"),
    "l_hand": ("l_wrist", "l_pinky", "l_ring", "l_middle", "l_index", "l_thumb"),
    "r_hand": ("r_wrist", "r_pinky", "r_ring", "r_middle", "r_index", "r_thumb"),
    "l_leg": ("l_upleg", "l_lowleg"),
    "r_leg": ("r_upleg", "r_lowleg"),
    "l_foot": ("l_foot", "l_talocrural", "l_subtalar", "l_transversetarsal", "l_ball"),
    "r_foot": ("r_foot", "r_talocrural", "r_subtalar", "r_transversetarsal", "r_ball"),
}

# Face regions as soft ellipsoids (centre, sigma radii) in the package frame of MHR's neutral body
# (metres, Z up, the face looks down -Y, eyes at about (+-0.032, -0.105, 1.626)). A feature mask is
# max over its ellipsoids of exp(-d^2 / 2), times the head weight. Paired features are mirrored.
_E = (-0.105, 1.626)  # eye line: y, z


def _m(x, dy, dz, r):
    return ((x, _E[0] + dy, _E[1] + dz), r)


HUMAN_REGIONS: dict[str, list] = {
    "eyes": [_m(0.033, 0.000, 0.000, (0.013, 0.012, 0.009))],
    "inner_eye_corners": [_m(0.015, -0.010, -0.004, (0.007, 0.010, 0.007))],
    "brow": [_m(0.034, -0.016, 0.022, (0.020, 0.014, 0.008)), _m(0.0, -0.022, 0.020, (0.012, 0.012, 0.010))],
    "nose_bridge": [_m(0.0, -0.024, -0.010, (0.010, 0.014, 0.016))],
    "nose_tip": [_m(0.0, -0.045, -0.032, (0.014, 0.014, 0.011))],
    "philtrum": [_m(0.0, -0.036, -0.054, (0.009, 0.012, 0.008))],
    "lips": [_m(0.0, -0.030, -0.072, (0.021, 0.014, 0.009))],
    "cheekbones": [_m(0.052, -0.006, -0.022, (0.016, 0.016, 0.014))],
    "jaw_chin": [_m(0.0, -0.024, -0.108, (0.020, 0.018, 0.016)), _m(0.058, 0.040, -0.090, (0.016, 0.022, 0.020))],
    "ears": [_m(0.083, 0.075, -0.006, (0.012, 0.020, 0.026))],
    "hairline": [_m(0.0, -0.006, 0.072, (0.050, 0.030, 0.020))],
}

# (kind, heritability, label, sharpness) for the shape traits; order = UI order.
HUMAN_SHAPE = {
    "face_shape": (0.45, "Face shape", 0.4),
    "brow": (0.50, "Brow", 0.5),
    "eyes": (0.55, "Eyes", 0.5),
    "inner_eye_corners": (0.65, "Inner eye corners", 0.5),
    "nose_bridge": (0.55, "Nose bridge", 0.6),
    "nose_tip": (0.70, "Nose tip", 0.6),
    "philtrum": (0.65, "Philtrum (above the lip)", 0.5),
    "lips": (0.50, "Lips", 0.5),
    "ears": (0.55, "Ears", 0.7),
    "jaw_chin": (0.50, "Jaw and chin", 0.5),
    "cheekbones": (0.60, "Cheekbones", 0.5),
    "hairline": (0.45, "Hairline and forehead", 0.5),
    "build": (0.50, "Build", 0.3),
}


def _human_traits() -> dict[str, TraitSpec]:
    t: dict[str, TraitSpec] = {}
    for name, (h, label, sharp) in HUMAN_SHAPE.items():
        t[name] = TraitSpec(name, "shape", h, label, sharp)
    t["proportions"] = TraitSpec("proportions", "proportions", 0.75, "Bone proportions", 0.3)
    t["height"] = TraitSpec("height", "height", 0.80, "Height", 0.2, mean=1.70, sigma=0.08, low=0.4, high=2.4)
    # CIE Lab colours: L 0..100, a and b about -60..60
    t["skin_tone"] = TraitSpec(
        "skin_tone",
        "color",
        0.85,
        "Skin tone",
        0.2,
        mean=(60.0, 14.0, 20.0),
        sigma=(12.0, 3.0, 4.0),
        low=(15.0, -5.0, 0.0),
        high=(85.0, 30.0, 40.0),
    )
    t["undertone"] = TraitSpec(
        "undertone", "scalar", 0.60, "Undertone (cool -1 .. warm +1)", 0.5, mean=0.0, sigma=0.4, low=-1.0, high=1.0
    )
    t["eye_colour"] = TraitSpec(
        "eye_colour",
        "color",
        0.95,
        "Eye colour",
        0.9,
        mean=(40.0, 4.0, 18.0),
        sigma=(12.0, 4.0, 10.0),
        low=(10.0, -20.0, -30.0),
        high=(75.0, 25.0, 50.0),
    )
    t["hair_colour"] = TraitSpec(
        "hair_colour",
        "color",
        0.90,
        "Hair colour",
        0.6,
        mean=(28.0, 5.0, 12.0),
        sigma=(14.0, 3.0, 8.0),
        low=(5.0, -5.0, -10.0),
        high=(90.0, 30.0, 45.0),
    )
    return t


def ellipsoid_masks(points: np.ndarray, regions: dict[str, list], within: np.ndarray, mirror: bool = True):
    """Soft feature masks (each <= ``within``) and the remainder ``within - sum`` (>= 0)."""
    feats = {}
    for name, ells in regions.items():
        g = np.zeros(len(points))
        for c, r in ells:
            cs = [np.asarray(c, np.float64)]
            if mirror and abs(cs[0][0]) > 1e-9:
                cs.append(cs[0] * np.array([-1.0, 1.0, 1.0]))
            for cc in cs:
                d2 = (((points - cc) / np.asarray(r, np.float64)) ** 2).sum(1)
                g = np.maximum(g, np.exp(-0.5 * d2))
        feats[name] = g * within
    s = sum(feats.values())
    over = np.where(s > within, within / np.maximum(s, 1e-12), 1.0)
    feats = {k: v * over for k, v in feats.items()}
    rest = np.clip(within - sum(feats.values()), 0.0, None)
    return feats, rest


def joint_group_weights(joint_names, joint_indices, joint_weights, groups: dict[str, tuple[str, ...]]):
    """(G, V) body-part weights from skin weights; every joint must fall in exactly one group."""
    jn = list(joint_names)
    jg = np.full(len(jn), -1)
    names = list(groups)
    for j, n in enumerate(jn):
        for g, prefixes in enumerate(names):
            if any(n.startswith(p) for p in groups[prefixes]):
                jg[j] = g
                break
        if jg[j] < 0:
            raise ValueError(f"joint {n!r} is in no body part")
    ji = np.asarray(joint_indices, np.int64)
    jw = np.asarray(joint_weights, np.float64)
    jw = jw / np.maximum(jw.sum(1, keepdims=True), 1e-12)
    W = np.zeros((len(names), len(ji)))
    for k in range(ji.shape[1]):
        np.add.at(W, (jg[ji[:, k]], np.arange(len(ji))), jw[:, k])
    return W, names


def human_species(model=None) -> Species:
    """The human species on MHR topology.

    ``model``: a loaded ``splatchar.mhr.MHRModel`` (any LOD) gives the full-resolution base and
    MHR's 45 identity shapes as variation modes. Without it, the bundled neutral body (LOD 4,
    2,461 points) is used and variation uses synthetic region resizes."""
    if model is None:
        d = json.loads(resources.files("splatchar").joinpath("data/mhr_neutral.json").read_text())
        base = np.asarray(d["points"], np.float64)
        faces = np.asarray(d["faces"], np.int64)
        joints, ji, jw = d["joints"], d["joint_indices"], d["joint_weights"]
        bind = np.tile(np.eye(4), (len(joints), 1, 1))
        bind[:, :3, :] = np.asarray(d["bind"], np.float64)
        parents = [int(p) for p in d["parents"]]
        modes = None
        source = "MHR neutral body, LOD 4 (bundled)"
        lod = 4
    else:
        from ..mhr import CONVERT

        lift = model.ground_lift()
        base = model.to_package_points(model.rest_vertices(), lift)
        faces = model.faces
        joints, ji, jw = model.joint_names, model.skin_indices, model.skin_weights
        bind, parents = model.bind_matrices(lift), [int(p) for p in model.parents]
        modes = model.identity_shapes @ CONVERT.T  # identity shapes are linear: rotate and scale only
        source = f"MHR LOD {model.lod} with its {len(modes)} identity shapes as variation modes"
        lod = model.lod
    groups, gnames = joint_group_weights(joints, ji, jw, HUMAN_GROUPS)
    head = groups[gnames.index("head")]
    feats, rest = ellipsoid_masks(base, HUMAN_REGIONS, head)
    masks = {"face_shape": rest, **feats, "build": 1.0 - head}
    return Species(
        "human",
        base,
        faces,
        _human_traits(),
        masks,
        groups,
        gnames,
        modes=modes,
        source=source,
        meta={"topology": "mhr", "lod": lod},
        rig={
            "joints": list(joints),
            "parents": parents,
            "bind": np.asarray(bind, np.float64),
            "joint_indices": np.asarray(ji, np.int64),
            "joint_weights": np.asarray(jw, np.float64),
        },
    )


# --------------------------------------------------------------------------- any species, from a file

SPECIES_FORMAT = "splatchar-species/1"


def _read_mesh(path: Path) -> tuple[np.ndarray, np.ndarray]:
    pts, faces = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        t = line.split()
        if not t:
            continue
        if t[0] == "v":
            pts.append([float(x) for x in t[1:4]])
        elif t[0] == "f":
            idx = [int(x.split("/")[0]) - 1 for x in t[1:]]
            faces += [[idx[0], idx[k], idx[k + 1]] for k in range(1, len(idx) - 1)]  # fan-triangulate
    return np.asarray(pts, np.float64), np.asarray(faces, np.int64)


def _soft_masks(points: np.ndarray, spec: dict, within: np.ndarray, npz) -> dict[str, np.ndarray]:
    """Region weights from ellipsoids ({"ellipsoids": [[centre, radii], ...], "mirror": bool}) or from
    painted vertex weights in the species' npz file ({"weights": "<array name>"})."""
    out = {}
    for name, r in spec.items():
        if "weights" in r:
            if npz is None:
                raise ValueError(f"region {name!r} names painted weights but the species file has no 'weights' npz")
            if r["weights"] not in npz.files:
                raise ValueError(f"region {name!r}: the weights file has no array {r['weights']!r}")
            w = np.asarray(npz[r["weights"]], np.float64)
            if w.shape != (len(points),):
                raise ValueError(f"region {name!r}: weights must have one value per point")
            out[name] = np.clip(w, 0.0, 1.0) * within
        else:
            m, _ = ellipsoid_masks(points, {name: r["ellipsoids"]}, within, mirror=bool(r.get("mirror", True)))
            out[name] = m[name]
    s = sum(out.values()) if out else np.zeros(len(points))
    over = np.where(s > within, within / np.maximum(s, 1e-12), 1.0)
    return {k: v * over for k, v in out.items()}


def load_species(path: str | Path) -> Species:
    """A species from a ``species.json`` file. Paths inside it are relative to the file.

    Keys: ``name``; ``mesh`` (OBJ of the species' mean body, metres, Z up, feet on Z = 0, or "mhr" for
    the bundled human topology, then ``base_edits`` may reshape it); ``weights`` (optional npz with
    painted region weights and ``modes``, an (M, V, 3) array of variation modes); ``regions``
    ({name: {ellipsoids | weights, heritability, label, sharpness, mirror}}); ``rest`` (the region
    that takes whatever the others leave, with its heritability); ``groups`` (body parts for the
    proportions layer, as ellipsoids, default one part); ``height`` ({mean, sigma, heritability});
    ``traits`` (a list of {name, kind: scalar | color | choice | seed, heritability, mean, sigma, low,
    high, options, label, sharpness}); ``display_colour`` (the colour trait the contact sheet uses);
    ``sliders`` ({"age": {"adult_age": ..., "lifespan": ...}, "sex": {"height": ...}} or omit).
    """
    path = Path(path)
    d = json.loads(path.read_text(encoding="utf-8"))
    if d.get("format") != SPECIES_FORMAT:
        raise ValueError(f"{path} is not a {SPECIES_FORMAT} file")
    rig = None
    if d["mesh"] == "mhr":
        h = human_species()
        base, faces, rig = h.base.copy(), h.faces, h.rig
        for e in d.get("base_edits", []):
            from .demo import region_edit

            base = region_edit(h, base, e["region"], e.get("scale", (1, 1, 1)), e.get("offset", (0, 0, 0)))
        base[:, 2] -= base[:, 2].min()
    else:
        base, faces = _read_mesh(path.parent / d["mesh"])
    npz = np.load(path.parent / d["weights"], allow_pickle=False) if d.get("weights") else None
    try:
        V = len(base)
        ones = np.ones(V)
        feats = _soft_masks(base, d.get("regions", {}), ones, npz)
        rest_spec = d.get("rest", {"name": "body", "heritability": 0.4})
        masks = {**feats, rest_spec["name"]: np.clip(1.0 - sum(feats.values(), np.zeros(V)), 0.0, None)}
        if d.get("groups"):
            raw = []
            names = list(d["groups"])
            for n in names:
                m, _ = ellipsoid_masks(
                    base, {n: d["groups"][n]["ellipsoids"]}, ones, bool(d["groups"][n].get("mirror"))
                )
                raw.append(m[n] + 1e-9)
            groups = np.stack(raw)
            groups /= groups.sum(0)
        else:
            groups, names = np.ones((1, V)), ["all"]
        if rig is not None and d.get("groups") is None and d["mesh"] == "mhr":
            groups, names = joint_group_weights(rig["joints"], rig["joint_indices"], rig["joint_weights"], HUMAN_GROUPS)
        traits: dict[str, TraitSpec] = {}
        for name, r in d.get("regions", {}).items():
            traits[name] = TraitSpec(
                name, "shape", float(r.get("heritability", 0.5)), r.get("label", ""), float(r.get("sharpness", 0.5))
            )
        traits[rest_spec["name"]] = TraitSpec(
            rest_spec["name"],
            "shape",
            float(rest_spec.get("heritability", 0.4)),
            rest_spec.get("label", ""),
            float(rest_spec.get("sharpness", 0.3)),
        )
        p = d.get("proportions", {})
        traits["proportions"] = TraitSpec(
            "proportions",
            "proportions",
            float(p.get("heritability", 0.7)),
            "Proportions",
            float(p.get("sharpness", 0.3)),
        )
        hd = d.get("height", {})
        bh = height_of(base)
        traits["height"] = TraitSpec(
            "height",
            "height",
            float(hd.get("heritability", 0.8)),
            "Height",
            float(hd.get("sharpness", 0.2)),
            mean=float(hd.get("mean", bh)),
            sigma=float(hd.get("sigma", 0.05 * bh)),
            low=0.1 * bh,
            high=3.0 * bh,
        )
        for t in d.get("traits", []):
            if t["kind"] not in ("scalar", "color", "choice", "seed"):
                raise ValueError(f"trait {t['name']!r}: kind must be scalar, color, choice or seed")
            if t["name"] in traits:
                raise ValueError(f"trait {t['name']!r} is defined twice")
            traits[t["name"]] = TraitSpec(
                t["name"],
                t["kind"],
                float(t.get("heritability", 0.5)),
                t.get("label", ""),
                float(t.get("sharpness", 0.5 if t["kind"] != "choice" else 1.0)),
                mean=t.get(
                    "mean", 0.0 if t["kind"] == "scalar" else (50.0, 0.0, 0.0) if t["kind"] == "color" else None
                ),
                sigma=t.get("sigma", 1.0),
                low=t.get("low"),
                high=t.get("high"),
                options=tuple(t.get("options", ())),
            )
        modes = None
        if npz is not None and "modes" in npz.files:
            modes = np.asarray(npz["modes"], np.float64)
            if modes.shape[1:] != base.shape:
                raise ValueError("modes must be (M, points, 3)")
    finally:
        if npz is not None:
            npz.close()
    meta = {
        "topology": "file",
        "file": str(path),
        "sliders": d.get("sliders", {}),
        "display_colour": d.get("display_colour", ""),
    }
    return Species(
        d["name"],
        base,
        faces,
        traits,
        masks,
        groups,
        names,
        modes=modes,
        source=f"species file {path.name}",
        meta=meta,
        rig=rig,
    )

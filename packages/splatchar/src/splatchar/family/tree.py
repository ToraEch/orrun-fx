# SPDX-License-Identifier: GPL-3.0-or-later
"""A family tree of characters, saved as a folder (``family.json`` plus ``values.npz``).

Founders are made by hand (a body mesh plus colours). Every other member names its parents
and is resolved from them on demand, so relatives stay live-linked: change a founder's nose
and every member who inherited it changes too. What a member does with each trait:

* ``inherit`` (default): the inheritance rule in ``inherit.py``.
* ``pin`` to a parent: an exact copy of that parent's trait ("always mum's nose"); it still
  follows the parent when the parent changes.
* ``freeze``: keep the value the trait had when it was frozen; family changes no longer reach it.
* ``override``: a value set by hand.

A **signature** trait is shared by every descendant of the member it comes from (the family
nose), unless a descendant pins, freezes or overrides it.

Member controls: ``resemblance`` (0 unrelated .. 0.5 natural .. 1 a pure blend of the
parents), per-parent ``weights``, ``variation`` (how far siblings spread) and ``seed`` (which
sibling this is).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .inherit import inherit_discrete, inherit_value, normalise_weights, trait_rng
from .species import Species, height_of, human_species

FORMAT = "splatchar-family/1"
MODES = ("inherit", "pin", "freeze", "override")


@dataclass
class Member:
    id: str
    name: str = ""
    parents: list[str] = field(default_factory=list)
    weights: list[float] = field(default_factory=list)
    resemblance: float = 0.5
    variation: float = 0.35
    seed: int = 0
    controls: dict[str, dict] = field(default_factory=dict)  # trait -> {"mode": ..., "parent": ...}
    modifiers: dict[str, float] = field(default_factory=dict)  # age, sex, weight, fitness, frailty (not inherited)

    @property
    def founder(self) -> bool:
        return not self.parents

    def to_json(self) -> dict:
        d = {"id": self.id, "name": self.name or self.id, "parents": self.parents}
        if not self.founder:
            d.update(
                weights=self.weights,
                resemblance=self.resemblance,
                variation=self.variation,
                seed=self.seed,
            )
        d["controls"] = self.controls
        if self.modifiers:
            d["modifiers"] = self.modifiers
        return d

    @classmethod
    def from_json(cls, d: dict) -> Member:
        return cls(
            id=d["id"],
            name=d.get("name", d["id"]),
            parents=list(d.get("parents", [])),
            weights=[float(w) for w in d.get("weights", [])],
            resemblance=float(d.get("resemblance", 0.5)),
            variation=float(d.get("variation", 0.35)),
            seed=int(d.get("seed", 0)),
            controls=dict(d.get("controls", {})),
            modifiers={k: float(v) for k, v in d.get("modifiers", {}).items()},
        )


def _species_from_json(d: dict, base_dir: Path | None = None) -> Species:
    kind = d.get("kind", "human")
    if kind == "file":
        from .species import load_species

        p = Path(d["path"])
        if not p.is_absolute() and base_dir is not None:
            import os

            p = Path(os.path.normpath(base_dir / p))  # lexical, so a symlinked folder doesn't break ".."
        return load_species(p)
    if kind == "human":
        if d.get("assets") or d.get("lod"):
            from ..mhr import MHRModel

            return human_species(MHRModel.load(d.get("assets") or None, int(d.get("lod", 1))))
        return human_species()
    raise ValueError(f"unknown species kind {kind!r}")


def _noise(t, det_modes: np.ndarray, prop_modes: np.ndarray, n: int):
    """One population-scale random deviation of trait ``t`` per call (always the same draws for a kind)."""
    if t.kind in ("shape", "proportions"):
        modes = det_modes if t.kind == "shape" else prop_modes
        s = float(np.mean(t.sigma))
        return lambda r: s * np.tensordot(r.standard_normal(len(modes)), modes, 1)
    sig = np.asarray(t.sigma, np.float64).reshape(-1)
    return lambda r: sig * r.standard_normal(n)


class Family:
    def __init__(self, species: Species, name: str = "Family", species_ref: dict | None = None):
        self.species = species
        self.name = name
        self.species_ref = species_ref or {"kind": species.name}
        self.members: dict[str, Member] = {}
        self.values: dict[str, np.ndarray] = {}  # "<member>/<trait>" -> stored value (founders, frozen, overrides)
        self.signature: dict[str, str] = {}  # trait -> member it comes from
        self._cache: dict[str, dict] | None = None

    # ------------------------------------------------------------------ files
    @staticmethod
    def _dir(path: str | Path) -> Path:
        p = Path(path)
        return p.parent if p.suffix == ".json" else p

    def save(self, path: str | Path) -> Path:
        d = self._dir(path)
        d.mkdir(parents=True, exist_ok=True)
        doc = {
            "format": FORMAT,
            "name": self.name,
            "species": self.species_ref,
            "signature": self.signature,
            "members": [m.to_json() for m in self.members.values()],
        }
        (d / "family.json").write_text(json.dumps(doc, indent=2))
        np.savez_compressed(d / "values.npz", **{k.replace("/", "|"): v for k, v in self.values.items()})
        return d / "family.json"

    @classmethod
    def load(cls, path: str | Path, species: Species | None = None) -> Family:
        d = cls._dir(path)
        doc = json.loads((d / "family.json").read_text())
        if doc.get("format") != FORMAT:
            raise ValueError(f"{d / 'family.json'} is not a {FORMAT} file")
        fam = cls(species or _species_from_json(doc["species"], d), doc.get("name", "Family"), doc["species"])
        for m in doc["members"]:
            fam.members[m["id"]] = Member.from_json(m)
        fam.signature = dict(doc.get("signature", {}))
        vz = d / "values.npz"
        if vz.is_file():
            with np.load(vz, allow_pickle=False) as z:
                fam.values = {k.replace("|", "/"): z[k] for k in z.files}
        return fam

    # ------------------------------------------------------------------ editing
    def _touch(self):
        self._cache = None

    def _check_new(self, mid: str):
        if not mid or "/" in mid or "|" in mid:
            raise ValueError("member ids must be non-empty and must not contain '/' or '|'")
        if mid in self.members:
            raise ValueError(f"member {mid!r} already exists")

    def _default_value(self, trait: str):
        t = self.species.traits[trait]
        if t.kind == "choice":
            return np.array(t.options[0])
        if t.kind == "seed":
            return np.array(0, np.int64)
        return np.asarray(t.mean, np.float64).reshape(-1)

    def _encode(self, trait: str, value) -> np.ndarray:
        t = self.species.traits[trait]
        if t.kind == "choice":
            if str(value) not in t.options:
                raise ValueError(f"{trait}: {value!r} is not one of {t.options}")
            return np.array(str(value))
        if t.kind == "seed":
            return np.array(int(value), np.int64)
        v = np.asarray(value, np.float64)
        if t.kind in ("scalar", "height"):
            v = v.reshape(1)
        elif t.kind == "color":
            v = v.reshape(3)
        elif t.kind == "proportions":
            v = v.reshape(len(self.species.group_names), 3)
        elif t.kind == "shape":
            v = v.reshape(self.species.base.shape)
        return np.asarray(t.clamp(v)) if t.kind in ("scalar", "height", "color") else v

    def add_founder(
        self, mid: str, points: np.ndarray | None = None, name: str = "", modifiers: dict | None = None, **traits
    ) -> Member:
        """A hand-made member. ``points``: its rest body on the species topology (default: the species
        base) as it looks with its ``modifiers`` (age, sex, health); those are taken off before anything is
        stored, so children inherit the neutral adult. Keyword traits set colours, numbers, choices and
        seeds as they look on the founder; ``height`` is its standing height and rescales the body."""
        self._check_new(mid)
        unknown = set(traits) - set(self.species.traits)
        if unknown:
            raise ValueError(f"unknown traits {sorted(unknown)}")
        m = Member(mid, name or mid, modifiers=self._check_mods(modifiers))
        self.members[mid] = m
        pts = np.asarray(self.species.base if points is None else points, np.float64)
        if "height" in traits:
            pts = pts.copy()
            pts[:, 2] -= pts[:, 2].min()
            pts *= float(np.asarray(traits.pop("height")).reshape(-1)[0]) / height_of(pts)
        try:
            self.set_body(mid, pts)
            given = {k: self._encode(k, v) for k, v in traits.items()}
            if m.modifiers:
                given = self.species.sliders().colours(given, m.modifiers, inverse=True)
            for tname, t in self.species.traits.items():
                if t.kind in ("shape", "proportions", "height"):
                    continue
                v = given[tname] if tname in given else self._default_value(tname)
                self.values[f"{mid}/{tname}"] = self._encode(tname, v)
        except Exception:
            del self.members[mid]
            raise
        self._touch()
        return m

    def _check_mods(self, mods: dict | None) -> dict:
        if not mods:
            return {}
        return self.species.sliders().check(mods)  # raises for species without sliders

    def set_modifiers(self, mid: str, **mods) -> Member:
        """Change a member's age, sex or health sliders. They are never inherited, so only this member
        changes. On a founder the stored (neutral) traits stay as they are."""
        m = self.members[mid]
        new = {**m.modifiers, **self._check_mods(mods)}
        m.modifiers = {k: v for k, v in new.items() if v is not None}
        self._touch()
        return m

    def set_body(self, mid: str, points: np.ndarray, traits: list[str] | None = None) -> None:
        """Take a founder's shape (all of it, or only the named shape/proportions/height traits) from a body mesh."""
        m = self.members[mid]
        if not m.founder:
            raise ValueError(f"{mid!r} has parents; override its traits instead")
        pts = np.asarray(points, np.float64)
        if m.modifiers:
            n, h = self.species.normalise(pts)
            pts, _ = self.species.sliders().apply(n * (h / self.species.base_height), h, m.modifiers, inverse=True)
        dec = self.species.decompose(pts)
        names = traits or [*self.species.shape_traits(), "proportions", "height"]
        for tname in names:
            kind = self.species.traits[tname].kind
            if kind == "shape":
                self.values[f"{mid}/{tname}"] = dec["detail"]
            elif kind == "proportions":
                self.values[f"{mid}/{tname}"] = dec["proportions"]
            elif kind == "height":
                self.values[f"{mid}/{tname}"] = dec["height"]
            else:
                raise ValueError(f"{tname!r} is not a body trait")
        self._touch()

    def add_child(
        self,
        mid: str,
        parents: list[str],
        name: str = "",
        weights: list[float] | None = None,
        resemblance: float = 0.5,
        variation: float = 0.35,
        seed: int = 0,
    ) -> Member:
        self._check_new(mid)
        if not parents:
            raise ValueError("a child needs at least one parent")
        for p in parents:
            if p not in self.members:
                raise ValueError(f"unknown parent {p!r}")
        w = list(weights) if weights else [1.0] * len(parents)
        if len(w) != len(parents):
            raise ValueError("one weight per parent")
        m = Member(
            mid, name or mid, list(parents), [float(x) for x in w], float(resemblance), float(variation), int(seed)
        )
        self.members[mid] = m
        self._touch()
        return m

    def set_member(self, mid: str, **kw) -> Member:
        """Change resemblance, weights, variation, seed or name."""
        m = self.members[mid]
        for k, v in kw.items():
            if k not in ("resemblance", "weights", "variation", "seed", "name"):
                raise ValueError(f"cannot set {k!r}")
            if k == "weights" and len(v) != len(m.parents):
                raise ValueError("one weight per parent")
            setattr(m, k, v)
        self._touch()
        return m

    def set_control(self, mid: str, trait: str, mode: str, parent: str = "", value=None) -> None:
        """inherit / pin (to ``parent``) / freeze (at its current value) / override (to ``value``)."""
        m = self.members[mid]
        if trait not in self.species.traits:
            raise ValueError(f"unknown trait {trait!r}")
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if m.founder and mode in ("pin", "freeze"):
            raise ValueError("founders own their traits; set the value instead")
        key = f"{mid}/{trait}"
        if mode == "inherit":
            m.controls.pop(trait, None)
            if not m.founder:
                self.values.pop(key, None)
        elif mode == "pin":
            if parent not in m.parents:
                raise ValueError(f"{parent!r} is not a parent of {mid!r}")
            m.controls[trait] = {"mode": "pin", "parent": parent}
            self.values.pop(key, None)
        elif mode == "freeze":
            self.values[key] = np.array(self.resolve()[mid]["values"][trait])
            m.controls[trait] = {"mode": "freeze"}
        else:
            if value is None:
                raise ValueError("override needs a value")
            self.values[key] = self._encode(trait, value)
            if not m.founder:
                m.controls[trait] = {"mode": "override"}
        self._touch()

    def set_value(self, mid: str, trait: str, value) -> list[dict]:
        """Change a founder's trait (or an overridden one) and return the relatives that changed with it."""
        before = self.resolve()
        self.set_control(mid, trait, "override", value=value)
        return self.changes(before)

    def set_signature(self, trait: str, source: str = "") -> None:
        """Make ``trait`` of ``source`` shared by all its descendants (empty source clears it)."""
        if trait not in self.species.traits:
            raise ValueError(f"unknown trait {trait!r}")
        if source:
            if source not in self.members:
                raise ValueError(f"unknown member {source!r}")
            self.signature[trait] = source
        else:
            self.signature.pop(trait, None)
        self._touch()

    # ------------------------------------------------------------------ resolving
    def order(self) -> list[str]:
        out, state = [], {}

        def visit(mid, path=()):
            if state.get(mid) == 2:
                return
            if state.get(mid) == 1:
                raise ValueError(f"family has a loop through {mid!r}")
            state[mid] = 1
            for p in self.members[mid].parents:
                visit(p)
            state[mid] = 2
            out.append(mid)

        for mid in self.members:
            visit(mid)
        return out

    def ancestors(self, mid: str) -> set[str]:
        seen, stack = set(), list(self.members[mid].parents)
        while stack:
            p = stack.pop()
            if p not in seen:
                seen.add(p)
                stack.extend(self.members[p].parents)
        return seen

    def resolve(self) -> dict[str, dict]:
        """Every member's trait values and where each came from (cached until the family changes)."""
        if self._cache is not None:
            return self._cache
        sp = self.species
        det_modes, prop_modes = sp.population()
        out: dict[str, dict] = {}
        for mid in self.order():
            m = self.members[mid]
            anc = self.ancestors(mid)
            vals, status = {}, {}
            for tname, t in sp.traits.items():
                key = f"{mid}/{tname}"
                ctrl = m.controls.get(tname, {})
                mode = ctrl.get("mode")
                sig = self.signature.get(tname)
                if m.founder:
                    vals[tname] = self.values[key]
                    status[tname] = {"source": "override" if mode == "override" else "own"}
                elif mode in ("override", "freeze"):
                    vals[tname] = self.values[key]
                    status[tname] = {"source": mode}
                elif mode == "pin":
                    vals[tname] = out[ctrl["parent"]]["values"][tname]
                    status[tname] = {"source": "pin", "parent": ctrl["parent"]}
                elif sig and sig in anc:
                    vals[tname] = out[sig]["values"][tname]
                    status[tname] = {"source": "signature", "from": sig}
                else:
                    pv = [out[p]["values"][tname] for p in m.parents]
                    rng = trait_rng(m.seed, tname)
                    if t.kind in ("choice", "seed"):
                        if t.kind == "choice":

                            def mutate(r, t=t):
                                return np.array(t.options[int(r.integers(len(t.options)))])
                        else:

                            def mutate(r):
                                return np.array(int(r.integers(1, 2**31 - 1)), np.int64)

                        v, pick, mutated = inherit_discrete(
                            pv, m.weights, t.heritability, m.resemblance, m.variation, rng, mutate
                        )
                        vals[tname] = np.asarray(v)
                        status[tname] = {"source": "mutation" if mutated else "inherit", "picked": m.parents[pick]}
                        continue
                    mean = 0.0 if t.kind in ("shape", "proportions") else np.asarray(t.mean, np.float64).reshape(-1)
                    noise = _noise(t, det_modes, prop_modes, len(pv[0]))
                    v, pick = inherit_value(
                        pv, m.weights, mean, t.heritability, m.resemblance, m.variation, t.sharpness, rng, noise
                    )
                    if t.kind in ("scalar", "height", "color"):
                        v = np.asarray(t.clamp(v))
                    vals[tname] = v
                    status[tname] = {"source": "inherit", "picked": m.parents[pick]}
            out[mid] = {"values": vals, "status": status}
        self._cache = out
        return out

    def body(self, mid: str) -> np.ndarray:
        """A member's rest body mesh (package frame) built from its resolved traits."""
        v = self.resolve()[mid]["values"]
        sp = self.species
        h = float(v["height"][0])
        p = sp.compose(h, v["proportions"], {n: v[n] for n in sp.shape_traits()})
        mods = self.members[mid].modifiers
        if mods:
            p, _ = sp.sliders().apply(p, h, mods)
        return p

    def appearance(self, mid: str) -> dict:
        """A member's trait values as it looks (colours after its sliders: pallor, grey hair)."""
        v = self.resolve()[mid]["values"]
        mods = self.members[mid].modifiers
        if not mods:
            return v
        out = self.species.sliders().colours(v, mods)
        for tname in out:
            t = self.species.traits[tname]
            if t.kind == "color":
                out[tname] = np.asarray(t.clamp(out[tname]))
        return out

    def changes(self, before: dict[str, dict], tol: float = 1e-9) -> list[dict]:
        """Members and traits whose value differs between ``before`` and now."""
        after = self.resolve()
        out = []
        for mid, r in after.items():
            if mid not in before:
                continue
            diff = []
            for tname, v in r["values"].items():
                b = before[mid]["values"][tname]
                if v.dtype.kind in "U" or b.dtype.kind in "U":
                    if str(v) != str(b):
                        diff.append(tname)
                elif v.shape != b.shape or np.max(np.abs(v.astype(np.float64) - b.astype(np.float64)), initial=0) > tol:
                    diff.append(tname)
            if diff:
                out.append({"member": mid, "traits": diff})
        return out

    # ------------------------------------------------------------------ reporting
    def region_distance(self, a: np.ndarray, b: np.ndarray, region: str) -> float:
        """RMS distance (metres) between two detail fields inside one region."""
        w = self.species.masks[region]
        d2 = (((a - b) ** 2).sum(1) * w).sum() / max(w.sum(), 1e-12)
        return float(np.sqrt(d2))

    def likeness(self, mid: str) -> dict[str, dict]:
        """For each shape region of a child: distance to each parent (mm) and the closer parent."""
        m = self.members[mid]
        res = self.resolve()
        out = {}
        for r in self.species.shape_traits():
            c = res[mid]["values"][r]
            d = {p: round(1000 * self.region_distance(c, res[p]["values"][r], r), 3) for p in m.parents}
            out[r] = {"mm": d, "closest": min(d, key=d.get) if d else None}
        return out

    def summary(self, mid: str) -> dict:
        """JSON-friendly view of one member: controls, small trait values and where every trait came from."""
        m = self.members[mid]
        r = self.resolve()[mid]
        small = {}
        for tname, v in self.appearance(mid).items():
            kind = self.species.traits[tname].kind
            if kind in ("scalar", "height"):
                small[tname] = round(float(v[0]), 4)
            elif kind == "color":
                small[tname] = [round(float(x), 3) for x in v]
            elif kind == "choice":
                small[tname] = str(v)
            elif kind == "seed":
                small[tname] = int(v)
        return {
            **m.to_json(),
            "founder": m.founder,
            "values": small,
            "status": r["status"],
            "height_m": round(height_of(self.body(mid)), 4),
            "adult_height_m": round(float(r["values"]["height"][0]), 4),
        }

    def to_json(self) -> dict:
        return {
            "name": self.name,
            "species": self.species.to_json(),
            "signature": self.signature,
            "order": self.order(),
            "members": [self.summary(mid) for mid in self.order()],
        }

    def weights_of(self, mid: str) -> list[float]:
        m = self.members[mid]
        return normalise_weights(m.weights).tolist() if m.parents else []

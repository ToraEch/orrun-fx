# SPDX-License-Identifier: GPL-3.0-or-later
"""The acoustic scene: triangles tagged with acoustic materials, plus sound sources and listeners.

Scenes come from a Blender export (``orrunfx.audio.blender``, written by a script that runs inside Blender),
from USD carrying the sim-ready physics material binding, or are built in code (``box``). Units are metres,
Z is up. Every triangle carries a free-form *label* (the part's preset, else its material or object name);
labels are resolved to acoustic materials here, so the Blender side needs no Orrun FX code.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import materials as M

MAX_TRIANGLES = 20_000_000


class SceneError(ValueError):
    pass


@dataclass
class Endpoint:
    """A sound source or a listener (a camera, a microphone, a character's mouth)."""

    name: str
    position: tuple[float, float, float]
    ahead: tuple[float, float, float] = (0.0, 1.0, 0.0)
    up: tuple[float, float, float] = (0.0, 0.0, 1.0)

    def __post_init__(self):
        for k in ("position", "ahead", "up"):
            v = np.asarray(getattr(self, k), float)
            if v.shape != (3,) or not np.all(np.isfinite(v)):
                raise SceneError(f"{self.name}: {k} must be three finite numbers")
            setattr(self, k, tuple(float(x) for x in v))
        if np.linalg.norm(self.ahead) < 1e-9 or np.linalg.norm(self.up) < 1e-9:
            raise SceneError(f"{self.name}: ahead and up must not be zero")

    def to_dict(self) -> dict:
        return {"name": self.name, "position": list(self.position), "ahead": list(self.ahead), "up": list(self.up)}


@dataclass
class AcousticScene:
    vertices: np.ndarray  # (N, 3) float64, metres, Z up
    triangles: np.ndarray  # (M, 3) int32
    labels: list[str]  # label per material slot
    label_index: np.ndarray  # (M,) int32 into labels
    sources: list[Endpoint] = field(default_factory=list)
    listeners: list[Endpoint] = field(default_factory=list)
    overrides: dict[str, str] = field(default_factory=dict)  # label -> acoustic material name
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.vertices = np.ascontiguousarray(self.vertices, dtype=np.float64).reshape(-1, 3)
        self.triangles = np.ascontiguousarray(self.triangles, dtype=np.int64).reshape(-1, 3)
        self.label_index = np.ascontiguousarray(self.label_index, dtype=np.int64).reshape(-1)
        self.labels = [str(s) for s in self.labels]
        self._check()

    # -- validation -------------------------------------------------------------------------------------------
    def _check(self) -> None:
        v, t, li = self.vertices, self.triangles, self.label_index
        if len(t) > MAX_TRIANGLES:
            raise SceneError(f"{len(t)} triangles is more than the {MAX_TRIANGLES} limit; decimate the set")
        if not np.all(np.isfinite(v)):
            raise SceneError("vertices contain NaN or infinity")
        if len(t) and (t.min() < 0 or t.max() >= len(v)):
            raise SceneError("a triangle points at a vertex that does not exist")
        if len(li) != len(t):
            raise SceneError(f"{len(t)} triangles but {len(li)} material labels")
        if len(li) and (li.min() < 0 or li.max() >= len(self.labels)):
            raise SceneError("a triangle points at a material label that does not exist")
        names = [e.name for e in self.sources + self.listeners]
        if len(set(names)) != len(names):
            raise SceneError("source and listener names must be unique")

    def clean(self) -> dict:
        """Drop degenerate triangles (zero area or repeated vertices). Returns what was removed."""
        t = self.triangles
        if not len(t):
            return {"degenerate": 0}
        a = self.areas()
        repeated = (t[:, 0] == t[:, 1]) | (t[:, 1] == t[:, 2]) | (t[:, 0] == t[:, 2])
        bad = repeated | (a <= 1e-12)
        self.triangles, self.label_index = t[~bad], self.label_index[~bad]
        return {"degenerate": int(bad.sum())}

    # -- materials --------------------------------------------------------------------------------------------
    def resolve(self) -> tuple[list[M.AcousticMaterial], list[dict]]:
        """Acoustic material per label, and a report of how each label was matched."""
        mats, report = [], []
        for lab in self.labels:
            if lab in self.overrides:
                m, how = M.get(self.overrides[lab]), "override"
            else:
                m, exact = M.guess(lab)
                how = "matched" if exact else "fallback"
            mats.append(m)
            report.append({"label": lab, "material": m.name, "how": how})
        return mats, report

    # -- measures ---------------------------------------------------------------------------------------------
    def areas(self) -> np.ndarray:
        p = self.vertices[self.triangles]
        return 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)

    def area_by_label(self) -> np.ndarray:
        return np.bincount(self.label_index, weights=self.areas(), minlength=len(self.labels))

    def volume(self) -> float:
        """Enclosed volume by the divergence theorem (meaningful only for a closed mesh)."""
        p = self.vertices[self.triangles]
        return float(abs(np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum()) / 6.0)

    def open_edges(self) -> int:
        """Edges used by only one triangle, after welding vertices closer than 0.1 mm."""
        if not len(self.triangles):
            return 0
        key = np.round(self.vertices / 1e-4).astype(np.int64)
        _, weld = np.unique(key, axis=0, return_inverse=True)
        t = weld.reshape(-1)[self.triangles]
        e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
        e = e[e[:, 0] != e[:, 1]]
        _, counts = np.unique(e, axis=0, return_counts=True)
        return int((counts == 1).sum())

    def bounds(self) -> tuple[list[float], list[float]]:
        if not len(self.vertices):
            return [0.0] * 3, [0.0] * 3
        return self.vertices.min(0).tolist(), self.vertices.max(0).tolist()

    def endpoint(self, name: str) -> Endpoint:
        for e in self.sources + self.listeners:
            if e.name == name:
                return e
        raise SceneError(f"no source or listener named {name!r}; have "
                         f"{[e.name for e in self.sources]} and {[e.name for e in self.listeners]}")

    def summary(self) -> dict:
        lo, hi = self.bounds()
        mats, report = self.resolve()
        area = self.area_by_label()
        for r, a in zip(report, area, strict=True):
            r["area_m2"] = round(float(a), 3)
        return {"triangles": int(len(self.triangles)), "vertices": int(len(self.vertices)), "bounds": [lo, hi],
                "closed": self.open_edges() == 0, "volume_m3": round(self.volume(), 3),
                "surface_m2": round(float(area.sum()), 3), "materials": report,
                "sources": [e.to_dict() for e in self.sources], "listeners": [e.to_dict() for e in self.listeners]}

    # -- building ---------------------------------------------------------------------------------------------
    def add_mesh(self, vertices, triangles, label: str) -> None:
        v = np.asarray(vertices, float).reshape(-1, 3)
        t = np.asarray(triangles, np.int64).reshape(-1, 3) + len(self.vertices)
        if label not in self.labels:
            self.labels.append(label)
        li = np.full(len(t), self.labels.index(label), np.int64)
        self.vertices = np.concatenate([self.vertices, v])
        self.triangles = np.concatenate([self.triangles, t])
        self.label_index = np.concatenate([self.label_index, li])
        self._check()

    @classmethod
    def empty(cls) -> AcousticScene:
        return cls(np.zeros((0, 3)), np.zeros((0, 3), np.int64), [], np.zeros(0, np.int64))

    @classmethod
    def box(cls, lo, hi, material: str | dict = "concrete") -> AcousticScene:
        """A closed shoebox room. ``material`` is one label, or a dict with keys floor, ceiling, walls (or
        -x, +x, -y, +y) naming each face's label."""
        s = cls.empty()
        s.add_box(lo, hi, material)
        return s

    def add_box(self, lo, hi, material: str | dict = "concrete") -> None:
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        if np.any(hi <= lo):
            raise SceneError(f"box hi {hi.tolist()} must be above lo {lo.tolist()}")
        x0, y0, z0 = lo
        x1, y1, z1 = hi
        faces = {  # four corners each, wound so normals point into the room
            "floor": [(x0, y0, z0), (x0, y1, z0), (x1, y1, z0), (x1, y0, z0)],
            "ceiling": [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)],
            "-x": [(x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)],
            "+x": [(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)],
            "-y": [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)],
            "+y": [(x0, y1, z0), (x0, y1, z1), (x1, y1, z1), (x1, y1, z0)],
        }
        for face, quad in faces.items():
            if isinstance(material, dict):
                lab = material.get(face) or material.get("walls" if face[1:] in "xy" else face) or "generic"
            else:
                lab = material
            self.add_mesh(quad, [(0, 2, 1), (0, 3, 2)], lab)

    # -- files ------------------------------------------------------------------------------------------------
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        doc = {"labels": self.labels, "sources": [e.to_dict() for e in self.sources],
               "listeners": [e.to_dict() for e in self.listeners], "overrides": self.overrides, "meta": self.meta}
        np.savez_compressed(path, vertices=self.vertices.astype(np.float64), triangles=self.triangles.astype(np.int32),
                            label_index=self.label_index.astype(np.int32), doc=np.array(json.dumps(doc)))
        return path

    @classmethod
    def load(cls, path: str | Path) -> AcousticScene:
        path = Path(path)
        if path.suffix.lower() in (".usd", ".usda", ".usdc", ".usdz"):
            from .usd import load_usd

            return load_usd(path)
        try:
            with np.load(path, allow_pickle=False) as z:
                doc = json.loads(str(z["doc"]))
                return cls(z["vertices"], z["triangles"], doc["labels"], z["label_index"],
                           [Endpoint(**e) for e in doc.get("sources", [])],
                           [Endpoint(**e) for e in doc.get("listeners", [])],
                           dict(doc.get("overrides", {})), dict(doc.get("meta", {})))
        except (KeyError, ValueError, OSError, TypeError) as e:
            if isinstance(e, SceneError):
                raise
            raise SceneError(f"{path.name} is not an acoustic scene file: {e}") from None

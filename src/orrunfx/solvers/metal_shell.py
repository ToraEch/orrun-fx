# SPDX-License-Identifier: GPL-3.0-or-later
"""The "metal" solver: thin metal sheets that dent, fold and tear out of their welds (docs/DESTRUCTION.md, D4).

It wraps :class:`orrunfx.destruction.crumple.CrumpleSheets` (an XPBD shell with plastic hinges) as a solver
adapter. Rigid bodies hit the sheets through the coupler: the sheets take the rigid solver's boxes as
colliders and push the reaction back next sync step (lagged two-way), so a ram dents a plate and is slowed by
it. Thin plates need small steps, so the solver runs 192 substeps a frame (a multiple of every other solver's).
"""

from __future__ import annotations

import math

import numpy as np
import warp as wp

from ..coupling.interfaces import BoxColliders, ForceBatch, box_planes
from ..destruction.crumple import SHEETS, CrumpleSheets, plate_mesh, sheet_material
from ..scene.scene import MetalSheet, Scene

SUBSTEPS = 192
ITERATIONS = 16
EDGES = ("left", "right", "top", "bottom")
MAX_VERTICES = 40_000


def welded_edges(spec: str) -> set[str]:
    if spec is not None and not isinstance(spec, str):
        raise ValueError(f"welded must be text (all, none or {', '.join(EDGES)}), got {spec!r}")
    s = (spec or "none").replace(" ", "").lower()
    if s in ("", "none"):
        return set()
    if s == "all":
        return set(EDGES)
    out = set(s.split(","))
    bad = out - set(EDGES)
    if bad:
        raise ValueError(f"welded: unknown edge(s) {sorted(bad)}; use all, none or {', '.join(EDGES)}")
    return out


def check_sheet(m: MetalSheet) -> None:
    if m.material not in SHEETS:
        raise ValueError(f"metal sheet {m.name!r}: material must be one of {sorted(SHEETS)}")
    w, h = m.size
    if not (w > 0 and h > 0):
        raise ValueError(f"metal sheet {m.name!r}: size must be positive")
    if not 1e-4 <= m.thickness <= 0.05:
        raise ValueError(f"metal sheet {m.name!r}: thickness must be 0.1 mm to 5 cm")
    if not 0.005 <= m.resolution <= max(w, h):
        raise ValueError(f"metal sheet {m.name!r}: resolution must be 5 mm to the sheet's size")
    n = (math.ceil(w / m.resolution) + 1) * (math.ceil(h / m.resolution) + 1)
    if n > MAX_VERTICES:
        raise ValueError(f"metal sheet {m.name!r} would have {n:,} vertices; the limit is {MAX_VERTICES:,}"
                         " (raise resolution)")
    if m.weld_strength < 0:
        raise ValueError(f"metal sheet {m.name!r}: weld_strength can't be negative")
    welded_edges(m.welded)


def _rotation(deg) -> np.ndarray:
    """Matrix for XYZ Euler angles in degrees (X applied first), as the other objects use."""
    rx, ry, rz = (math.radians(a) for a in deg)
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    X = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Z @ Y @ X


def sheet_mesh(m: MetalSheet) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """World vertices, triangles and welded vertex ids. A welded edge clamps its two outer rows of vertices:
    one row alone only pins the edge and it bends like a hinge there."""
    w, h = m.size
    v, f = plate_mesh(w, h, m.resolution)
    edges = welded_edges(m.welded)
    nx = max(2, int(math.ceil(w / m.resolution)))
    ny = max(2, int(math.ceil(h / m.resolution)))
    band = 1.01 * max(w / nx, h / ny)
    mask = np.zeros(len(v), bool)
    if "left" in edges:
        mask |= v[:, 0] <= -w / 2 + band
    if "right" in edges:
        mask |= v[:, 0] >= w / 2 - band
    if "bottom" in edges:
        mask |= v[:, 1] <= -h / 2 + band
    if "top" in edges:
        mask |= v[:, 1] >= h / 2 - band
    world = v @ _rotation(m.rotation).T + np.asarray(m.position, float)
    return world, f, np.nonzero(mask)[0]


class MetalSheetSolver:
    def __init__(self, name: str = "metal", substeps: int = SUBSTEPS, iterations: int = ITERATIONS):
        self.name = name
        self.substeps = substeps
        self.iterations = iterations
        self.sheets: list[MetalSheet] = []
        self._sources: dict[str, BoxColliders] = {}
        self._order: list[str] = []
        self._read_at = -1

    def build(self, scene: Scene, device: str) -> None:
        from ..destruction.build import floor_height

        self.device = device
        self.sheets = [m for m in scene.metal_sheets if m.solver == self.name]
        specs = []
        for m in self.sheets:
            check_sheet(m)
            v, f, welds = sheet_mesh(m)
            specs.append({"name": m.name, "vertices": v, "faces": f, "thickness": m.thickness,
                          "material": sheet_material(m.material), "welds": welds, "weld_strength": m.weld_strength,
                          "weld_spacing": m.resolution, "velocity": m.velocity})
        self.core = CrumpleSheets(specs, device, floor_height(scene), scene.settings.gravity,
                                  iterations=self.iterations)
        self.frame_dt = 1.0 / scene.settings.fps

    def reset(self) -> None:
        self.core.reset()
        self._sources.clear()
        self._order.clear()
        self._read_at = -1

    def step(self, dt: float) -> None:
        self.core.step(dt)

    def graph_safe(self) -> bool:
        return False  # colour lists and weld bookkeeping live on the host

    # -- coupling -------------------------------------------------------------------------------------
    def set_colliders(self, source: str, colliders: BoxColliders) -> None:
        """Boxes from every source are pushed together; reactions are split back per source."""
        if source not in self._order:
            self._order.append(source)
        self._sources[source] = colliders
        cols = [self._sources[s] for s in self._order]
        if len(cols) == 1:
            self.core.set_boxes(cols[0])
            return
        dev = self.device
        cat = lambda key, dtype: wp.array(  # noqa: E731
            np.concatenate([getattr(c, key).numpy() for c in cols]), dtype=dtype, device=dev)
        n = sum(c.count for c in cols)
        planes, ranges, start = [], [], 0
        for c in cols:  # every source's shapes as planes: real ones where given, else its boxes
            if c.planes is not None:
                pl, pr = c.planes.numpy(), c.plane_range.numpy().copy()
            else:
                half = c.half_extents.numpy()
                pl = np.asarray([q for h in half for q in box_planes(h)], np.float32)
                pr = np.array([(6 * k, 6) for k in range(len(half))], np.int32)
            pr[:, 0] += start
            start += len(pl)
            planes.append(pl)
            ranges.append(pr)
        self.core.set_boxes(BoxColliders(n, cat("transform", wp.transform), cat("half_extents", wp.vec3),
                                         cat("velocity", wp.spatial_vector), wp.zeros(n, dtype=wp.int32, device=dev),
                                         planes=wp.array(np.concatenate(planes), dtype=wp.vec4, device=dev),
                                         plane_range=wp.array(np.concatenate(ranges), dtype=wp.vec2i, device=dev)))

    def reaction_forces(self, source: str) -> ForceBatch | None:
        cols = self._sources.get(source)
        if cols is None:
            return None
        if self._read_at != self.core.step_count:  # one reading per sync step, shared by all sources
            self._f, self._t = self.core.reaction()
            self._read_at = self.core.step_count
        f, t = getattr(self, "_f", None), getattr(self, "_t", None)
        if f is None:
            return None
        start = 0
        for s in self._order:
            if s == source:
                break
            start += self._sources[s].count
        fs = np.zeros((cols.count, 3), np.float32)
        ts = np.zeros((cols.count, 3), np.float32)
        got = f[start:start + cols.count]
        fs[: len(got)], ts[: len(got)] = got, t[start:start + len(got)]
        # indexed like the colliders, which is the source's body index (as the fluid's reactions are)
        return ForceBatch(wp.array(fs, dtype=wp.vec3, device=self.device), wp.array(ts, dtype=wp.vec3, device=self.device))

    # -- read-out -------------------------------------------------------------------------------------
    def positions(self, name: str | None = None) -> np.ndarray:
        return self.core.positions(name)

    def triangles(self, name: str) -> np.ndarray:
        return self.core.triangles(name)

    def stats(self) -> dict:
        return {"sheets": {m.name: self.core.dent(m.name) for m in self.sheets},
                "welds_broken": self.core.welds_broken()}

    def state_arrays(self) -> list:
        return [self.core.x, self.core.v] if self.core.count else []

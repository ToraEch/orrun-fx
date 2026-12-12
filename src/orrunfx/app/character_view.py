# SPDX-License-Identifier: GPL-3.0-or-later
"""What the viewports draw for characters: the posed mesh and the posed surfels of each one.

Gathered on the worker thread into each frame's snapshot, so the viewports only draw arrays.
Two sources, the same shape for both:

- a **character** object (``scene.characters``, the shared character core): its solver gives the
  skin (``skin`` / ``skin_faces``) and the surfels (``surfels``) at the current frame;
- a **character package** imported as a body (``mesh_collider`` with a USD ``source``): its collision
  mesh, posed with UsdSkel at the nearest authored time code. It has no surfels.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

# Each entry: {"mesh": {"points": (P,3) f4, "triangles": (T,3) i4} | None,
#              "surfels": {"centres", "normals", "radii", "albedo"} | None, "source": "core" | "package"}


def triangulate_faces(counts, indices) -> np.ndarray:
    """Fan-triangulate polygons given as face vertex counts and a flat index list."""
    counts = np.asarray(counts, int)
    indices = np.asarray(indices, int)
    tris = []
    start = 0
    for n in counts:
        f = indices[start:start + n]
        tris.extend((f[0], f[k], f[k + 1]) for k in range(1, n - 1))
        start += n
    return np.asarray(tris, np.int32).reshape(-1, 3)


def vertex_normals(points: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals."""
    p = np.asarray(points, np.float64)
    t = np.asarray(tris, int)
    fn = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    n = np.zeros_like(p)
    for k in range(3):
        np.add.at(n, t[:, k], fn)
    length = np.linalg.norm(n, axis=1, keepdims=True)
    return (n / np.maximum(length, 1e-12)).astype(np.float32)


@lru_cache(maxsize=8)
def _package_body(source: str, prim: str, start: float | None):
    from ..scene.usd_character import read_body

    return read_body(source, prim, start)


def gather(engine) -> dict[str, dict]:
    """Posed character geometry at the engine's current time. Never raises: a character that cannot be
    read is left out (its import already told the user why)."""
    scene = engine.scene
    sim = engine.sim
    t = float(sim.time) if sim is not None else 0.0
    out: dict[str, dict] = {}
    solver = sim.solvers.get("character") if sim is not None else None
    for c in getattr(scene, "characters", []) or []:
        entry = {"mesh": None, "surfels": None, "source": "core"}
        if solver is not None:
            try:
                pts, _ = solver.skin(c.name)
                faces = solver.skin_faces(c.name)
                if faces is not None:
                    entry["mesh"] = {"points": np.asarray(pts, np.float32),
                                     "triangles": triangulate_faces(*faces)}  # fmt: skip
            except Exception:  # noqa: BLE001 - a character that fails to pose draws nothing
                pass
            try:
                s = solver.surfels(c.name) if hasattr(solver, "surfels") else None
                if s is not None:
                    entry["surfels"] = {k: np.asarray(s[k], np.float32) for k in ("centres", "normals", "radii", "albedo")}
            except Exception:  # noqa: BLE001
                pass
        out[c.name] = entry
    for m in scene.mesh_colliders:
        if not m.source:
            continue
        try:
            body = _package_body(m.source, m.prim, m.start)
        except Exception:  # noqa: BLE001
            continue
        k = int(np.clip(np.searchsorted(body.times, max(0.0, t - m.hold), side="right") - 1, 0, len(body.times) - 1))
        pts = (body.frames[k] + np.asarray(m.position, float)).astype(np.float32)
        out[m.name] = {"mesh": {"points": pts, "triangles": np.asarray(body.triangles, np.int32)}, "surfels": None,
                       "source": "package"}  # fmt: skip
    return out


def bounds(characters: dict[str, dict]) -> tuple[np.ndarray, np.ndarray] | None:
    pts = [c["mesh"]["points"] for c in characters.values() if c.get("mesh")]
    pts += [c["surfels"]["centres"] for c in characters.values() if c.get("surfels")]
    pts = [p for p in pts if len(p)]
    if not pts:
        return None
    allp = np.concatenate(pts)
    return allp.min(0), allp.max(0)


def shows(mode: str) -> tuple[tuple[str, ...], ...]:
    """The views a show mode splits the viewport into, each a tuple of what it draws."""
    return {"mesh": (("mesh",),), "surfels": (("surfels",),), "compare": (("mesh",), ("surfels",))}[mode]

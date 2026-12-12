# SPDX-License-Identifier: GPL-3.0-or-later
"""Turns a scene's Breakable objects into rigid pieces and glue bonds for the rigid solver."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..scene.scene import Breakable
from . import fracture as F
from .glue import Bond, KIND_GLUE
from .materials import StructuralMaterial, structural

SHAPES = ("box", "mesh")


def _rotation(deg) -> np.ndarray:
    rx, ry, rz = np.radians(np.asarray(deg, dtype=float))
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    mx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    my = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    mz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return mz @ my @ mx  # XYZ Euler: x first


def local_mesh(br: Breakable) -> tuple[np.ndarray, np.ndarray]:
    """The solid in its own coordinates (metres)."""
    if br.shape == "box":
        return F.box_mesh(br.half_extents)
    if br.shape != "mesh":
        raise ValueError(f"breakable {br.name!r}: shape must be one of {SHAPES}")
    from ..cloth.hardware import closed_surface, read_mesh

    if br.source:
        v, f = read_mesh(br.source, br.prim)
    else:
        v, f = np.asarray(br.points, dtype=float), np.asarray(br.triangles, dtype=np.int64)
    if len(v) < 4 or len(f) < 4:
        raise ValueError(f"breakable {br.name!r}: a mesh needs a closed surface (points and triangles)")
    v, f = closed_surface(np.asarray(v, dtype=float) * br.scale, f, br.name)
    return np.asarray(v, dtype=float), np.asarray(f, dtype=np.int64)


def world_mesh(br: Breakable) -> tuple[np.ndarray, np.ndarray]:
    v, f = local_mesh(br)
    return v @ _rotation(br.rotation).T + np.asarray(br.position, dtype=float), f


def material_of(br: Breakable) -> StructuralMaterial:
    m = structural(br.material)
    return structural(br.material, density=br.density) if br.density else m


def settings_of(br: Breakable) -> F.FractureSettings:
    return F.FractureSettings(pieces=int(br.pieces), style=br.style, seed=int(br.seed),
                              impact=None if br.impact is None else tuple(float(x) for x in br.impact),
                              impact_focus=float(br.impact_focus),
                              grain=None if br.grain is None else tuple(float(x) for x in br.grain),
                              detail=float(br.detail))


def check(br: Breakable) -> None:
    """Refuse a breakable that cannot be built, with the reason (before any simulation starts)."""
    material_of(br)
    if br.style not in F.STYLES:
        raise ValueError(f"breakable {br.name!r}: style must be one of {list(F.STYLES)}")
    if br.shape not in SHAPES:
        raise ValueError(f"breakable {br.name!r}: shape must be one of {list(SHAPES)}")
    if not 1 <= int(br.pieces) <= 5000:
        raise ValueError(f"breakable {br.name!r}: pieces must be from 1 to 5000")
    if br.shape == "box" and min(br.half_extents) <= 0:
        raise ValueError(f"breakable {br.name!r}: half_extents must be positive")
    if br.strength <= 0:
        raise ValueError(f"breakable {br.name!r}: strength must be positive")
    if not 0 <= br.detail <= 0.5:
        raise ValueError(f"breakable {br.name!r}: detail must be from 0 to 0.5")
    if br.shape == "mesh":
        local_mesh(br)


def break_up(br: Breakable) -> F.Fracture:
    v, f = world_mesh(br)
    return F.fracture_cached(v, f, material_of(br).style, settings_of(br))


@dataclass
class BuiltBreakable:
    name: str
    first_body: int
    fracture: F.Fracture
    material: StructuralMaterial
    bonds: range  # indices into the solver's bond list


def bonds_for(br: Breakable, fr: F.Fracture, first_body: int, floor_z: float | None) -> list[Bond]:
    """Glue between touching pieces, and between the ground and the pieces resting on it."""
    if not br.glue:
        return []
    m = material_of(br)
    k = float(br.strength)
    out = []
    size = (fr.volume / max(len(fr.pieces), 1)) ** (1 / 3)  # bond length: about a piece across
    for fc in fr.facets:
        a = fc.area
        out.append(Bond(first_body + fc.a, first_body + fc.b, fc.centre, fc.normal,
                        tension=m.tensile * a * k, compression=m.compressive * a * k, shear=m.shear * a * k,
                        torque=m.tensile * a ** 1.5 / 6.0 * k, kind=KIND_GLUE, group=br.name,
                        material_stiffness=m.youngs * a / size, area=a))
    if br.anchored and floor_z is not None:
        tol = 1e-3 + 1e-4 * fr.volume ** (1 / 3)
        for p in fr.pieces:
            v = p.vertices + p.centre
            f = p.faces
            nrm = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
            area2 = np.linalg.norm(nrm, axis=1)
            down = (nrm[:, 2] < -0.99 * area2) & (np.abs(v[f].mean(axis=1)[:, 2] - floor_z) < tol)
            if not down.any():
                continue
            a = float(0.5 * area2[down].sum())
            cen = (v[f[down]].mean(axis=1) * (0.5 * area2[down])[:, None]).sum(axis=0) / max(a, 1e-30)
            out.append(Bond(first_body + p.index, -1, cen, np.array([0.0, 0.0, -1.0]),
                            tension=m.tensile * a * k, compression=m.compressive * a * k, shear=m.shear * a * k,
                            torque=m.tensile * a ** 1.5 / 6.0 * k, kind=KIND_GLUE, group=br.name,
                            material_stiffness=m.youngs * a / (0.5 * size), area=a))
    return out


def floor_height(scene) -> float:
    return float(scene.tank.lo[2]) if scene.tank is not None else 0.0

# SPDX-License-Identifier: GPL-3.0-or-later
"""Read a sim-ready model (docs/SIM_READY_MODELING.md) from USD: its solid parts become breakables and its
UsdPhysics joints become joints, with their standard ``physics:breakForce`` / ``physics:breakTorque``.

* A part is a ``Mesh`` with ``PhysicsCollisionAPI`` (or, in a file with no physics schemas at all, every
  closed mesh). It moves if it or an ancestor has ``PhysicsRigidBodyAPI``; a part that does not move is
  held to the world by an unbreakable fixed joint.
* Its material is the ``orrun:preset`` of the material bound with the ``physics`` purpose (or the part's own
  ``orrun:preset``), when that names a structural material; ``physics:density`` there overrides the density.
  ``orrun:pieces`` on the part pre-fractures it (default 1: it stays whole until D-later dynamic fracture).
* Ductile parts (``orrun:behaviour`` ductile, or ``orrun:form`` shell) are reported and skipped: thin metal
  goes to the crumple solver (phase D4).
* Joints: ``PhysicsFixedJoint`` (``orrun:jointKind`` weld, bolt, nail, glue or fixed; ``orrun:fastenerCount``,
  ``orrun:fastenerSpacing``, ``orrun:breakForcePerMetre``), ``PhysicsRevoluteJoint`` (hinge),
  ``PhysicsPrismaticJoint`` (slider), ``PhysicsSphericalJoint`` (ball). ``physics:body0``/``body1`` name the
  parts (a missing body is the world); the joint sits at ``physics:localPos0`` in body0's frame.

Y-up stages are turned Z-up and ``metersPerUnit`` is applied, as everywhere else in Orrun FX.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..scene.scene import Breakable, Joint
from .materials import STRUCTURAL

KIND_OF_TYPE = {"PhysicsFixedJoint": "fixed", "PhysicsRevoluteJoint": "hinge", "PhysicsPrismaticJoint": "slider",
                "PhysicsSphericalJoint": "ball"}
SEAM_KINDS = ("weld", "bolt", "nail", "glue")


@dataclass
class SimReadyModel:
    breakables: list[Breakable] = field(default_factory=list)
    joints: list[Joint] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)  # parts left out, with the reason
    notes: list[str] = field(default_factory=list)


def _attr(prim, *names):
    for n in names:
        a = prim.GetAttribute(n)
        if a and a.HasAuthoredValue():
            v = a.Get()
            if v not in (None, ""):
                return v
    return None


def _safe(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_]+", "_", name).strip("_") or "part"
    return s if s[0].isalpha() else f"p_{s}"


def load_sim_ready(path: str | Path, prefix: str = "", default_material: str = "concrete",
                   pieces: int = 1) -> SimReadyModel:
    try:
        from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade
    except ImportError as e:  # pragma: no cover - usd-core ships with the app
        raise ValueError("reading USD needs usd-core") from e
    if not str(path) or not Path(path).is_file():
        raise ValueError(f"no USD file at {str(path)!r}")
    try:
        stage = Usd.Stage.Open(str(path))
    except Exception as e:  # noqa: BLE001 - pxr raises Tf.ErrorException for files it cannot read
        raise ValueError(f"cannot open {path}: {str(e).strip().splitlines()[-1]}") from None
    if stage is None:
        raise ValueError(f"cannot open {path}")
    mpu = UsdGeom.GetStageMetersPerUnit(stage) or 1.0
    y_up = UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.y

    def fix(p):
        p = np.asarray(p, float) * mpu
        return np.stack([p[..., 0], -p[..., 2], p[..., 1]], -1) if y_up else p

    def fix_dir(d):
        d = np.asarray(d, float)
        return np.array([d[0], -d[2], d[1]]) if y_up else d

    cache = UsdGeom.XformCache()
    meshes = [p for p in stage.Traverse() if p.IsActive() and p.IsA(UsdGeom.Mesh)]
    any_physics = any(p.HasAPI(UsdPhysics.CollisionAPI) for p in meshes)
    model = SimReadyModel()
    names: dict[str, str] = {}  # prim path (part or its rigid body) -> part name
    used: set[str] = set()

    def moving(prim) -> tuple[bool, object]:
        p = prim
        while p and p.GetPath() != p.GetPath().absoluteRootPath:
            if p.HasAPI(UsdPhysics.RigidBodyAPI):
                en = p.GetAttribute("physics:rigidBodyEnabled")
                return (not en or en.Get() is not False), p
            p = p.GetParent()
        return False, None

    for prim in meshes:
        if any_physics and not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        label = str(prim.GetPath())
        phys, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
        mprim = phys.GetPrim() if phys else None
        behaviour = _attr(prim, "orrun:behaviour") or (mprim and _attr(mprim, "orrun:behaviour"))
        form = _attr(prim, "orrun:form")
        if behaviour == "ductile" or form == "shell":
            model.skipped.append(f"{label}: thin or ductile metal (crumple solver, phase D4)")
            continue
        preset = _attr(prim, "orrun:preset") or (mprim and _attr(mprim, "orrun:preset"))
        material = str(preset) if preset in STRUCTURAL else default_material
        if preset and preset not in STRUCTURAL:
            model.notes.append(f"{label}: preset {preset!r} is not a structural material; using {material}")
        density = (mprim and _attr(mprim, "physics:density")) or _attr(prim, "physics:density") or 0.0
        mesh = UsdGeom.Mesh(prim)
        pts = mesh.GetPointsAttr().Get()
        counts = mesh.GetFaceVertexCountsAttr().Get()
        idx = mesh.GetFaceVertexIndicesAttr().Get()
        if not pts or not counts or idx is None:
            model.skipped.append(f"{label}: no points or faces")
            continue
        m = np.array(cache.GetLocalToWorldTransform(prim), float)  # row vectors: p @ M
        world = fix(np.asarray(pts, float) @ m[:3, :3] + m[3, :3])
        tris = []
        start = 0
        for c in counts:
            f = list(idx[start:start + c])
            start += c
            tris += [(f[0], f[k], f[k + 1]) for k in range(1, c - 1)]
        from ..cloth.hardware import closed_surface

        try:
            v, f = closed_surface(world, np.asarray(tris, np.int64), label)
        except ValueError as e:
            model.skipped.append(f"{label}: {e}")
            continue
        name = prefix + _safe(prim.GetName())
        while name in used:
            name += "_1"
        used.add(name)
        centre = v.mean(axis=0)
        n_pieces = int(_attr(prim, "orrun:pieces") or pieces)
        moves, body = moving(prim)
        model.breakables.append(Breakable(
            name, position=tuple(float(x) for x in centre), half_extents=tuple(float(x) for x in 0.5 * np.ptp(v, axis=0)),
            material=material, shape="mesh", points=tuple(tuple(float(c) for c in p) for p in v - centre),
            triangles=tuple(tuple(int(i) for i in t) for t in f), density=float(density), pieces=max(1, n_pieces),
            anchored=False))
        names[str(prim.GetPath())] = name
        if body is not None:
            names.setdefault(str(body.GetPath()), name)
        if not moves:
            model.joints.append(Joint(f"{name}_held", name, "world", kind="fixed", point=tuple(float(x) for x in centre)))

    for prim in stage.Traverse():
        t = prim.GetTypeName()
        if t not in KIND_OF_TYPE:
            continue
        label = str(prim.GetPath())
        j = UsdPhysics.Joint(prim)
        ends = []
        for rel in (j.GetBody0Rel(), j.GetBody1Rel()):
            targets = rel.GetTargets() if rel else []
            ends.append(names.get(str(targets[0])) if targets else "world")
        if None in ends:
            model.skipped.append(f"{label}: joins a part that was not imported")
            continue
        a, b = ends
        if a == "world":
            a, b = b, a
        if a == "world":
            model.skipped.append(f"{label}: joins nothing")
            continue
        kind = KIND_OF_TYPE[t]
        if kind == "fixed":
            kind = str(_attr(prim, "orrun:jointKind") or "fixed")
            if kind in ("riveted", "screwed"):
                kind = "bolt" if kind == "riveted" else "nail"
            if kind not in ("weld", "bolt", "nail", "glue", "fixed"):
                model.notes.append(f"{label}: joint kind {kind!r} read as fixed")
                kind = "fixed"
        # where it sits: localPos0 in body0's frame (or world when body0 is unset)
        b0 = j.GetBody0Rel().GetTargets() if j.GetBody0Rel() else []
        lp = np.asarray(j.GetLocalPos0Attr().Get() or Gf.Vec3f(0, 0, 0), float)
        lr = j.GetLocalRot0Attr().Get() or Gf.Quatf(1, 0, 0, 0)
        if b0:
            m0 = np.array(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(b0[0])), float)
            point = fix(lp @ m0[:3, :3] + m0[3, :3])
            frame = np.asarray(Gf.Matrix3d(Gf.Rotation(Gf.Quatd(lr))), float) @ m0[:3, :3]
        else:
            point = fix(lp)
            frame = np.asarray(Gf.Matrix3d(Gf.Rotation(Gf.Quatd(lr))), float)
        axis_name = _attr(prim, "physics:axis") or "X"
        axis = fix_dir(frame[{"X": 0, "Y": 1, "Z": 2}.get(str(axis_name), 0)])
        axis = axis / max(np.linalg.norm(axis), 1e-12)
        bf = float(_attr(prim, "physics:breakForce") or 0.0)
        bt = float(_attr(prim, "physics:breakTorque") or 0.0)
        per_m = float(_attr(prim, "orrun:breakForcePerMetre") or 0.0)
        name = prefix + _safe(prim.GetName())
        while name in used:
            name += "_1"
        used.add(name)
        model.joints.append(Joint(
            name, a, b, kind=kind,
            point=None if kind in SEAM_KINDS else tuple(float(x) for x in point),
            axis=tuple(float(x) for x in axis),
            break_force=bf if np.isfinite(bf) else 0.0, break_torque=bt if np.isfinite(bt) else 0.0,
            force_per_metre=per_m if np.isfinite(per_m) else 0.0,
            fasteners=int(_attr(prim, "orrun:fastenerCount") or 0),
            spacing=float(_attr(prim, "orrun:fastenerSpacing") or 0.0) * mpu))
    if not model.breakables:
        raise ValueError(f"{path}: no solid parts found (Mesh prims with PhysicsCollisionAPI)")
    return model

# SPDX-License-Identifier: GPL-3.0-or-later
"""Write and read versioned character packages.

Layout and versioning follow InsideOut's USD character package (same licence,
adapted from insideout/core/usd_package.py) so either project can open the
other's files::

    <Name>/
      versions.json             every publish: number, date, note, breaking changes, fingerprint
      <name>_v003/
        <name>.usda             root: sublayers, format and measurements
        geo.usda                body mesh in metres, Z up, A-pose rest; collision proxy
        rig.usda                UsdSkel skeleton, skin weights (up to 8 per point)
        anatomy.usda            muscles; fat thickness on the body
        splats.usdc             splat prims with binding and material primvars (binary since v0.2)
        looks.usda              appearance sources (optional)

Unlike InsideOut we write through Pixar's USD library (usd-core), which we need
anyway for the splat schema.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdSkel, UsdVol, Vt

from . import conventions as C
from .anatomy import BODY_PLANS, Dof, FatLayer, JointSpec, Muscle, Organ, frustum_volume
from .sheet import SheetSplats, SkinSheet
from .skeleton import Skeleton, prim_name
from .splats import SplatSet, rest_world


# ---------------------------------------------------------------- data model
@dataclass
class Body:
    points: np.ndarray  # (P, 3) metres, Z up, A-pose rest
    face_counts: np.ndarray  # (F,)
    face_indices: np.ndarray  # (sum counts,)
    joint_indices: np.ndarray | None = None  # (P, k), k <= 8
    joint_weights: np.ndarray | None = None  # (P, k)
    fat_thickness: np.ndarray | None = None  # (P,) metres
    uvs: np.ndarray | None = None  # face-varying, only to read UDIM sources; splats never need them


@dataclass
class Character:
    name: str
    body: Body
    skeleton: Skeleton
    muscles: list[Muscle] = field(default_factory=list)
    splats: SplatSet | SheetSplats | None = None  # skin surfels, bound to triangles or to the skin sheet
    fuzz: SplatSet | None = None  # 3D Gaussians for hair and fuzz
    body_model: str = "custom"  # mhr, anny, stub or custom
    measurements: dict[str, float] = field(default_factory=dict)  # height_cm, mass_kg, ... (InsideOut's)
    source: str = ""
    joint_specs: list[JointSpec] = field(default_factory=list)  # degrees of freedom and limits
    body_plan: str = "human"  # human: checked against population data; creature: structural rules only
    sheet: SkinSheet | None = None  # v0.2 field-riding skin particles (needed by sheet-bound splats)
    organs: list[Organ] = field(default_factory=list)  # soft volumes under the muscles
    fat_layer: FatLayer | None = None  # fat over the field body; None = the default layer
    muscle_segments: int = 10  # round cones per muscle in the field
    muscle_tolerance: float = 0.0  # metres; > 0: as few cones per muscle as keep its shape within this (background LOD)

    def joint_spec(self, joint: str) -> JointSpec | None:
        return next((j for j in self.joint_specs if j.joint == joint), None)

    @property
    def root(self) -> str:
        return prim_name(self.name)


def slug(name: str) -> str:
    root = prim_name(name)
    return re.sub(r"_+", "_", re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", root)).lower().strip("_")


# ---------------------------------------------------------------- fingerprint
def topology_hash(body: Body) -> str:
    h = hashlib.sha256()
    h.update(np.asarray(body.face_counts, np.int64).tobytes())
    h.update(np.asarray(body.face_indices, np.int64).tobytes())
    return h.hexdigest()[:16]


def fingerprint(ch: Character) -> dict:
    """What animation and splat bindings depend on."""
    return {
        "topology": topology_hash(ch.body),
        "points": len(ch.body.points),
        "joints": list(ch.skeleton.joints),
        "muscles": [m.name for m in ch.muscles],
        "splats": len(ch.splats) if ch.splats is not None else 0,
        "fuzz": len(ch.fuzz) if ch.fuzz is not None else 0,
        "sheet": len(ch.sheet) if ch.sheet is not None else 0,
    }


def breaking_changes(old: dict, new: dict) -> list[str]:
    out = []
    if old.get("topology") != new["topology"]:
        out.append("body topology changed: splat bindings, caches and weights will not line up")
    gone = [j for j in old.get("joints", []) if j not in new["joints"]]
    if gone:
        out.append(f"{len(gone)} joints removed or renamed: {', '.join(gone[:5])}" + (" ..." if len(gone) > 5 else ""))
    elif old.get("joints") and old["joints"] != new["joints"][: len(old["joints"])]:
        out.append("joint order changed")
    lost = [m for m in old.get("muscles", []) if m not in new["muscles"]]
    if lost:
        out.append(f"{len(lost)} muscles removed or renamed: {', '.join(lost[:5])}")
    if old.get("sheet") and old["sheet"] != new.get("sheet"):
        out.append("skin sheet particles changed: sheet-bound splats and skin caches will not line up")
    return out


# ---------------------------------------------------------------- writing
def _new_layer_stage(path: Path, root: str, doc: str) -> Usd.Stage:
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, C.METERS_PER_UNIT)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetTimeCodesPerSecond(C.TIME_CODES_PER_SECOND)
    stage.SetFramesPerSecond(C.TIME_CODES_PER_SECOND)
    stage.GetRootLayer().documentation = doc
    stage.SetDefaultPrim(stage.OverridePrim(f"/{root}"))
    return stage


def _matrices(ms: np.ndarray) -> Vt.Matrix4dArray:
    # USD uses row vectors (p @ M): store the transpose of our column-vector matrices
    return Vt.Matrix4dArray([Gf.Matrix4d(np.asarray(m, np.float64).T.tolist()) for m in ms])


def _custom(prim, name: str, type_name, value):
    prim.CreateAttribute(name, type_name, custom=True).Set(value)


def _write_geo(ch: Character, path: Path):
    st = _new_layer_stage(path, ch.root, "Splat character geometry: body mesh and collision proxy")
    root = UsdSkel.Root.Define(st, f"/{ch.root}")
    Usd.ModelAPI(root).SetKind("component")
    UsdGeom.Scope.Define(st, f"/{ch.root}/{C.GEO}")
    b = ch.body
    mesh = UsdGeom.Mesh.Define(st, f"/{ch.root}/{C.GEO}/{C.BODY}")
    pts = np.asarray(b.points, np.float32)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.asarray(b.face_counts, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(b.face_indices, np.int32)))
    mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*pts.min(0).tolist()), Gf.Vec3f(*pts.max(0).tolist())]))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateOrientationAttr(UsdGeom.Tokens.rightHanded)
    if b.uvs is not None:
        pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
        )
        pv.Set(Vt.Vec2fArray.FromNumpy(np.asarray(b.uvs, np.float32)))
    # collision proxy for Orrun FX cloth, InsideOut's convention: inherits the body
    proxy = st.DefinePrim(f"/{ch.root}/{C.GEO}/{C.BODY}{C.PROXY_SUFFIX}", "Mesh")
    proxy.GetInherits().AddInherit(Sdf.Path(f"/{ch.root}/{C.GEO}/{C.BODY}"))
    UsdGeom.Imageable(proxy).CreatePurposeAttr(UsdGeom.Tokens.proxy)
    _custom(proxy, f"{C.IO}:collider", Sdf.ValueTypeNames.Bool, True)
    _custom(proxy, f"{C.IO}:proxyOf", Sdf.ValueTypeNames.String, C.BODY)
    if ch.sheet is not None:
        _write_sheet_geo(st, ch)
    st.GetRootLayer().Save()


def layer_file(layer: str) -> str:
    """File name of a layer: text USD, except the splats, which are binary (v0.2): hundreds of thousands of
    splats as text are slow to load and several times larger."""
    return f"{layer}.{C.BINARY_LAYERS.get(layer, 'usda')}"


def _write_sheet_geo(st: Usd.Stage, ch: Character):
    sh = ch.sheet
    pts = UsdGeom.Points.Define(st, f"/{ch.root}/{C.GEO}/{C.SKIN_SHEET}")
    p = np.asarray(sh.rest, np.float32)
    pts.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(p))
    pts.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(sh.rest_normals, np.float32)))
    pts.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    pts.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*p.min(0).tolist()), Gf.Vec3f(*p.max(0).tolist())]))
    UsdGeom.Imageable(pts).CreatePurposeAttr(UsdGeom.Tokens.guide)  # simulation data, not drawn
    api = UsdGeom.PrimvarsAPI(pts)
    V = Sdf.ValueTypeNames
    api.CreatePrimvar(C.SHEET_EDGES.removeprefix("primvars:"), V.Int2Array, UsdGeom.Tokens.constant).Set(
        Vt.Vec2iArray.FromNumpy(np.asarray(sh.edges, np.int32))
    )
    if sh.fat_depth is not None:
        api.CreatePrimvar(C.SHEET_FAT_DEPTH.removeprefix("primvars:"), V.FloatArray, UsdGeom.Tokens.vertex).Set(
            Vt.FloatArray.FromNumpy(np.asarray(sh.fat_depth, np.float32))
        )
    if sh.pinned is not None:
        api.CreatePrimvar(C.SHEET_PINNED.removeprefix("primvars:"), V.BoolArray, UsdGeom.Tokens.vertex).Set(
            Vt.BoolArray([bool(b) for b in sh.pinned])
        )


def _write_rig(ch: Character, path: Path):
    st = _new_layer_stage(path, ch.root, "Splat character rig: UsdSkel skeleton and skin weights")
    sk = ch.skeleton
    skel = UsdSkel.Skeleton.Define(st, f"/{ch.root}/{C.SKEL}")
    skel.CreateJointsAttr(Vt.TokenArray(sk.paths()))
    skel.CreateBindTransformsAttr(_matrices(sk.bind))
    skel.CreateRestTransformsAttr(_matrices(sk.rest_local()))
    _custom(skel.GetPrim(), f"{C.IO}:jointNames", Sdf.ValueTypeNames.StringArray, Vt.StringArray(sk.joints))
    st.OverridePrim(f"/{ch.root}/{C.GEO}")
    body = st.OverridePrim(f"/{ch.root}/{C.GEO}/{C.BODY}")
    api = UsdSkel.BindingAPI.Apply(body)
    api.CreateSkeletonRel().SetTargets([skel.GetPath()])
    api.CreateGeomBindTransformAttr(Gf.Matrix4d(1))
    b = ch.body
    if b.joint_indices is not None:
        k = b.joint_indices.shape[1]
        if k > C.MAX_INFLUENCES:
            raise ValueError(f"{k} influences per point, at most {C.MAX_INFLUENCES}")
        api.CreateJointIndicesPrimvar(False, k).Set(
            Vt.IntArray.FromNumpy(np.asarray(b.joint_indices, np.int32).ravel())
        )
        api.CreateJointWeightsPrimvar(False, k).Set(
            Vt.FloatArray.FromNumpy(np.asarray(b.joint_weights, np.float32).ravel())
        )
    if ch.sheet is not None:  # sheet anchors follow the skeleton too
        sh = ch.sheet
        sp = st.OverridePrim(f"/{ch.root}/{C.GEO}/{C.SKIN_SHEET}")
        sapi = UsdSkel.BindingAPI.Apply(sp)
        sapi.CreateSkeletonRel().SetTargets([skel.GetPath()])
        sapi.CreateGeomBindTransformAttr(Gf.Matrix4d(1))
        k = sh.joint_indices.shape[1]
        if k > C.MAX_INFLUENCES:
            raise ValueError(f"{k} influences per sheet particle, at most {C.MAX_INFLUENCES}")
        sapi.CreateJointIndicesPrimvar(False, k).Set(
            Vt.IntArray.FromNumpy(np.asarray(sh.joint_indices, np.int32).ravel())
        )
        sapi.CreateJointWeightsPrimvar(False, k).Set(
            Vt.FloatArray.FromNumpy(np.asarray(sh.joint_weights, np.float32).ravel())
        )
    st.GetRootLayer().Save()


def _write_anatomy(ch: Character, path: Path):
    st = _new_layer_stage(path, ch.root, "Splat character anatomy: muscles and fat")
    UsdGeom.Scope.Define(st, f"/{ch.root}/{C.ANATOMY}")
    UsdGeom.Scope.Define(st, f"/{ch.root}/{C.ANATOMY}/{C.MUSCLES}")
    paths = dict(zip(ch.skeleton.joints, ch.skeleton.paths(), strict=True))
    bind = {j: ch.skeleton.bind[i] for i, j in enumerate(ch.skeleton.joints)}
    S, F, T = Sdf.ValueTypeNames.String, Sdf.ValueTypeNames.Float, Sdf.ValueTypeNames.Token
    for m in ch.muscles:
        prim = st.DefinePrim(f"/{ch.root}/{C.ANATOMY}/{C.MUSCLES}/{prim_name(m.name)}", "Scope")
        a = f"{C.NS}:muscle"
        _custom(prim, f"{a}:name", S, m.name)
        _custom(prim, f"{a}:origin", T, paths[m.origin_joint])
        _custom(prim, f"{a}:insertion", T, paths[m.insertion_joint])
        _custom(prim, f"{a}:originOffset", Sdf.ValueTypeNames.Float3, Gf.Vec3f(*m.origin_offset))
        _custom(prim, f"{a}:insertionOffset", Sdf.ValueTypeNames.Float3, Gf.Vec3f(*m.insertion_offset))
        _custom(prim, f"{a}:profile", T, m.profile)
        _custom(prim, f"{a}:radii", Sdf.ValueTypeNames.FloatArray, Vt.FloatArray(m.radii.tolist()))
        vol = m.rest_volume
        if vol is None:
            chain = [(m.origin_joint, m.origin_offset), *m.via, (m.insertion_joint, m.insertion_offset)]
            pts = np.array([(bind[j] @ np.r_[off, 1.0])[:3] for j, off in chain])
            vol = frustum_volume(m.radii, float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()))
        _custom(prim, f"{a}:restVolume", F, float(vol))
        _custom(prim, f"{a}:blendRadius", F, float(m.blend_radius))
        if m.group:
            _custom(prim, f"{a}:group", T, m.group)
        if m.tendon_fraction:
            _custom(prim, f"{a}:tendonFraction", F, float(m.tendon_fraction))
        if m.via:
            _custom(prim, f"{a}:viaJoints", Sdf.ValueTypeNames.TokenArray, Vt.TokenArray([paths[j] for j, _ in m.via]))
            _custom(
                prim, f"{a}:viaOffsets", Sdf.ValueTypeNames.Float3Array, Vt.Vec3fArray([Gf.Vec3f(*o) for _, o in m.via])
            )
    for o in ch.organs:
        if o.joint not in paths:
            raise ValueError(f"organ {o.name!r} on unknown joint {o.joint!r}")
        if not st.GetPrimAtPath(f"/{ch.root}/{C.ANATOMY}/{C.ORGANS}"):
            UsdGeom.Scope.Define(st, f"/{ch.root}/{C.ANATOMY}/{C.ORGANS}")
        prim = st.DefinePrim(f"/{ch.root}/{C.ANATOMY}/{C.ORGANS}/{prim_name(o.name)}", "Scope")
        a = f"{C.NS}:organ"
        _custom(prim, f"{a}:name", S, o.name)
        _custom(prim, f"{a}:joint", T, paths[o.joint])
        _custom(prim, f"{a}:kind", T, o.kind)
        _custom(prim, f"{a}:points", Sdf.ValueTypeNames.Float3Array, Vt.Vec3fArray([Gf.Vec3f(*p) for p in o.points]))
        _custom(prim, f"{a}:radii", Sdf.ValueTypeNames.FloatArray, Vt.FloatArray(o.radii.tolist()))
        _custom(prim, f"{a}:density", F, float(o.density))
        _custom(prim, f"{a}:softness", F, float(o.softness))
        _custom(prim, f"{a}:blendRadius", F, float(o.blend_radius))
    if ch.fat_layer is not None:
        fl = ch.fat_layer
        prim = st.DefinePrim(f"/{ch.root}/{C.ANATOMY}/{C.FAT}", "Scope")
        a = f"{C.NS}:fat"
        _custom(prim, f"{a}:default", F, float(fl.default))
        _custom(prim, f"{a}:skinBlend", F, float(fl.skin_blend))
        owners = sorted(fl.by_owner)
        _custom(prim, f"{a}:owners", Sdf.ValueTypeNames.StringArray, Vt.StringArray(owners))
        _custom(prim, f"{a}:thickness", Sdf.ValueTypeNames.FloatArray, Vt.FloatArray([fl.by_owner[o] for o in owners]))
        if fl.by_row:
            row_owners = sorted(fl.by_row)
            _custom(prim, f"{a}:rowOwners", Sdf.ValueTypeNames.StringArray, Vt.StringArray(row_owners))
            _custom(
                prim,
                f"{a}:rowCounts",
                Sdf.ValueTypeNames.IntArray,
                Vt.IntArray([len(fl.by_row[o]) for o in row_owners]),
            )
            flat = [v for o in row_owners for v in fl.by_row[o]]
            _custom(prim, f"{a}:rowThickness", Sdf.ValueTypeNames.FloatArray, Vt.FloatArray(flat))
    if ch.joint_specs:
        UsdGeom.Scope.Define(st, f"/{ch.root}/{C.ANATOMY}/{C.JOINTS}")
    for js in ch.joint_specs:
        if js.joint not in paths:
            raise ValueError(f"joint spec for unknown joint {js.joint!r}")
        prim = st.DefinePrim(f"/{ch.root}/{C.ANATOMY}/{C.JOINTS}/{prim_name(js.joint)}", "Scope")
        a = f"{C.NS}:joint"
        _custom(prim, f"{a}:joint", T, paths[js.joint])
        _custom(prim, f"{a}:role", T, js.role)
        _custom(prim, f"{a}:dofNames", Sdf.ValueTypeNames.TokenArray, Vt.TokenArray([d.name for d in js.dofs]))
        _custom(
            prim,
            f"{a}:dofAxes",
            Sdf.ValueTypeNames.Float3Array,
            Vt.Vec3fArray([Gf.Vec3f(*d.axis) for d in js.dofs]),
        )
        for key, attr in (("min_deg", "dofMin"), ("max_deg", "dofMax"), ("rest_deg", "dofRest")):
            _custom(
                prim, f"{a}:{attr}", Sdf.ValueTypeNames.FloatArray, Vt.FloatArray([getattr(d, key) for d in js.dofs])
            )
        if js.bone_radius is not None:
            _custom(prim, f"{a}:boneRadius", F, float(js.bone_radius))
        if js.extra_segments:
            flat = [Gf.Vec3f(*p) for seg in js.extra_segments for p in seg]
            _custom(prim, f"{a}:extraSegments", Sdf.ValueTypeNames.Float3Array, Vt.Vec3fArray(flat))
        if js.bone_chains:
            pts = np.concatenate([c[0] for c in js.bone_chains]).astype(np.float32)
            rad = np.concatenate([c[1] for c in js.bone_chains]).astype(np.float32)
            _custom(prim, f"{a}:boneChainPoints", Sdf.ValueTypeNames.Float3Array, Vt.Vec3fArray.FromNumpy(pts))
            _custom(prim, f"{a}:boneChainRadii", Sdf.ValueTypeNames.FloatArray, Vt.FloatArray.FromNumpy(rad))
            _custom(
                prim,
                f"{a}:boneChainCounts",
                Sdf.ValueTypeNames.IntArray,
                Vt.IntArray([len(c[1]) for c in js.bone_chains]),
            )
    if ch.body.fat_thickness is not None:
        st.OverridePrim(f"/{ch.root}/{C.GEO}")
        body = st.OverridePrim(f"/{ch.root}/{C.GEO}/{C.BODY}")
        pv = UsdGeom.PrimvarsAPI(body).CreatePrimvar(
            C.FAT_THICKNESS.removeprefix("primvars:"), Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.vertex
        )
        pv.Set(Vt.FloatArray.FromNumpy(np.asarray(ch.body.fat_thickness, np.float32)))
    st.GetRootLayer().Save()


def _pv(prim, name: str, type_name, value):
    pv = UsdGeom.PrimvarsAPI(prim).CreatePrimvar(name.removeprefix("primvars:"), type_name, UsdGeom.Tokens.vertex)
    pv.Set(value)


def sheet_rest_world(sheet: SkinSheet, s: SheetSplats) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """World-space rest (positions, orientations wxyz, scales) of sheet-bound splats."""
    centroid = np.einsum("nk,nki->ni", s.weights, sheet.rest[s.particles])
    return centroid + s.rest_delta, np.asarray(s.rest_orientation, np.float64), np.asarray(s.local_scale, np.float64)


def _wxyz_to_vt(q: np.ndarray) -> Vt.QuatfArray:
    # Vt quaternion arrays are laid out (x, y, z, w) in memory
    return Vt.QuatfArray.FromNumpy(np.ascontiguousarray(np.roll(np.asarray(q, np.float32), -1, axis=1)))


def _write_splat_prim(st: Usd.Stage, ch: Character, s: SplatSet | SheetSplats, name: str):
    path = f"/{ch.root}/{C.SPLATS}/{name}"
    sheet_mode = isinstance(s, SheetSplats)
    if sheet_mode and ch.sheet is None:
        raise ValueError("sheet-bound splats need the character's skin sheet (Character.sheet)")
    if s.kernel == C.KERNEL_SURFEL:
        prim = UsdVol.ParticleField.Define(st, path).GetPrim()
        for api in (
            UsdVol.ParticleFieldPositionAttributeAPI,
            UsdVol.ParticleFieldOrientationAttributeAPI,
            UsdVol.ParticleFieldScaleAttributeAPI,
            UsdVol.ParticleFieldOpacityAttributeAPI,
            UsdVol.ParticleFieldKernelGaussianSurfletAPI,
            UsdVol.ParticleFieldSphericalHarmonicsAttributeAPI,
        ):
            api.Apply(prim)
    elif s.kernel == C.KERNEL_GAUSSIAN:
        prim = UsdVol.ParticleField3DGaussianSplat.Define(st, path).GetPrim()
    else:
        raise ValueError(f"unknown splat kernel {s.kernel!r}")
    if sheet_mode:
        pos, rot, scl = sheet_rest_world(ch.sheet, s)
    else:
        pos, rot, scl = rest_world(ch.body.points, s)
    prim.GetAttribute("positions").Set(Vt.Vec3fArray.FromNumpy(pos.astype(np.float32)))
    prim.GetAttribute("orientations").Set(_wxyz_to_vt(rot))
    prim.GetAttribute("scales").Set(Vt.Vec3fArray.FromNumpy(scl.astype(np.float32)))
    prim.GetAttribute("opacities").Set(Vt.FloatArray.FromNumpy(s.opacity.astype(np.float32)))
    # degree-0 radiance is a flat-lit preview for viewers that cannot relight
    prim.GetAttribute("radiance:sphericalHarmonicsDegree").Set(0)
    prim.GetAttribute("radiance:sphericalHarmonicsCoefficients").Set(
        Vt.Vec3fArray.FromNumpy(s.albedo.astype(np.float32))
    )
    r = 3 * scl.max(1, keepdims=True)
    lo, hi = (pos - r).min(0), (pos + r).max(0)
    UsdGeom.Boundable(prim).CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*lo.tolist()), Gf.Vec3f(*hi.tolist())]))
    V = Sdf.ValueTypeNames
    _custom(prim, f"{C.NS}:kernel", V.Token, s.kernel)
    _pv(prim, C.ALBEDO, V.Color3fArray, Vt.Vec3fArray.FromNumpy(s.albedo.astype(np.float32)))
    for attr, arr in ((C.ROUGHNESS, s.roughness), (C.SPECULAR, s.specular)):
        if arr is not None:
            _pv(prim, attr, V.FloatArray, Vt.FloatArray.FromNumpy(np.asarray(arr, np.float32)))
    for k, v in s.extra.items():
        _pv(prim, f"primvars:{C.NS}:{k}", V.FloatArray, Vt.FloatArray.FromNumpy(np.asarray(v, np.float32)))
    _pv(prim, C.BIND_SCALE, V.Float3Array, Vt.Vec3fArray.FromNumpy(s.local_scale.astype(np.float32)))
    if s.normal is not None:  # shading normal in the binding's local frame (triangle or surfel frame)
        _pv(prim, C.NORMAL, V.Float3Array, Vt.Vec3fArray.FromNumpy(np.asarray(s.normal, np.float32)))
    if sheet_mode:
        _custom(prim, C.BIND_MODE, V.Token, C.BIND_MODE_SHEET)
        K = s.particles.shape[1]
        for attr, tn, arr in (
            (C.BIND_PARTICLES, V.IntArray, Vt.IntArray.FromNumpy(s.particles.astype(np.int32).ravel())),
            (C.BIND_WEIGHTS, V.FloatArray, Vt.FloatArray.FromNumpy(s.weights.astype(np.float32).ravel())),
        ):
            pv = UsdGeom.PrimvarsAPI(prim).CreatePrimvar(attr.removeprefix("primvars:"), tn, UsdGeom.Tokens.vertex, K)
            pv.Set(arr)
        _pv(prim, C.BIND_REST_DELTA, V.Float3Array, Vt.Vec3fArray.FromNumpy(s.rest_delta.astype(np.float32)))
        _pv(prim, C.BIND_REST_ORIENT, V.QuatfArray, _wxyz_to_vt(s.rest_orientation))
        prim.CreateRelationship(f"{C.NS}:bind:sheet").SetTargets([Sdf.Path(f"/{ch.root}/{C.GEO}/{C.SKIN_SHEET}")])
        return
    _custom(prim, C.BIND_MODE, V.Token, C.BIND_MODE_TRIANGLE)
    _pv(prim, C.BIND_TRIANGLE, V.Int3Array, Vt.Vec3iArray.FromNumpy(s.triangle.astype(np.int32)))
    _pv(prim, C.BIND_BARY, V.Float3Array, Vt.Vec3fArray.FromNumpy(s.barycentric.astype(np.float32)))
    _pv(prim, C.BIND_OFFSET, V.FloatArray, Vt.FloatArray.FromNumpy(s.offset.astype(np.float32)))
    _pv(prim, C.BIND_ORIENT, V.QuatfArray, _wxyz_to_vt(s.local_orientation))
    prim.CreateRelationship(f"{C.NS}:bind:body").SetTargets([Sdf.Path(f"/{ch.root}/{C.GEO}/{C.BODY}")])


def _write_splats(ch: Character, path: Path):
    st = _new_layer_stage(path, ch.root, "Splat character splats bound to the skin")
    UsdGeom.Scope.Define(st, f"/{ch.root}/{C.SPLATS}")
    if ch.splats is not None:
        _write_splat_prim(st, ch, ch.splats, C.SKIN_SPLATS)
    if ch.fuzz is not None:
        _write_splat_prim(st, ch, ch.fuzz, C.FUZZ_SPLATS)
    st.GetRootLayer().Save()


def _write_root(ch: Character, path: Path, layers: list[str], version: str):
    st = _new_layer_stage(path, ch.root, f"Splat character package {version}")
    st.GetRootLayer().subLayerPaths = [f"./{layer_file(n)}" for n in reversed(layers)]  # strongest first
    prim = st.OverridePrim(f"/{ch.root}")
    S = Sdf.ValueTypeNames.String
    _custom(prim, f"{C.NS}:format", S, C.FORMAT)
    _custom(prim, f"{C.NS}:formatVersion", S, C.FORMAT_VERSION)
    _custom(prim, f"{C.NS}:version", S, version)
    _custom(prim, f"{C.NS}:source", S, ch.source)
    _custom(prim, f"{C.NS}:restPose", S, C.REST_POSE)
    if ch.body_model not in C.BODY_MODELS:
        raise ValueError(f"unknown body model {ch.body_model!r}")
    prim.CreateAttribute(C.BODY_MODEL, Sdf.ValueTypeNames.Token, custom=True).Set(ch.body_model)
    if ch.body_plan not in BODY_PLANS:
        raise ValueError(f"unknown body plan {ch.body_plan!r}")
    prim.CreateAttribute(C.BODY_PLAN, Sdf.ValueTypeNames.Token, custom=True).Set(ch.body_plan)
    prim.CreateAttribute(C.MUSCLE_SEGMENTS, Sdf.ValueTypeNames.Int, custom=True).Set(int(ch.muscle_segments))
    prim.CreateAttribute(C.MUSCLE_TOLERANCE, Sdf.ValueTypeNames.Float, custom=True).Set(float(ch.muscle_tolerance))
    for k, v in sorted(ch.measurements.items()):
        _custom(prim, f"{C.IO}:measure:{prim_name(k)}", Sdf.ValueTypeNames.Float, float(v))
    st.GetRootLayer().Save()


@dataclass
class Published:
    path: Path  # the root .usda
    version: str  # e.g. hero_a_v003
    number: int
    breaking: list[str]


def load_versions(char_dir: Path) -> list[dict]:
    p = Path(char_dir) / "versions.json"
    if not p.exists():
        return []
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("format") != C.FORMAT:
        raise ValueError(f"{p} is not a splatchar versions file")
    return list(data.get("versions", []))


def publish(
    ch: Character, out_root: str | Path, note: str = "", allow_breaking: bool = True, date: str | None = None
) -> Published:
    """Write a new version and record it in versions.json. Older versions are never
    touched. With ``allow_breaking=False`` a breaking version raises ValueError."""
    char_dir = Path(out_root) / ch.root
    char_dir.mkdir(parents=True, exist_ok=True)
    versions = load_versions(char_dir)
    number = 1 + max((int(v["number"]) for v in versions), default=0)
    version = f"{slug(ch.name)}_v{number:03d}"
    fp = fingerprint(ch)
    breaking = breaking_changes(versions[-1]["fingerprint"], fp) if versions else []
    if breaking and not allow_breaking:
        raise ValueError("this version would break animation or bindings: " + "; ".join(breaking))
    vdir, tmp = char_dir / version, char_dir / (version + ".tmp")
    if vdir.exists():
        raise FileExistsError(f"{vdir} already exists")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    layers = ["geo", "rig"]
    _write_geo(ch, tmp / "geo.usda")
    _write_rig(ch, tmp / "rig.usda")
    if ch.muscles or ch.joint_specs or ch.organs or ch.fat_layer or ch.body.fat_thickness is not None:
        _write_anatomy(ch, tmp / "anatomy.usda")
        layers.append("anatomy")
    if ch.splats is not None or ch.fuzz is not None:
        _write_splats(ch, tmp / layer_file("splats"))
        layers.append("splats")
    root_file = f"{slug(ch.name)}.usda"
    _write_root(ch, tmp / root_file, layers, version)
    tmp.rename(vdir)  # a half-written version never appears under its real name
    versions.append(
        {
            "number": number,
            "version": version,
            "date": date or _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "note": note,
            "breaking": breaking,
            "fingerprint": fp,
            "files": sorted([root_file] + [layer_file(n) for n in layers]),
        }
    )
    vt = char_dir / "versions.json.tmp"
    vt.write_text(
        json.dumps(
            {"format": C.FORMAT, "formatVersion": C.FORMAT_VERSION, "character": ch.name, "versions": versions},
            indent=1,
        ),
        encoding="utf-8",
    )
    vt.replace(char_dir / "versions.json")
    return Published(vdir / root_file, version, number, breaking)


# ---------------------------------------------------------------- reading
def open_stage(path: str | Path) -> Usd.Stage:
    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise FileNotFoundError(path)
    return stage


def _vt_to_wxyz(a) -> np.ndarray:
    return np.roll(np.asarray(a, np.float64).reshape(-1, 4), 1, axis=1)


def read_sheet(stage: Usd.Stage) -> SkinSheet | None:
    """The skin sheet (v0.2) of an opened package, or None."""
    root = stage.GetDefaultPrim()
    prim = stage.GetPrimAtPath(root.GetPath().AppendPath(f"{C.GEO}/{C.SKIN_SHEET}"))
    if not prim:
        return None
    pts = UsdGeom.Points(prim)
    pv = UsdGeom.PrimvarsAPI(prim)

    def get(name):
        p = pv.GetPrimvar(name.removeprefix("primvars:"))
        v = p.Get() if p else None
        return None if v is None else np.asarray(v)

    binding = UsdSkel.BindingAPI(prim)
    ind, wts = binding.GetJointIndicesPrimvar(), binding.GetJointWeightsPrimvar()
    rest = np.asarray(pts.GetPointsAttr().Get(), np.float64)
    if ind and ind.Get() is not None:
        k = ind.GetElementSize()
        ji = np.asarray(ind.Get(), np.int64).reshape(-1, k)
        jw = np.asarray(wts.Get(), np.float64).reshape(-1, k)
    else:
        ji, jw = np.zeros((len(rest), 1), np.int64), np.ones((len(rest), 1))
    depth, pinned = get(C.SHEET_FAT_DEPTH), get(C.SHEET_PINNED)
    edges = get(C.SHEET_EDGES)
    return SkinSheet(
        rest=rest,
        rest_normals=np.asarray(pts.GetNormalsAttr().Get(), np.float64),
        edges=np.zeros((0, 2), np.int64) if edges is None else edges.astype(np.int64).reshape(-1, 2),
        joint_indices=ji,
        joint_weights=jw,
        fat_depth=None if depth is None else depth.astype(np.float64),
        pinned=None if pinned is None else pinned.astype(bool),
    )


def read_splats(stage: Usd.Stage, name: str = C.SKIN_SPLATS) -> tuple[SplatSet | SheetSplats, np.ndarray]:
    """(splats, rest points they bind to) from an opened package; name is Skin or Fuzz.

    Triangle-bound splats come with the rest body points, sheet-bound ones (v0.2) with the rest
    sheet particles."""
    root = stage.GetDefaultPrim()
    prim = stage.GetPrimAtPath(root.GetPath().AppendPath(f"{C.SPLATS}/{name}"))
    body = UsdGeom.Mesh(stage.GetPrimAtPath(root.GetPath().AppendPath(f"{C.GEO}/{C.BODY}")))

    def get(name):
        a = prim.GetAttribute(name)
        v = a.Get() if a else None
        return None if v is None else np.asarray(v)

    rough, spec, nrm = get(C.ROUGHNESS), get(C.SPECULAR), get(C.NORMAL)
    known = {C.ROUGHNESS, C.SPECULAR, C.NORMAL, C.ALBEDO}
    extra = {
        a.GetName().removeprefix(f"primvars:{C.NS}:"): np.asarray(a.Get(), np.float64)
        for a in prim.GetAttributes()
        if a.GetName().startswith(f"primvars:{C.NS}:")
        and ":bind:" not in a.GetName()
        and a.GetName() not in known
        and a.GetTypeName() == Sdf.ValueTypeNames.FloatArray
        and a.HasValue()
    }
    known = {C.ROUGHNESS, C.SPECULAR, C.NORMAL, C.ALBEDO}
    extra = {
        a.GetName().removeprefix(f"primvars:{C.NS}:"): np.asarray(a.Get(), np.float64)
        for a in prim.GetAttributes()
        if a.GetName().startswith(f"primvars:{C.NS}:")
        and ":bind:" not in a.GetName()
        and a.GetName() not in known
        and a.GetTypeName() == Sdf.ValueTypeNames.FloatArray
        and a.HasValue()
    }
    kernel = prim.GetAttribute(f"{C.NS}:kernel").Get() or C.KERNEL_GAUSSIAN
    mode = prim.GetAttribute(C.BIND_MODE).Get() or C.BIND_MODE_TRIANGLE
    common = {
        "extra": extra,
        "local_scale": get(C.BIND_SCALE).astype(np.float64),
        "opacity": get("opacities").astype(np.float64),
        "albedo": get(C.ALBEDO).astype(np.float64),
        "roughness": None if rough is None else rough.astype(np.float64),
        "specular": None if spec is None else spec.astype(np.float64),
        "kernel": str(kernel),
    }
    if mode == C.BIND_MODE_SHEET:
        pv = UsdGeom.PrimvarsAPI(prim)
        k = pv.GetPrimvar(C.BIND_PARTICLES.removeprefix("primvars:")).GetElementSize()
        sheet = read_sheet(stage)
        if sheet is None:
            raise ValueError("sheet-bound splats but the package has no Geo/SkinSheet")
        s = SheetSplats(
            particles=get(C.BIND_PARTICLES).astype(np.int64).reshape(-1, k),
            weights=get(C.BIND_WEIGHTS).astype(np.float64).reshape(-1, k),
            rest_delta=get(C.BIND_REST_DELTA).astype(np.float64),
            rest_orientation=_vt_to_wxyz(prim.GetAttribute(C.BIND_REST_ORIENT).Get()),
            normal=None if nrm is None else nrm.astype(np.float64),
            **common,
        )
        return s, sheet.rest
    if mode != C.BIND_MODE_TRIANGLE:
        raise ValueError(f"unknown binding mode {mode!r}")
    s = SplatSet(
        triangle=get(C.BIND_TRIANGLE).astype(np.int64),
        barycentric=get(C.BIND_BARY).astype(np.float64),
        offset=get(C.BIND_OFFSET).astype(np.float64),
        local_orientation=_vt_to_wxyz(prim.GetAttribute(C.BIND_ORIENT).Get()),
        normal=None if nrm is None else nrm.astype(np.float64),
        **common,
    )
    return s, np.asarray(body.GetPointsAttr().Get(), np.float64)


def _skeleton_from_stage(stage: Usd.Stage) -> tuple[Skeleton, list[str]]:
    """(skeleton, joint paths) of a package."""
    root = stage.GetDefaultPrim()
    prim = stage.GetPrimAtPath(root.GetPath().AppendPath(C.SKEL))
    if not prim or not prim.IsA(UsdSkel.Skeleton):
        raise ValueError("package has no skeleton")
    skel = UsdSkel.Skeleton(prim)
    paths = [str(p) for p in skel.GetJointsAttr().Get()]
    names = list(prim.GetAttribute(f"{C.IO}:jointNames").Get() or paths)
    index = {p: i for i, p in enumerate(paths)}
    parents = [index.get(p.rpartition("/")[0], -1) if "/" in p else -1 for p in paths]
    bind = np.array([np.array(m, np.float64).T for m in skel.GetBindTransformsAttr().Get()])
    return Skeleton(names, parents, bind), paths


def read_character(path: str | Path | Usd.Stage) -> Character:
    """Everything a package holds, as a Character that ``publish`` can write again."""
    stage = path if isinstance(path, Usd.Stage) else open_stage(path)
    root = stage.GetDefaultPrim()
    rp = root.GetPath()
    sk, paths = _skeleton_from_stage(stage)
    path_to_name = dict(zip(paths, sk.joints, strict=True))
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(rp.AppendPath(f"{C.GEO}/{C.BODY}")))
    ji = jw = None
    binding = UsdSkel.BindingAPI(mesh.GetPrim())
    ind, wts = binding.GetJointIndicesPrimvar(), binding.GetJointWeightsPrimvar()
    if ind and ind.Get() is not None:
        k = ind.GetElementSize()
        ji = np.asarray(ind.Get(), np.int64).reshape(-1, k)
        jw = np.asarray(wts.Get(), np.float64).reshape(-1, k)
    fat = mesh.GetPrim().GetAttribute(C.FAT_THICKNESS).Get()
    body = Body(
        points=np.asarray(mesh.GetPointsAttr().Get(), np.float64),
        face_counts=np.asarray(mesh.GetFaceVertexCountsAttr().Get(), np.int64),
        face_indices=np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), np.int64),
        joint_indices=ji,
        joint_weights=jw,
        fat_thickness=None if fat is None else np.asarray(fat, np.float64),
    )

    def g(prim, name, default=None):
        a = prim.GetAttribute(name)
        v = a.Get() if a else None
        return default if v is None else v

    muscles = []
    mscope = stage.GetPrimAtPath(rp.AppendPath(f"{C.ANATOMY}/{C.MUSCLES}"))
    for m in mscope.GetChildren() if mscope else []:
        a = f"{C.NS}:muscle"
        muscles.append(
            Muscle(
                name=g(m, f"{a}:name", m.GetName()),
                origin_joint=path_to_name[g(m, f"{a}:origin")],
                insertion_joint=path_to_name[g(m, f"{a}:insertion")],
                origin_offset=tuple(float(x) for x in g(m, f"{a}:originOffset", (0, 0, 0))),
                insertion_offset=tuple(float(x) for x in g(m, f"{a}:insertionOffset", (0, 0, 0))),
                profile=str(g(m, f"{a}:profile", "fusiform")),
                radii=np.asarray(g(m, f"{a}:radii"), np.float64),
                rest_volume=float(g(m, f"{a}:restVolume")),
                blend_radius=float(g(m, f"{a}:blendRadius", 0.01)),
                group=str(g(m, f"{a}:group", "")),
                tendon_fraction=float(g(m, f"{a}:tendonFraction", 0.0)),
                via=[
                    (path_to_name[str(j)], tuple(float(x) for x in o))
                    for j, o in zip(g(m, f"{a}:viaJoints", []), g(m, f"{a}:viaOffsets", []), strict=True)
                ],
            )
        )
    specs = []
    jscope = stage.GetPrimAtPath(rp.AppendPath(f"{C.ANATOMY}/{C.JOINTS}"))
    for j in jscope.GetChildren() if jscope else []:
        a = f"{C.NS}:joint"
        names = list(g(j, f"{a}:dofNames", []))
        axes, lo, hi = g(j, f"{a}:dofAxes", []), g(j, f"{a}:dofMin", []), g(j, f"{a}:dofMax", [])
        rest = g(j, f"{a}:dofRest", [0.0] * len(names))
        extra = [tuple(float(x) for x in p) for p in g(j, f"{a}:extraSegments", [])]
        br = g(j, f"{a}:boneRadius")
        cpts = np.array(g(j, f"{a}:boneChainPoints", []), np.float64).reshape(-1, 3)
        crad = np.array(g(j, f"{a}:boneChainRadii", []), np.float64)
        chains, at = [], 0
        for n in g(j, f"{a}:boneChainCounts", []):
            chains.append((cpts[at : at + n], crad[at : at + n]))
            at += n
        specs.append(
            JointSpec(
                joint=path_to_name[g(j, f"{a}:joint")],
                role=str(g(j, f"{a}:role", "other")),
                dofs=[
                    Dof(n, tuple(float(x) for x in ax), float(a0), float(a1), float(r))
                    for n, ax, a0, a1, r in zip(names, axes, lo, hi, rest, strict=True)
                ],
                bone_radius=None if br is None else float(br),
                extra_segments=list(zip(extra[0::2], extra[1::2], strict=True)),
                bone_chains=chains,
            )
        )
    organs = []
    oscope = stage.GetPrimAtPath(rp.AppendPath(f"{C.ANATOMY}/{C.ORGANS}"))
    for o in oscope.GetChildren() if oscope else []:
        a = f"{C.NS}:organ"
        organs.append(
            Organ(
                name=str(g(o, f"{a}:name", o.GetName())),
                joint=path_to_name[g(o, f"{a}:joint")],
                points=np.asarray(g(o, f"{a}:points"), np.float64),
                radii=np.asarray(g(o, f"{a}:radii"), np.float64),
                kind=str(g(o, f"{a}:kind", "other")),
                density=float(g(o, f"{a}:density", 1050.0)),
                softness=float(g(o, f"{a}:softness", 0.5)),
                blend_radius=float(g(o, f"{a}:blendRadius", 0.01)),
            )
        )
    fat_layer = None
    fprim = stage.GetPrimAtPath(rp.AppendPath(f"{C.ANATOMY}/{C.FAT}"))
    if fprim:
        a = f"{C.NS}:fat"
        fat_layer = FatLayer(
            default=float(g(fprim, f"{a}:default", 0.006)),
            by_owner={
                str(k): float(v)
                for k, v in zip(g(fprim, f"{a}:owners", []), g(fprim, f"{a}:thickness", []), strict=True)
            },
            skin_blend=float(g(fprim, f"{a}:skinBlend", 0.02)),
        )
        flat = list(g(fprim, f"{a}:rowThickness", []))
        at = 0
        for o, c in zip(g(fprim, f"{a}:rowOwners", []), g(fprim, f"{a}:rowCounts", []), strict=True):
            fat_layer.by_row[str(o)] = [float(v) for v in flat[at : at + c]]
            at += c
    splats = fuzz = None
    for name in (C.SKIN_SPLATS, C.FUZZ_SPLATS):
        if stage.GetPrimAtPath(rp.AppendPath(f"{C.SPLATS}/{name}")):
            s, _ = read_splats(stage, name)
            if name == C.SKIN_SPLATS:
                splats = s
            else:
                fuzz = s
    measurements = {
        a.GetName().rpartition(":")[2]: float(a.Get())
        for a in root.GetAttributes()
        if a.GetName().startswith(f"{C.IO}:measure:")
    }
    return Character(
        name=str(g(root, f"{C.NS}:name", root.GetName())),
        body=body,
        skeleton=sk,
        muscles=muscles,
        splats=splats,
        fuzz=fuzz,
        body_model=str(g(root, C.BODY_MODEL, "custom")),
        measurements=measurements,
        source=str(g(root, f"{C.NS}:source", "")),
        joint_specs=specs,
        body_plan=str(g(root, C.BODY_PLAN, "human")),
        muscle_segments=int(g(root, C.MUSCLE_SEGMENTS, 10)),
        muscle_tolerance=float(g(root, C.MUSCLE_TOLERANCE, 0.0)),
        sheet=read_sheet(stage),
        organs=organs,
        fat_layer=fat_layer,
    )

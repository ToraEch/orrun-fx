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
        splats.usda             ParticleField3DGaussianSplat with binding and material primvars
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
from .anatomy import Muscle, frustum_volume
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
    splats: SplatSet | None = None  # skin surfels
    fuzz: SplatSet | None = None  # 3D Gaussians for hair and fuzz
    body_model: str = "custom"  # mhr, anny, stub or custom
    measurements: dict[str, float] = field(default_factory=dict)  # height_cm, mass_kg, ... (InsideOut's)
    source: str = ""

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
    st.GetRootLayer().Save()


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
            o = (bind[m.origin_joint] @ np.r_[m.origin_offset, 1.0])[:3]
            i = (bind[m.insertion_joint] @ np.r_[m.insertion_offset, 1.0])[:3]
            vol = frustum_volume(m.radii, float(np.linalg.norm(i - o)))
        _custom(prim, f"{a}:restVolume", F, float(vol))
        _custom(prim, f"{a}:blendRadius", F, float(m.blend_radius))
        if m.group:
            _custom(prim, f"{a}:group", T, m.group)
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


def _wxyz_to_vt(q: np.ndarray) -> Vt.QuatfArray:
    # Vt quaternion arrays are laid out (x, y, z, w) in memory
    return Vt.QuatfArray.FromNumpy(np.ascontiguousarray(np.roll(np.asarray(q, np.float32), -1, axis=1)))


def _write_splat_prim(st: Usd.Stage, ch: Character, s: SplatSet, name: str):
    path = f"/{ch.root}/{C.SPLATS}/{name}"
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
    _pv(prim, C.BIND_TRIANGLE, V.Int3Array, Vt.Vec3iArray.FromNumpy(s.triangle.astype(np.int32)))
    _pv(prim, C.BIND_BARY, V.Float3Array, Vt.Vec3fArray.FromNumpy(s.barycentric.astype(np.float32)))
    _pv(prim, C.BIND_OFFSET, V.FloatArray, Vt.FloatArray.FromNumpy(s.offset.astype(np.float32)))
    _pv(prim, C.BIND_ORIENT, V.QuatfArray, _wxyz_to_vt(s.local_orientation))
    _pv(prim, C.BIND_SCALE, V.Float3Array, Vt.Vec3fArray.FromNumpy(s.local_scale.astype(np.float32)))
    _pv(prim, C.ALBEDO, V.Color3fArray, Vt.Vec3fArray.FromNumpy(s.albedo.astype(np.float32)))
    for attr, arr in ((C.ROUGHNESS, s.roughness), (C.SPECULAR, s.specular)):
        if arr is not None:
            _pv(prim, attr, V.FloatArray, Vt.FloatArray.FromNumpy(np.asarray(arr, np.float32)))
    if s.normal is not None:
        _pv(prim, C.NORMAL, V.Float3Array, Vt.Vec3fArray.FromNumpy(np.asarray(s.normal, np.float32)))
    for k, v in s.extra.items():
        _pv(prim, f"primvars:{C.NS}:{k}", V.FloatArray, Vt.FloatArray.FromNumpy(np.asarray(v, np.float32)))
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
    st.GetRootLayer().subLayerPaths = [f"./{n}.usda" for n in reversed(layers)]  # strongest first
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
    if ch.muscles or ch.body.fat_thickness is not None:
        _write_anatomy(ch, tmp / "anatomy.usda")
        layers.append("anatomy")
    if ch.splats is not None or ch.fuzz is not None:
        _write_splats(ch, tmp / "splats.usda")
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
            "files": sorted([root_file] + [f"{n}.usda" for n in layers]),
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


def read_splats(stage: Usd.Stage, name: str = C.SKIN_SPLATS) -> tuple[SplatSet, np.ndarray]:
    """(splats, rest body points) from an opened package; name is Skin or Fuzz."""
    root = stage.GetDefaultPrim()
    prim = stage.GetPrimAtPath(root.GetPath().AppendPath(f"{C.SPLATS}/{name}"))
    body = UsdGeom.Mesh(stage.GetPrimAtPath(root.GetPath().AppendPath(f"{C.GEO}/{C.BODY}")))

    def get(name):
        a = prim.GetAttribute(name)
        v = a.Get() if a else None
        return None if v is None else np.asarray(v)

    rough, spec, nrm = get(C.ROUGHNESS), get(C.SPECULAR), get(C.NORMAL)
    kernel = prim.GetAttribute(f"{C.NS}:kernel").Get() or C.KERNEL_GAUSSIAN
    s = SplatSet(
        triangle=get(C.BIND_TRIANGLE).astype(np.int64),
        barycentric=get(C.BIND_BARY).astype(np.float64),
        offset=get(C.BIND_OFFSET).astype(np.float64),
        local_orientation=_vt_to_wxyz(prim.GetAttribute(C.BIND_ORIENT).Get()),
        local_scale=get(C.BIND_SCALE).astype(np.float64),
        opacity=get("opacities").astype(np.float64),
        albedo=get(C.ALBEDO).astype(np.float64),
        roughness=None if rough is None else rough.astype(np.float64),
        specular=None if spec is None else spec.astype(np.float64),
        normal=None if nrm is None else nrm.astype(np.float64),
        kernel=str(kernel),
    )
    return s, np.asarray(body.GetPointsAttr().Get(), np.float64)

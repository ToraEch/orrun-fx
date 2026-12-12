# SPDX-License-Identifier: GPL-3.0-or-later
"""Check a character package and return structured issues.

Agents and people get the same list: a stable ``code``, a severity, the prim path
and a sentence. An empty list of errors means the package follows the spec.
"""

from __future__ import annotations

import numpy as np
from pxr import Usd, UsdGeom, UsdSkel, UsdVol

from . import conventions as C
from .anatomy import PROFILES
from .issues import Issue
from .package import read_sheet, read_splats, sheet_rest_world
from .sheet import SheetSplats
from .skeleton import anny_joint_names
from .splats import rest_world


def validate_stage(stage: Usd.Stage) -> list[Issue]:
    out: list[Issue] = []

    def err(code, path, msg):
        out.append(Issue(code, "error", str(path), msg))

    def warn(code, path, msg):
        out.append(Issue(code, "warning", str(path), msg))

    if UsdGeom.GetStageMetersPerUnit(stage) != C.METERS_PER_UNIT:
        err("units", "/", f"metersPerUnit is {UsdGeom.GetStageMetersPerUnit(stage)}, must be 1")
    if UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z:
        err("up_axis", "/", f"upAxis is {UsdGeom.GetStageUpAxis(stage)}, must be Z")
    root = stage.GetDefaultPrim()
    if not root:
        err("no_default_prim", "/", "the package has no defaultPrim")
        return out
    rp = root.GetPath()
    if not root.IsA(UsdSkel.Root):
        err("root_type", rp, "the default prim must be a SkelRoot")
    fmt = root.GetAttribute(f"{C.NS}:format")
    if not fmt or fmt.Get() != C.FORMAT:
        err("format", rp, f"missing {C.NS}:format = {C.FORMAT!r}")
    fv = root.GetAttribute(f"{C.NS}:formatVersion")
    if fv and fv.Get() not in C.READABLE_FORMAT_VERSIONS:
        warn("format_version", rp, f"format version {fv.Get()!r} is newer than this reader ({C.FORMAT_VERSION})")

    body_prim = stage.GetPrimAtPath(rp.AppendPath(f"{C.GEO}/{C.BODY}"))
    if not body_prim or not body_prim.IsA(UsdGeom.Mesh):
        err("no_body", rp, f"missing mesh {C.GEO}/{C.BODY}")
        return out
    body = UsdGeom.Mesh(body_prim)
    points = np.asarray(body.GetPointsAttr().Get() or [], np.float64)
    if len(points) == 0 or not np.isfinite(points).all():
        err("body_points", body_prim.GetPath(), "body has no points or non-finite points")
        return out
    counts = np.asarray(body.GetFaceVertexCountsAttr().Get() or [])
    idx = np.asarray(body.GetFaceVertexIndicesAttr().Get() or [])
    if counts.sum() != len(idx) or (len(idx) and (idx.min() < 0 or idx.max() >= len(points))):
        err("body_topology", body_prim.GetPath(), "face counts and indices do not describe a valid mesh")
    if points[:, 2].min() < -0.02:
        warn("below_floor", body_prim.GetPath(), "body goes below Z = 0; rest pose should stand on the floor")

    proxy = stage.GetPrimAtPath(rp.AppendPath(f"{C.GEO}/{C.BODY}{C.PROXY_SUFFIX}"))
    if not proxy or not proxy.GetAttribute(f"{C.IO}:collider").Get():
        warn("no_proxy", rp, f"no {C.BODY}{C.PROXY_SUFFIX} tagged {C.IO}:collider; Orrun FX cannot collide with it")

    # skeleton and skinning
    skel_prim = stage.GetPrimAtPath(rp.AppendPath(C.SKEL))
    joints: list[str] = []
    names: list[str] = []
    if not skel_prim or not skel_prim.IsA(UsdSkel.Skeleton):
        err("no_skeleton", rp, f"missing Skeleton {C.SKEL}")
    else:
        skel = UsdSkel.Skeleton(skel_prim)
        joints = list(skel.GetJointsAttr().Get() or [])
        ok, why = UsdSkel.Topology(joints).Validate()
        if not ok:
            err("skeleton_topology", skel_prim.GetPath(), why)
        names = list(skel_prim.GetAttribute(f"{C.IO}:jointNames").Get() or [])
        if len(names) != len(joints):
            err("joint_names", skel_prim.GetPath(), f"{C.IO}:jointNames must list one name per joint")
        model = root.GetAttribute(C.BODY_MODEL).Get()
        if model not in C.BODY_MODELS:
            err("body_model", rp, f"{C.BODY_MODEL} must be one of {', '.join(C.BODY_MODELS)}")
        reference = set(anny_joint_names()) if model == "anny" else None
        unknown = [n for n in names if reference is not None and n not in reference]
        if unknown:
            warn(
                "non_anny_joints",
                skel_prim.GetPath(),
                f"{len(unknown)} joints are not Anny joints (fine for creatures): {', '.join(unknown[:5])}",
            )
        for attr in ("bindTransforms", "restTransforms"):
            v = skel_prim.GetAttribute(attr).Get()
            if v is None or len(v) != len(joints):
                err("skeleton_transforms", skel_prim.GetPath(), f"{attr} must have one matrix per joint")
        binding = UsdSkel.BindingAPI(body_prim)
        ji, jw = binding.GetJointIndicesPrimvar(), binding.GetJointWeightsPrimvar()
        if ji and ji.Get() is not None:
            k = ji.GetElementSize()
            ind = np.asarray(ji.Get()).reshape(-1, k)
            wts = np.asarray(jw.Get()).reshape(-1, k)
            if k > C.MAX_INFLUENCES:
                err("too_many_influences", body_prim.GetPath(), f"{k} influences, at most {C.MAX_INFLUENCES}")
            if len(ind) != len(points) or wts.shape != ind.shape:
                err("skin_size", body_prim.GetPath(), "skin weights must have one row per body point")
            else:
                if ind.min() < 0 or ind.max() >= len(joints):
                    err("skin_index", body_prim.GetPath(), "joint index out of range")
                bad = np.abs(wts.sum(1) - 1) > 1e-3
                if bad.any():
                    err("skin_weights", body_prim.GetPath(), f"{int(bad.sum())} points have weights not summing to 1")
        else:
            warn("unskinned", body_prim.GetPath(), "body has no skin weights")

    # anatomy
    jset = set(names)
    muscles = stage.GetPrimAtPath(rp.AppendPath(f"{C.ANATOMY}/{C.MUSCLES}"))
    if muscles:
        path_to_name = dict(zip(joints, names, strict=False))
        for m in muscles.GetChildren():
            a = f"{C.NS}:muscle"
            o, i = m.GetAttribute(f"{a}:origin").Get(), m.GetAttribute(f"{a}:insertion").Get()
            for end, j in (("origin", o), ("insertion", i)):
                if j not in path_to_name:
                    err("muscle_joint", m.GetPath(), f"{end} {j!r} is not a joint of the skeleton")
            if o == i:
                err("muscle_span", m.GetPath(), "origin and insertion are on the same joint, so it moves nothing")
            prof = m.GetAttribute(f"{a}:profile").Get()
            if prof not in PROFILES:
                err("muscle_profile", m.GetPath(), f"unknown profile {prof!r}")
            radii = np.asarray(m.GetAttribute(f"{a}:radii").Get() or [])
            if len(radii) == 0 or (radii <= 0).any():
                err("muscle_radii", m.GetPath(), "radii must be positive")
            vol = m.GetAttribute(f"{a}:restVolume").Get()
            if vol is None or not vol > 0:
                err("muscle_volume", m.GetPath(), "restVolume must be positive")
    elif jset:
        warn("no_muscles", rp, "no muscles; the body will deform by skinning only")
    fat = body_prim.GetAttribute(C.FAT_THICKNESS).Get()
    if fat is not None:
        fat = np.asarray(fat)
        if len(fat) != len(points) or (fat < 0).any():
            err("fat_thickness", body_prim.GetPath(), "fat thickness must be one non-negative value per point")

    # anatomy rules (structural for every body, population data for humans)
    if not any(i.severity == "error" for i in out):
        from .anatomy_rules import check_character
        from .package import read_character

        try:
            ch = read_character(stage)
        except Exception as e:  # malformed anatomy that the checks above did not catch
            err("anatomy_unreadable", rp, f"cannot read the anatomy: {e}")
        else:
            out.extend(check_character(ch))

    # splats
    for name, kernel in ((C.SKIN_SPLATS, C.KERNEL_SURFEL), (C.FUZZ_SPLATS, C.KERNEL_GAUSSIAN)):
        sp = stage.GetPrimAtPath(rp.AppendPath(f"{C.SPLATS}/{name}"))
        if sp:
            _check_splats(stage, sp, name, kernel, points, err, warn)
    return out


def _check_splats(stage, sp, name, kernel, points, err, warn):
    try:
        s, rest = read_splats(stage, name)
    except Exception as e:  # missing or malformed primvars
        err("splat_binding", sp.GetPath(), f"cannot read splat binding: {e}")
        return
    if s.kernel != kernel:
        err("splat_kernel", sp.GetPath(), f"{name} splats must use the {kernel} kernel, not {s.kernel}")
    if kernel == C.KERNEL_SURFEL and not sp.HasAPI(UsdVol.ParticleFieldKernelGaussianSurfletAPI):
        err("splat_kernel", sp.GetPath(), "skin surfels must apply ParticleFieldKernelGaussianSurfletAPI")
    if isinstance(s, SheetSplats):
        _check_sheet_splats(stage, sp, s, rest, err, warn)
        return
    n = len(s)
    arrays = [
        ("barycentric", s.barycentric),
        ("offset", s.offset),
        ("localOrientation", s.local_orientation),
        ("localScale", s.local_scale),
        ("opacity", s.opacity),
        ("albedo", s.albedo),
        ("roughness", s.roughness),
        ("specular", s.specular),
        ("normal", s.normal),
    ]
    wrong = [k for k, v in arrays if v is not None and len(v) != n]
    if wrong:
        err("splat_sizes", sp.GetPath(), f"arrays disagree with {n} splats: {', '.join(wrong)}")
        return
    if n == 0:
        warn("no_splats", sp.GetPath(), "splat prim is empty")
        return
    if s.triangle.min() < 0 or s.triangle.max() >= len(points):
        err("splat_triangle", sp.GetPath(), "binding triangle index out of range")
        return
    if (s.barycentric < -1e-4).any() or (np.abs(s.barycentric.sum(1) - 1) > 1e-4).any():
        err("splat_barycentric", sp.GetPath(), "barycentric coordinates must be >= 0 and sum to 1")
    if kernel == C.KERNEL_SURFEL:
        if (s.local_scale[:, :2] <= 0).any() or (s.local_scale[:, 2] != 0).any():
            err("splat_scale", sp.GetPath(), "surfel scales must be positive in x and y and exactly 0 in z")
    elif (s.local_scale <= 0).any():
        err("splat_scale", sp.GetPath(), "scales must be positive standard deviations in metres")
    if (s.opacity < 0).any() or (s.opacity > 1).any():
        err("splat_opacity", sp.GetPath(), "opacity must be linear 0..1")
    if (np.abs(np.linalg.norm(s.local_orientation, axis=1) - 1) > 1e-3).any():
        err("splat_orientation", sp.GetPath(), "orientations must be unit quaternions")
    if s.normal is not None and (np.abs(np.linalg.norm(s.normal, axis=1) - 1) > 1e-3).any():
        err("splat_normal", sp.GetPath(), "normals must be unit vectors in the triangle frame")
    for label, arr in (("roughness", s.roughness), ("specular", s.specular)):
        if arr is not None and ((arr < 0).any() or (arr > 1).any()):
            err(f"splat_{label}", sp.GetPath(), f"{label} must be 0..1")
    if (s.albedo < 0).any() or (s.albedo > 1).any():
        warn("albedo_range", sp.GetPath(), "albedo outside 0..1; check it is reflectance, not lit colour")
    pos = np.asarray(sp.GetAttribute("positions").Get(), np.float64)
    expect, _, _ = rest_world(rest, s)
    if len(pos) != n or np.abs(pos - expect).max() > 1e-4:
        err("splat_rest_mismatch", sp.GetPath(), "rest positions do not match the binding on the body")


def _check_sheet_splats(stage, sp, s: SheetSplats, rest, err, warn):
    """v0.2 sheet binding: particle ids in range, weights sum to 1, rest positions agree, the sheet is sane."""
    path = sp.GetPath()
    sheet = read_sheet(stage)
    P = len(rest)
    n = len(s)
    arrays = [
        ("weights", s.weights),
        ("restDelta", s.rest_delta),
        ("restOrientation", s.rest_orientation),
        ("localScale", s.local_scale),
        ("opacity", s.opacity),
        ("albedo", s.albedo),
        ("roughness", s.roughness),
        ("specular", s.specular),
    ]
    wrong = [k for k, v in arrays if v is not None and len(v) != n]
    if wrong:
        err("splat_sizes", path, f"arrays disagree with {n} splats: {', '.join(wrong)}")
        return
    if n == 0:
        warn("no_splats", path, "splat prim is empty")
        return
    if s.particles.min() < 0 or s.particles.max() >= P:
        err("splat_particle", path, "binding particle index out of range")
        return
    if (s.weights < -1e-6).any() or (np.abs(s.weights.sum(1) - 1) > 1e-4).any():
        err("splat_weights", path, "particle weights must be >= 0 and sum to 1")
    if (s.local_scale[:, :2] <= 0).any() or (s.local_scale[:, 2] != 0).any():
        err("splat_scale", path, "surfel scales must be positive in x and y and exactly 0 in z")
    if (s.opacity < 0).any() or (s.opacity > 1).any():
        err("splat_opacity", path, "opacity must be linear 0..1")
    if (np.abs(np.linalg.norm(s.rest_orientation, axis=1) - 1) > 1e-3).any():
        err("splat_orientation", path, "orientations must be unit quaternions")
    pos = np.asarray(sp.GetAttribute("positions").Get(), np.float64)
    expect, _, _ = sheet_rest_world(sheet, s)
    if len(pos) != n or np.abs(pos - expect).max() > 1e-4:
        err("splat_rest_mismatch", path, "rest positions do not match the binding on the skin sheet")
    sh_path = path.GetParentPath().GetParentPath().AppendPath(f"{C.GEO}/{C.SKIN_SHEET}")
    if len(sheet.rest_normals) != P or (np.abs(np.linalg.norm(sheet.rest_normals, axis=1) - 1) > 1e-3).any():
        err("sheet_normals", sh_path, "every sheet particle needs a unit rest normal")
    e = sheet.edges
    if len(e) == 0:
        err("sheet_edges", sh_path, "the skin sheet has no edges")
    elif e.min() < 0 or e.max() >= P or (e[:, 0] == e[:, 1]).any():
        err("sheet_edges", sh_path, "sheet edges must join two different, existing particles")
    if (np.abs(sheet.joint_weights.sum(1) - 1) > 1e-3).any():
        err("sheet_weights", sh_path, "sheet anchor skin weights must sum to 1")
    if sheet.fat_depth is not None and len(sheet.fat_depth) != P:
        err("sheet_fat_depth", sh_path, "fatDepth needs one value per particle")


def validate_path(path) -> list[Issue]:
    try:
        stage = Usd.Stage.Open(str(path))
    except Exception:
        stage = None
    if stage is None:
        return [Issue("open_failed", "error", "/", f"cannot open {path}")]
    return validate_stage(stage)

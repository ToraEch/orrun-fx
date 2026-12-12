# SPDX-License-Identifier: GPL-3.0-or-later
"""Write a character's posed polygon skin as a USD cache that Orrun FX and Blender read.

Layout (metres, Z up, ``timeCodesPerSecond`` = fps; binary ``.usdc`` for speed, ``.usda`` for tests):

```
/World                                   default prim
  /World/<Name>                          Xform, kind "character"
    Skin                                 Mesh: points per frame, fixed topology, face-varying UVs "st";
                                         orrunfx:collider = true (cloth collides with it),
                                         insideout:collider = true (older readers), orrunfx:role = "skin"
    Implants/<part>                      Xform per frame (rigid on a joint)
      <part>                             Mesh: rest-pose geometry, orrunfx:role = "implant"
  /World/Cameras/<name>                  optional cameras
```

Next to the cache, ``<stem>.look.json`` says how to shade it (skin texture paths with
``<UDIM>``, subsurface radii, implant metals); ``orrunfx-blender`` builds its materials from
it. A ``UsdPreviewSurface`` with the albedo texture is bound too, so any USD viewer shows
the colour.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

# Jensen et al. 2001 skin1 diffuse mean free path (mm), as the splat film look and the Cycles reference use
SKIN_DMFP_MM = (3.67, 1.37, 0.68)


def _pxr():
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

    return Gf, Sdf, Usd, UsdGeom, UsdShade, Vt


class MeshCacheWriter:
    """Write frames one at a time: ``add_frame(frame, skin_points, implants={name: 4x4})``,
    then ``close()`` (or use as a context manager)."""

    def __init__(
        self,
        path: str | Path,
        name: str,
        tris: np.ndarray,
        rest: np.ndarray,
        uv: np.ndarray | None = None,
        fps: float = 24.0,
        look: dict | None = None,
    ):
        Gf, Sdf, Usd, UsdGeom, UsdShade, Vt = _pxr()
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            self.path.unlink()
        self.stage = Usd.Stage.CreateNew(str(self.path))
        st = self.stage
        UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(st, 1.0)
        st.SetTimeCodesPerSecond(fps)
        st.SetFramesPerSecond(fps)
        world = UsdGeom.Xform.Define(st, "/World")
        st.SetDefaultPrim(world.GetPrim())
        from .package import prim_name

        self.name = prim_name(name)
        self.root = f"/World/{self.name}"
        rootx = UsdGeom.Xform.Define(st, self.root)
        Usd.ModelAPI(rootx.GetPrim()).SetKind("component")
        rootx.GetPrim().CreateAttribute("orrunfx:kind", Sdf.ValueTypeNames.String).Set("character")
        mesh = UsdGeom.Mesh.Define(st, f"{self.root}/Skin")
        tris = np.asarray(tris, np.int64)
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(tris), 3, np.int32)))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(tris.ravel().astype(np.int32)))
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateOrientationAttr(UsdGeom.Tokens.rightHanded)
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(rest, np.float32)))  # default = rest pose
        p = mesh.GetPrim()
        for attr, typ, val in (
            ("orrunfx:collider", Sdf.ValueTypeNames.Bool, True),
            ("insideout:collider", Sdf.ValueTypeNames.Bool, True),
            ("orrunfx:role", Sdf.ValueTypeNames.String, "skin"),
        ):
            p.CreateAttribute(attr, typ).Set(val)
        if uv is not None:
            pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
            )
            pv.Set(Vt.Vec2fArray.FromNumpy(np.asarray(uv, np.float32).reshape(-1, 2)))
        self.mesh = mesh
        self.points_attr = mesh.GetPointsAttr()
        self.extent_attr = mesh.CreateExtentAttr()
        self.implants: dict[str, object] = {}
        self.cameras: dict[str, object] = {}
        self.frames: list[int] = []
        self.write_s: list[float] = []
        self.look = dict(look or {})
        self.look.setdefault("skin", {})
        self.look["skin"].setdefault("sss_radius_mm", list(SKIN_DMFP_MM))
        self.look["skin"].setdefault("ior", 1.4)
        self.look["skin"].setdefault("roughness", 0.5)
        self.look["skin"].setdefault("specular", 0.5)
        self.look.setdefault("implants", {})
        if self.look["skin"].get("albedo"):
            self._preview_surface(self.look["skin"]["albedo"])

    def _rel(self, p: str) -> str:
        try:
            return os.path.relpath(p, self.path.parent).replace(os.sep, "/")
        except ValueError:  # another drive on Windows
            return str(p)

    def _preview_surface(self, albedo: str) -> None:
        Gf, Sdf, Usd, UsdGeom, UsdShade, Vt = _pxr()
        st = self.stage
        mat = UsdShade.Material.Define(st, f"{self.root}/Looks/Skin")
        sh = UsdShade.Shader.Define(st, f"{self.root}/Looks/Skin/Surface")
        sh.CreateIdAttr("UsdPreviewSurface")
        r = self.look["skin"]["roughness"]
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.5 if isinstance(r, str) else float(r))
        reader = UsdShade.Shader.Define(st, f"{self.root}/Looks/Skin/st")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tex = UsdShade.Shader.Define(st, f"{self.root}/Looks/Skin/Albedo")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set("./" + self._rel(albedo))  # "./": relative to this layer
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        rgb = tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(rgb)
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(self.mesh.GetPrim()).Bind(mat)

    def add_implant(self, part: str, points: np.ndarray, tris: np.ndarray, metal: dict | None = None) -> None:
        """A rigid part: rest-pose geometry; its transform is set per frame in ``add_frame``."""
        Gf, Sdf, Usd, UsdGeom, UsdShade, Vt = _pxr()
        from .package import prim_name

        nm = prim_name(part)
        x = UsdGeom.Xform.Define(self.stage, f"{self.root}/Implants/{nm}")
        op = x.AddTransformOp()
        m = UsdGeom.Mesh.Define(self.stage, f"{self.root}/Implants/{nm}/{nm}")  # importers name the object after it
        tris = np.asarray(tris, np.int64)
        m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(tris), 3, np.int32)))
        m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(tris.ravel().astype(np.int32)))
        m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(points, np.float32)))
        m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        m.GetPrim().CreateAttribute("orrunfx:role", Sdf.ValueTypeNames.String).Set("implant")
        self.implants[nm] = op
        self.look["implants"][nm] = {
            "base_color": [0.56, 0.57, 0.58],
            "metallic": 1.0,
            "roughness": 0.22,
            **(metal or {}),
        }

    def add_camera(self, name: str, world_from_camera: np.ndarray, vertical_fov_deg: float, aspect: float) -> None:
        """A camera looking down its local -Z with +Y up (USD and Blender convention)."""
        Gf, Sdf, Usd, UsdGeom, UsdShade, Vt = _pxr()
        from .package import prim_name

        cam = UsdGeom.Camera.Define(self.stage, f"/World/Cameras/{prim_name(name)}")
        v_ap = 24.0
        cam.CreateVerticalApertureAttr(v_ap)
        cam.CreateHorizontalApertureAttr(v_ap * aspect)
        cam.CreateFocalLengthAttr(0.5 * v_ap / np.tan(np.radians(vertical_fov_deg) / 2))
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 1000.0))
        M = np.asarray(world_from_camera, np.float64)
        op = cam.AddTransformOp()
        op.Set(Gf.Matrix4d(M.T.tolist()))  # USD matrices are row-vector
        self.cameras[prim_name(name)] = op

    def add_frame(
        self,
        frame: int,
        skin_points: np.ndarray,
        implants: dict[str, np.ndarray] | None = None,
        cameras: dict[str, np.ndarray] | None = None,
    ) -> float:
        """Write one frame (implant and camera transforms optional); returns the seconds it took."""
        Gf, Sdf, Usd, UsdGeom, UsdShade, Vt = _pxr()
        t = time.perf_counter()
        tc = Usd.TimeCode(float(frame))
        p = np.asarray(skin_points, np.float32)
        self.points_attr.Set(Vt.Vec3fArray.FromNumpy(p), tc)
        lo, hi = p.min(0), p.max(0)
        self.extent_attr.Set(Vt.Vec3fArray.FromNumpy(np.stack([lo, hi])), tc)
        for nm, M in (implants or {}).items():
            from .package import prim_name

            self.implants[prim_name(nm)].Set(Gf.Matrix4d(np.asarray(M, np.float64).T.tolist()), tc)
        for nm, M in (cameras or {}).items():
            from .package import prim_name

            self.cameras[prim_name(nm)].Set(Gf.Matrix4d(np.asarray(M, np.float64).T.tolist()), tc)
        self.frames.append(int(frame))
        dt = time.perf_counter() - t
        self.write_s.append(dt)
        return dt

    def close(self) -> dict:
        t = time.perf_counter()
        if self.frames:
            self.stage.SetStartTimeCode(min(self.frames))
            self.stage.SetEndTimeCode(max(self.frames))
        self.stage.GetRootLayer().Save()
        save_s = time.perf_counter() - t
        look = json.loads(json.dumps(self.look))
        for k in ("albedo", "roughness", "specular"):
            if look["skin"].get(k) and isinstance(look["skin"][k], str):
                look["skin"][k] = self._rel(look["skin"][k])
        look_path = look_json_path(self.path)
        look_path.write_text(json.dumps(look, indent=1))
        n = max(len(self.frames), 1)
        return {
            "path": str(self.path),
            "look": str(look_path),
            "frames": len(self.frames),
            "mean_write_s": round(float(np.mean(self.write_s)) if self.write_s else 0.0, 4),
            "max_write_s": round(float(np.max(self.write_s)) if self.write_s else 0.0, 4),
            "save_s": round(save_s, 3),
            "per_frame_with_save_s": round((sum(self.write_s) + save_s) / n, 4),
            "bytes": self.path.stat().st_size,
        }

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if exc[0] is None:
            self.close()


def look_json_path(cache: str | Path) -> Path:
    c = Path(cache)
    return c.with_name(c.stem + ".look.json")

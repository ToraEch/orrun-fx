# SPDX-License-Identifier: GPL-3.0-or-later
"""The 3D viewport on Vulkan (Slang): the app's view of the scene, drawn in one GPU frame.

Same data API and controls as the GL and software viewports (``ViewportControls``): ``set_scene``,
``set_snapshot``, the view modes, tools, handles and picking. Every frame is recorded into the process's render
device (``VkSurfaceWidget``) and shown on a native swapchain, or read back where there is none:

- the raster layer (``raster.Raster``): backdrop, ground grid, rigid boxes and broken pieces, sheets, characters
  and cloth, splats, particles, smoke and debris, the displayed node's mesh, its wires and points, handles,
  selection, seams and arrangement points, in each view mode's look (Solid with Studio / MatCap / Flat, Wire,
  X-ray, Heatmap, Color, Debug);
- field nodes traced from their brick stores in every mode (``shaders/field_view.slang``, the GL field pass's march);
- 2D overlays (Compare's labels, Shader Check's names, the field tool's live dimensions) painted into one layer
  and composited in the same frame: Qt can't draw over the native window.

Nothing here talks to OpenGL; ``gl_field`` provides only the CPU side (baking and packing brick stores).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont

from .. import character_view as CV
from .. import cloth_view as ClothV
from .. import geo_overlay as O
from .. import matcap as MC
from .. import shader_check as SC
from .. import view_modes as VM
from ..stage.selection import sel_colour
from ..theme import TOKENS
from ..ui_results import UiResults
from ..viewport import OrbitCamera, ViewportControls, quat_to_matrix
from .geometry import CUBE_EDGES, cube, look_at, perspective
from .raster import OPAQUE, State, make_targets

if TYPE_CHECKING:
    from .raster import Raster
from .surface import VkSurfaceWidget

LIGHT = (0.35, -0.5, 0.8)  # Solid and Debug: a fixed studio light
GHOST_VEIL = 0.78  # onion-skin skins: how much of the scene shows through
SHEET_METAL = (0.62, 0.64, 0.68)
def _gamma(rgb) -> tuple:
    """A linear colour as the display colour the shaders take (they linearise it again for Lit)."""
    return tuple(float(c) ** (1 / 2.2) for c in rgb[:3])


MOTTLE_SCALE = 0.03  # m: Lit's colour mottling of MPM surfaces (sand's damp and dry patches, mud's wet sheen)
MOTTLE_AMOUNT = 0.5  # how far towards the material's second colour the mottling goes
WOOD_CUT = (0.80, 0.64, 0.44)


def _rgb(token: str) -> tuple[float, float, float]:
    c = QColor(TOKENS[token])
    return c.redF(), c.greenF(), c.blueF()


class VulkanViewport(ViewportControls, VkSurfaceWidget):
    """Drop-in replacement for the GL viewport, drawn with Vulkan."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.textures, self.texture_budget = "auto", 2048 << 20  # Preferences > Viewport > Surface Textures
        self.film_preview = True  # Preferences > Viewport > Film Preview When Still
        self._bake_results = UiResults(self, "texture-bakes")  # background neural bakes report through it
        self.setMinimumSize(320, 240)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.camera = OrbitCamera()
        self.snapshot = None
        self.scene = None
        self.selected: str | None = None
        self._init_controls()
        self.ready = True  # the device is made with the first frame; a failure there falls back (make_viewport)
        self.error: str | None = None
        self.film = True  # Lit: the film pass (film.py), made with the first Lit frame
        self._film_pass = None
        self._gas_vol_pass = None
        self._rendered = None  # rendered.RenderedView while Rendered shows (Orrun Render's path tracing)
        self._look = None
        self._film = None  # (program, roughness, metallic, linear base) while the Lit pass draws the scene
        self.field_pass = True  # the field view traces bricks on this GPU (gl_field's packing on the CPU)
        self._drag = None
        self._raster: Raster | None = None
        self._targets: tuple | None = None
        self._normals: dict = {}
        self._cube = cube()
        self._sphere = SC.uv_sphere()
        self._mesh_state = OPAQUE
        self._edges_only = False
        self._veil_flat = False
        self._veil = 0.0
        self._overlay_tex = None
        self.film_look = {"msaa": 4, "shadow_size": 2048}

    # -- the data API (same as the other viewports) ----------------------------------------------------------------
    def set_scene(self, scene) -> None:
        self.scene = scene
        if scene is not None and scene.tank is not None:
            if self.camera.frame(scene.tank.lo, scene.tank.hi):
                self._framed()
        self.update()

    def set_snapshot(self, snap) -> None:
        self.snapshot = snap
        self.update_compare_labels()
        self.update()

    def resizeEvent(self, e):  # noqa: N802
        super().resizeEvent(e)
        self.update_compare_labels()

    def set_film_quality(self, msaa: int | None = None, shadow: int | None = None) -> None:
        """Preferences > Viewport: MSAA samples and shadow map size for Lit."""
        if msaa is not None:
            self.film_look["msaa"] = int(msaa)
        if shadow is not None:
            self.film_look["shadow_size"] = int(shadow)
        self.update()

    def set_textures(self, textures: str, budget: int | None = None) -> None:
        """Preferences > Viewport: Rendered's surface texture tier ("auto", "full" or "neural") and the bytes of
        texel tiles auto allows before it goes neural."""
        if textures not in ("auto", "full", "neural"):
            raise ValueError(f"textures={textures!r}: one of auto, full, neural")
        self.textures, self.texture_budget = textures, budget
        if self._rendered is not None:
            self._rendered.set_textures(textures, budget)
        self.update()

    def set_film_preview(self, on: bool) -> None:
        """Preferences > Viewport: a still Rendered view refines into film mode's denoised picture."""
        self.film_preview = bool(on)
        if self._rendered is not None:
            self._rendered.set_film_preview(self.film_preview)
        self.update()

    def update_compare_labels(self) -> None:
        """Compare's labels are drawn in the frame's 2D layer (no Qt widgets over the native window)."""
        self.update()

    def device_lost(self) -> None:
        self._film_pass = None
        self._gas_vol_pass = None
        self._rendered = None
        self._raster = None
        self._targets = None
        self._overlay_tex = None
        self._text = None
        self._fx_tmp = self._fx_kernel = None

    # -- the frame -----------------------------------------------------------------------------------------------
    @property
    def raster(self) -> Raster:
        """The raster passes (made by the first frame; every draw helper runs inside a frame)."""
        assert self._raster is not None, "drawn outside a frame"
        return self._raster

    @property
    def targets(self) -> tuple:
        """This frame's (colour, normal, depth) targets."""
        assert self._targets is not None, "drawn outside a frame"
        return self._targets

    def encode_frame(self, enc, width: int, height: int):
        from .raster import Raster

        if self._raster is None:
            self._raster = Raster(self.device)
        R = self.raster
        if self._targets is None or (self._targets[0].width, self._targets[0].height) != (width, height):
            self._targets = make_targets(self.device, width, height)
        col, nrm, dep = self._targets
        R.begin(enc, col, nrm, dep)
        self._frame_scale = width / max(1, self.width())  # device pixels per logical pixel in this frame
        if self.shading == "rendered" and self._paint_rendered(enc, width, height):
            R.end()
            self._paint_2d(enc, col, width)
            return col
        for x0, w, what in self.views():  # one view, or two side by side in Compare (same camera)
            px0 = round(x0 * self._frame_scale)
            pw = max(1, round(w * self._frame_scale))
            R.set_viewport(px0, pw)
            if self.shading == "lit":
                self._paint_lit(enc, px0, pw, height, what)
                continue
            vp, eye = self._paint_opaque(pw, height, what)
            if self.shading == "solid" and (self.cavity or self.outline):
                self._solid_fx(enc, px0, pw, height)
            self._paint_grid()  # under the smoke: the gas composites over the floor's grid
            self._gas_flat(enc, px0, pw, height)
            self._paint_overlays(vp, eye, pw, height)
        R.set_viewport(0, width)
        R.end()
        self._paint_2d(enc, col, width)
        self._last_raster = R
        return col

    def frame_done(self, ms: float) -> None:
        if self._raster is not None:
            self.raster.frame_done()
        if self._rendered is not None and self.shading == "rendered":
            self._rendered.frame_done(ms)
        self.painted()

    def render_to_image(self, width=None, height=None, chrome: bool = False):
        self._picture = True  # a picture asked for: Rendered builds a changed scene now instead of in the background
        try:
            img = super().render_to_image(width, height, chrome)
        finally:
            self._picture = False
        if self._raster is not None:
            self.raster.frame_done()
        return img

    def _camera(self, w, h):
        cam = self.camera
        eye = cam.eye()
        near, far = max(cam.distance * 0.01, 1e-3), cam.distance * 50
        return eye, look_at(eye, cam.target), perspective(cam.fov, w / h, near, far), near, far

    def _solid_fx(self, enc, x0: int, w: int, h: int) -> None:
        """Solid's cavity and outline (shaders/solid_fx.slang) over this view's opaque scene: the raster pass is
        ended, the frame run through the pass, and begun again loading what is there."""
        import slangpy as spy

        from .raster import SHADERS

        R = self.raster
        col, nrm, dep = self.targets
        R.end()
        tmp = getattr(self, "_fx_tmp", None)
        if tmp is None or (tmp.width, tmp.height) != (col.width, col.height):
            U = spy.TextureUsage
            tmp = self._fx_tmp = self.device.create_texture(
                format=col.format, width=col.width, height=col.height,
                usage=U.unordered_access | U.shader_resource | U.copy_source | U.copy_destination | U.render_target)
        kernel = getattr(self, "_fx_kernel", None)
        if kernel is None:
            prog = self.device.load_program(str(SHADERS / "solid_fx.slang"), ["solid_fx"])
            kernel = self._fx_kernel = (self.device.create_compute_kernel(prog), prog)
        enc.blit(tmp, col)
        cam = self.camera
        with enc.begin_compute_pass() as cp:
            cur = spy.ShaderCursor(cp.bind_pipeline(kernel[0].pipeline))
            x = cur["X"]
            for k, v in {"color": col, "normal": nrm, "depth": dep, "dst": tmp, "view": spy.int4(x0, 0, w, h),
                         "outline_color": spy.float4(*_rgb("vp.outline"), 0.85),
                         "px": float(getattr(self, "_frame_scale", 1.0)), "near": max(cam.distance * 0.01, 1e-3),
                         "far": cam.distance * 50, "cavity": int(bool(self.cavity)), "ridge": float(self.cavity_ridge),
                         "valley": float(self.cavity_valley), "outline": int(bool(self.outline)), "pad": 0.0}.items():
                x[k] = v
            cp.dispatch([w, h, 1])
        enc.blit(col, tmp)
        R.begin(enc, col, nrm, dep, load=True)
        R.set_viewport(x0, w)

    def _lighting(self) -> int:
        mode = {"studio": 0, "matcap": 1, "flat": 2}.get(self.solid_light, 0) if self.shading == "solid" else 0
        if self.shading in ("wire", "color"):
            mode = 2
        return mode

    def _paint_opaque(self, w, h, what):
        """Backdrop and everything solid; returns (view-projection, eye) for the overlays."""
        R = self.raster
        eye, view, proj, _, _ = self._camera(w, h)
        lighting = self._lighting()
        if lighting == 1:
            R.matcap(self.matcap, MC.image(self.matcap))
        R.set_camera(view, proj, eye, LIGHT, lighting=lighting, tint=1.0 if self.matcap_tint else 0.0,
                     heat=VM.VIRIDIS)
        vp = R.view_proj
        self._vp, self._view_px = vp, (w, h)
        R.backdrop(_rgb("vp.top"), _rgb("vp.bottom"))
        light = np.array(LIGHT)
        mode = self.shading
        if mode == "xray":
            see = State(blend=True, depth_test=False, depth_write=False)
            try:
                self._edges_only = True
                self._mesh_state = State(blend=True, depth_test=False, depth_write=False, wire=True)
                self._set_veil(1.0 - VM.XRAY_EDGE_ALPHA, flat=True)
                self._paint_meshes(vp, eye, light, what)
                self._edges_only = False
                self._mesh_state = see
                self._set_veil(1.0 - VM.XRAY_ALPHA, flat=False)
                self._paint_meshes(vp, eye, light, what)
                self._paint_points(view, proj, vp, eye, light, what)
            finally:
                self._edges_only = False
                self._mesh_state = OPAQUE
                self._set_veil(0.0, flat=False)
        elif mode == "wire":
            try:
                self._edges_only = True
                self._mesh_state = State(wire=True)
                self._paint_meshes(vp, eye, light, what)
            finally:
                self._edges_only = False
                self._mesh_state = OPAQUE
            self._paint_points(view, proj, vp, eye, light, what)
        else:
            self._paint_meshes(vp, eye, light, what)
            self._paint_points(view, proj, vp, eye, light, what)
        return vp, eye

    def _paint_meshes(self, vp, eye, light, what):
        if self.show_bodies:
            self._draw_boxes()
            self._draw_pieces()
            self._draw_joints()
            self._draw_sheets()
        self._draw_characters(what, surfels=False)
        self._draw_cloth()
        self._draw_shader_check()
        self._draw_overlay_faces()
        self._draw_mpm_surfaces()

    def _paint_points(self, view, proj, vp, eye, light, what):
        if self.show_particles:
            self._draw_particles(view, light)
            self._draw_mpm(view, light)
            self._draw_gas(view, light)
        self._draw_sand_grains(view, light)  # (part of the material's look, not its particles)
        if self.show_bodies:
            self._draw_debris(view, light)
        if "surfels" in what:
            self._draw_characters(what, meshes=False)

    def _set_veil(self, veil: float, flat: bool) -> None:
        self._veil, self._veil_flat = veil, flat

    def _colour(self, rgb, kind: str | None = None, name: str | None = None, selected: bool = False,
                dim: float = 1.0):
        """A mesh's colour in the current view mode (the GL view's ``_base``); Lit keeps every object's own."""
        if self._film is not None:
            return rgb
        if self._veil_flat:
            return VM.wire_colour()
        if kind is not None:
            c = self.mode_colour(kind, name)
            if c is not None:
                if selected and self.shading == "heatmap":
                    c = tuple(0.72 * x + 0.28 * a for x, a in zip(c, _rgb("active"), strict=True))
                return tuple(dim * x for x in c)
        return rgb

    def _mesh(self, pos, nrm, idx=None, *, base, state=None, veil=None, keep=None, rough=None, metallic=None,
              linear=False, **kw):
        if self._film is not None:  # Lit: the film's program (shadow depth or PBR) with this surface's material
            prog, st, r0, m0 = self._film
            kw.pop("inside", None)
            self.raster.mesh(pos, nrm, idx, base=base, state=st, keep=keep, prog=prog,
                              extra=(float(rough if rough is not None else r0),
                                     float(metallic if metallic is not None else m0), float(linear), 0.0), **kw)
            return
        st = state or self._mesh_state
        self.raster.mesh(pos, nrm, idx, base=base, veil=self._veil if veil is None else veil, state=st,
                          flat=self._veil_flat, keep=keep, **kw)

    def _vertex_normals(self, key, pts, tris):
        got = self._normals.get(key)
        if got is None or got[0] is not pts:
            got = (pts, CV.vertex_normals(np.ascontiguousarray(pts, np.float32), tris))
            self._normals[key] = got
        return got[1]

    def _paint_grid(self):
        """The floor grid: blended over the opaque scene, depth-tested against it."""
        R, cam = self.raster, self.camera
        if self.show_grid:
            R.grid(cam.target, max(4.0, cam.distance * 4), _rgb("vp.grid"), _rgb("vp.grid.major"),
                   max(1.5, cam.distance * 1.2))

    def _paint_overlays(self, vp, eye, w, h):
        """Tank, selection, wires and handles: blended on top, depth-tested against the opaque scene (the grid is
        drawn before the smoke: _paint_grid)."""
        if self.show_tank:
            self._draw_tank()
        if self.show_bodies:
            self._draw_selection()
        self._draw_ghosts()
        self._draw_overlay_lines()
        self._draw_seam_lines()
        self._draw_arrange_points()
        self._draw_handles()

    # -- lines ---------------------------------------------------------------------------------------------------
    def _lines(self, pts, rgba, depth=True):
        self.raster.lines(np.asarray(pts, np.float32), rgba, width=1.0, depth=depth)

    def _thick(self, pts, rgba, width: float, depth: bool = True, keep=None) -> None:
        pts = np.asarray(pts)
        if len(pts) < 2:
            return
        self.raster.lines(pts, rgba, width=width * getattr(self, "_frame_scale", 1.0), depth=depth, keep=keep)

    def _drop_cached(self, name: str) -> None:
        if self._raster is not None:
            self.raster.drop(name)

    # -- scene draws ---------------------------------------------------------------------------------------------
    def _boxes(self):
        if self.scene is None:
            return []
        out = []
        bodies = self.snapshot.bodies if self.snapshot is not None else None
        for i, b in enumerate(self.scene.rigid_boxes):
            if b.name in self.hidden:
                continue
            xf = bodies[i] if bodies is not None and i < len(bodies) else np.array([*b.position, 0, 0, 0, 1.0])
            m = np.eye(4)
            m[:3, :3] = quat_to_matrix(xf[3:]) * np.array(b.half_extents)
            m[:3, 3] = xf[:3]
            off = self.ghost_offset(b.name)
            if off is not None:
                m[:3, 3] = m[:3, 3] + off
            out.append((b.name, m))
        return out

    def _draw_boxes(self):
        base = _rgb("char.clay" if self._film is not None else "solver.rigid")
        if self._edges_only and self._film is None:  # Wire and X-ray: colliders as their outlines
            alpha = 1.0 if self.shading == "wire" else VM.XRAY_EDGE_ALPHA * 2
            for name, m in self._boxes():
                rgb = self.mode_colour("rigid", name) or VM.wire_colour()
                self._lines(CUBE_EDGES @ m[:3, :3].T + m[:3, 3], (*rgb, alpha))
            return
        v, n = self._cube
        for name, m in self._boxes():
            self._mesh(v, n, base=self._colour(base, "rigid", name), model=m, keep=("cube", (v, n)))

    def _piece_meshes(self, b):
        """A breakable's pieces as one vertex list (each piece's outside then inside faces), once per fracture."""
        from ...destruction.build import break_up, inside_of
        from ...fields.inside import pattern_value

        cache = self.__dict__.setdefault("_pieces", {})
        fr = break_up(b)
        key = (b.name, id(fr), b.inside)
        hit = cache.get(b.name)
        if hit is not None and hit[0] == key:
            return hit[1], fr
        spec = inside_of(b)
        verts, norms, values, ranges, start = [], [], [], [], 0
        for p in fr.pieces:
            counts = []
            for inside in (False, True):
                f = p.faces[p.interior == inside]
                tri = p.vertices[f].reshape(-1, 3)
                n = np.cross(tri[1::3] - tri[0::3], tri[2::3] - tri[0::3])
                n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
                verts.append(tri)
                norms.append(np.repeat(n, 3, axis=0))
                if spec is not None:
                    values.append(pattern_value(spec, tri + p.centre) if inside else np.zeros(len(tri)))
                counts.append(len(tri))
            ranges.append((start, counts[0], counts[1]))
            start += sum(counts)
        entry = (np.concatenate(verts).astype(np.float32), np.concatenate(norms).astype(np.float32),
                 np.concatenate(values).astype(np.float32) if values else None, ranges)
        cache[b.name] = (key, entry)
        return entry, fr

    def _draw_pieces(self):
        if self.scene is None or not getattr(self.scene, "breakables", None):
            return
        bodies = self.snapshot.bodies if self.snapshot is not None else None
        first = sum(1 for b in self.scene.rigid_boxes if b.solver == "rigid")
        outside, inside = _rgb("solver.rigid"), _rgb("text.dim")
        for b in self.scene.breakables:
            if b.solver != "rigid":
                continue
            try:
                (verts, norms, values, ranges), fr = self._piece_meshes(b)
            except (ValueError, KeyError):
                continue
            if b.name not in self.hidden:
                ringed = values is not None and not self._veil_flat
                cut = WOOD_CUT if ringed and '"rings"' in b.inside else inside
                keep = ("pieces:" + b.name, (verts,))
                for p, (start, n_out, n_in) in zip(fr.pieces, ranges, strict=True):
                    k = first + p.index
                    xf = bodies[k] if bodies is not None and k < len(bodies) else np.array([*p.centre, 0, 0, 0, 1.0])
                    m = np.eye(4)
                    m[:3, :3] = quat_to_matrix(xf[3:])
                    m[:3, 3] = xf[:3]
                    self._mesh(verts, norms, base=self._colour(outside, "rigid", b.name), model=m, first=start,
                               count=n_out, keep=keep)
                    if n_in:
                        self._mesh(verts, norms, base=self._colour(cut, "rigid", b.name), model=m,
                                   first=start + n_out, count=n_in,
                                   inside=values if ringed else None,
                                   keep=("pieces-in:" + b.name, (verts,)) if ringed else keep)
            first += len(fr.pieces)

    def _draw_joints(self):
        pts = getattr(self.snapshot, "joints", None) if self.snapshot is not None else None
        if pts is None or not len(pts):
            return
        r = 0.012
        segs = np.concatenate([np.stack([pts - r * e, pts + r * e], axis=1) for e in np.eye(3)]).reshape(-1, 3)
        self._lines(segs, (*_rgb("accent"), 1.0), depth=False)

    def _draw_sheets(self):
        sheets = getattr(self.snapshot, "sheets", None) if self.snapshot is not None else None
        if not sheets:
            return
        for name, (pts, tris) in sheets.items():
            if name in self.hidden:
                continue
            base = SHEET_METAL
            if name == self.selected:
                base = tuple(0.75 * b + 0.25 * a for b, a in zip(base, _rgb("active"), strict=True))
            steel = self._film_material("sheet_steel")
            self._mesh(pts, CV.vertex_normals(np.ascontiguousarray(pts, np.float32), tris), tris,
                       base=self._colour(base, "metal", name, selected=name == self.selected), **steel)

    def _draw_characters(self, what, surfels=True, meshes=True):
        chars = self.characters()
        ghosts = {n for n, c in chars.items() if "surfels" in what and not c.get("surfels") and c.get("mesh")}
        if meshes and ("mesh" in what or ghosts):
            for name, c in chars.items():
                m = c.get("mesh")
                if not m or not len(m["triangles"]) or ("mesh" not in what and name not in ghosts):
                    continue
                pts, tris = m["points"], m["triangles"]
                nrm = self._vertex_normals("char:" + name, pts, tris)
                base = _rgb("char.clay")
                if name in ghosts:
                    base = tuple(0.5 * b for b in base)
                elif name == self.selected:
                    base = tuple(0.75 * b + 0.25 * a for b, a in zip(base, _rgb("active"), strict=True))
                self._mesh(pts, nrm, tris, keep=("char:" + name, (pts, tris)), **self._film_material("clay"),
                           base=self._colour(base, "character", name, selected=name == self.selected,
                                             dim=0.5 if name in ghosts else 1.0))
        if "surfels" in what and surfels:
            mode = self.shading
            for name, c in chars.items():
                flat = self.mode_colour("character", name)
                store = c.get("surfels")
                for block in store.blocks() if store else ():
                    self.raster.surfels(block, override=flat, alpha=VM.XRAY_ALPHA if mode == "xray" else 1.0,
                                         shrink=VM.WIRE_POINT if mode == "wire" else 1.0)

    def _draw_ghosts(self) -> None:
        ghosts = getattr(self, "live_ghosts", None)
        if not ghosts:
            return
        st = State(depth_write=False, cull="back", normals=False, blend=True)
        for i, (token, m) in enumerate(ghosts):
            nrm = self._vertex_normals(("ghost", i), m["points"], m["triangles"])
            self.raster.mesh(m["points"], nrm, m["triangles"], base=_rgb(token), veil=GHOST_VEIL, state=st)

    def _draw_cloth(self):
        from ...look import LIBRARY  # noqa: F401 - Lit's fabric sheen reads it (film pass)

        cloth = self.cloth()
        if not cloth:
            return
        st = self._mesh_state
        if not st.blend and not st.wire and self._film is None:  # garments lie on the skin: pulled towards the eye
            st = State(bias=-4.0, cull=st.cull, depth_test=st.depth_test, depth_write=st.depth_write)
        for name, c in cloth.items():
            pts = np.ascontiguousarray(c["points"], np.float32)
            nrm = self._vertex_normals("cloth:" + name, c["points"], c["triangles"])
            for panel, fabric, ids in c["panels"]:
                tris = np.ascontiguousarray(c["triangles"][ids], np.uint32)
                if not tris.size:
                    continue
                base = ClothV.shade_rgb(fabric)
                if self.cloth_highlight == (name, panel) or (name == self.selected and not panel):
                    base = tuple(0.72 * b + 0.28 * a for b, a in zip(base, _rgb("active"), strict=True))
                    rgb = self._colour(base, "cloth", name, selected=True)
                else:
                    rgb = self._colour(base, "cloth", name)
                self._mesh(pts, nrm, tris, base=rgb, state=st, **self._film_material(fabric, "cotton"))
            for fpts, ftris, frgb in c.get("fasteners", ()):
                if not len(ftris):
                    continue
                fpts = np.ascontiguousarray(fpts, np.float32)
                if self._film is not None:  # the film reads linear colours as they are
                    self._mesh(fpts, CV.vertex_normals(fpts, ftris), ftris, base=frgb, linear=True)
                    continue
                base = tuple(min(1.0, x ** (1 / 2.2)) for x in frgb)
                self._mesh(fpts, CV.vertex_normals(fpts, ftris), ftris, base=self._colour(base, "cloth", name),
                           state=st)

    def _draw_shader_check(self):
        if not self.shader_check:
            return
        from ...look import LIBRARY

        v, n = self._sphere
        for name, c, r in self.shader_spheres():
            m = LIBRARY.get(name)
            if m is None:
                continue
            model = np.eye(4)
            model[:3, :3] *= r
            model[:3, 3] = c
            if self._film is not None:
                self._mesh(v, n, base=m.base_color, model=model, keep=("sphere", (v, n)), rough=m.roughness,
                           metallic=m.metallic, linear=True)
                continue
            self._mesh(v, n, base=tuple(float(x) ** (1 / 2.2) for x in m.base_color), model=model,
                       keep=("sphere", (v, n)))

    def traced_field(self):
        """The LiveField drawn from its bricks right now (every view mode), or None."""
        return self.overlay_field

    def _field_pixel(self) -> float:
        h = self._view_px[1] if hasattr(self, "_view_px") else max(1.0, self.height() * self.devicePixelRatioF())
        return 2.0 * np.tan(0.5 * self.camera.fov) / max(1.0, h)

    def _draw_field(self) -> bool:
        live = self.traced_field()
        if live is None:
            return False
        self._trace(live, _rgb("geo.display"), "geo")
        return True

    def _trace(self, live, display, kind: str, look=None) -> None:
        """Trace one brick store (gl_field.LiveField) in the current view mode, or through the film program."""
        from ..gl_field import grid_step

        R, pixel, mode = self.raster, self._field_pixel(), self.shading
        step = grid_step(live)
        if self._film is not None:
            prog, st = self._film[0], self._film[1]
            if prog == "depth":
                ext = float(np.max(np.asarray(live.hi) - np.asarray(live.lo)))
                R.field(live, base=display, pixel=2.0 * ext / max(1, self._film_pass.shadow_n if self._film_pass is not None else 1), mode=4,
                        grid_step=step, state=st, ortho_dir=self._shadow_dir)
            else:
                R.field(live, base=display, pixel=pixel, mode=3, grid_step=step, state=State(normals=False), look=look)
            return
        if mode == "xray":
            if self._edges_only:
                return  # one pass draws every layer and its lines
            R.field(live, base=self.mode_colour(kind) or display, pixel=pixel, mode=2, line=VM.wire_colour(),
                    alpha=VM.XRAY_ALPHA, edge_alpha=min(1.0, 2.0 * VM.XRAY_EDGE_ALPHA), grid_step=step,
                    state=State(blend=True, depth_test=False, depth_write=False))
        elif mode == "wire":
            R.field(live, base=display, pixel=pixel, mode=1, line=self.mode_colour(kind) or VM.wire_colour(),
                    edge_alpha=0.3, grid_step=step)
        else:
            R.field(live, base=self.mode_colour(kind) or display, pixel=pixel, grid_step=step)

    def mpm_lives(self) -> list:
        """[(LiveField, colour)] of each shown MPM body's surface (sand, snow, mud as bricks), packed once per frame."""
        from ..gl_field import LiveField, NoSurface, TooBig, pack

        snap = self.snapshot
        surf = getattr(snap, "mpm_surfaces", None) if snap is not None else None
        if not surf:
            return []
        kept = getattr(self, "_mpm_lives", {})
        out, now = [], {}
        for name, store in surf.items():
            if name in self.hidden:
                continue
            live = kept.get(name)
            if live is None or live.store is not store:
                try:
                    live = LiveField(name, None, store, pack(store), True)
                except (NoSurface, TooBig):
                    continue
            now[name] = live
            out.append((live, self._mpm_look(name)))
        self._mpm_lives = now
        return out

    def _mpm_look(self, name: str) -> tuple:
        """(colour, second colour, roughness) of an MPM body's material (linear RGB)."""
        rec = getattr(self.snapshot, "mpm", {}).get(name)
        if rec is None or len(rec) < 5:
            return (0.7, 0.6, 0.45), (0.5, 0.4, 0.3), 0.5
        return tuple(float(c) for c in rec[2]), tuple(float(c) for c in rec[3]), float(rec[4])

    def _mpm_extra(self, name: str) -> dict:
        """The rest of an MPM body's Lit look (materials.Material: mottle, and snow's F0, micro relief, glints,
        wrap); defaults where the snapshot has none."""
        rec = getattr(self.snapshot, "mpm", {}).get(name)
        extra = rec[5] if rec is not None and len(rec) > 5 and isinstance(rec[5], dict) else {}
        return {"mottle": (MOTTLE_SCALE, MOTTLE_AMOUNT), "f0": 0.0, "micro": (0.0, 0.0), "glints": 0.0,
                "wrap": (0.0, 0.0, 0.0), **extra}

    def _draw_mpm_surfaces(self) -> None:
        """Sand, snow and mud as their surfaces' bricks, each body in its material's colour; Lit adds the
        material's roughness and mottles it towards its second colour. Then sand's render grains over them."""
        for live, (rgb, rgb2, rough) in self.mpm_lives():  # (the shaders take display colours: gamma 2.2)
            c1, c2 = _gamma(rgb), _gamma(rgb2)
            ex = self._mpm_extra(live.node)
            look = (rough, *ex["mottle"][:2], c2, (ex["f0"], ex["micro"][0], ex["glints"], ex["micro"][1]), ex["wrap"])
            self._trace(live, c1, "mpm", look=look if self._film is not None else None)
        if self._film is None:
            return
        prog = self._film[0]
        for pos, radius, rgb, shade, rgb2, rough, f0 in self.sand_grains():
            if prog == "depth":
                self.raster.spheres(pos, None, radius, (0, 0, 0), (0, 0, 0), (0, 0, 1), prog="sphere_shadow",
                                    state=State(bias=2.0))
            else:  # the roughness in the rng slot: sphere_lit_fs reads extra.z (and extra.w: an ice grain's F0,
                # 1 for an opaque one); the shade picks each grain's colour
                self.raster.spheres(pos, shade, radius, _gamma(rgb), _gamma(rgb2), (0, 0, 1), rng=(rough, f0 or 1.0),
                                    prog="sphere_lit", state=State(normals=False))

    def sand_grains(self) -> list:
        """[(points, radius, colour, shades, second colour, roughness)] of each shown body's render grains (sand)."""
        snap = self.snapshot
        grains = getattr(snap, "mpm_grains", None) if snap is not None else None
        if not grains:
            return []
        out = []
        for name, (pos, shade, radius) in grains.items():
            if name in self.hidden or not len(pos):
                continue
            rgb, rgb2, rough = self._mpm_look(name)
            out.append((np.asarray(pos, np.float32), float(radius), rgb, np.asarray(shade, np.float32), rgb2, rough,
                        float(self._mpm_extra(name)["f0"])))
        return out

    def _draw_template_fields(self) -> None:
        from ..gl_field import grid_step

        lives = [t for t in getattr(self, "overlay_template_fields", ()) if t is not None]
        for live in lives:
            self.raster.field(live, base=_rgb("geo.template"), pixel=self._field_pixel(), mode=1,
                               line=_rgb("geo.template"), edge_alpha=0.3, grid_step=grid_step(live),
                               state=State(depth_test=False, depth_write=False))

    def _draw_overlay_faces(self):
        if self._draw_field():
            return
        self.stream_overlay()
        m = self.overlay_display
        if m is None or not len(m.tris):
            self._drop_cached("overlay_faces")
            return
        nrm = O.shading_normals(m)
        display = _rgb("geo.display")
        st = self._mesh_state
        if not st.blend and not st.wire and self._film is None:
            st = State(bias=1.0)  # edges drawn later sit on top of the faces
        count = int(np.asarray(m.tris).size)
        runs = m.material_runs if sum(r[1] for r in m.material_runs) * 3 == count else []
        inside = m.inside if m.inside is not None and len(m.inside) == len(m.points) else None
        keep = ("overlay_faces", (m.points, m.tris, nrm))
        if inside is not None and not self._veil_flat:
            keep = ("overlay_faces_in", (m.points, m.tris, nrm, inside))
        else:
            inside = None
        for first, n, rgb in runs or [(0, count // 3, None)]:
            self._mesh(m.points, nrm, m.tris, base=self._colour(rgb or display, "geo"), state=st, first=3 * first,
                       count=3 * n, inside=inside, keep=keep)

    def _draw_overlay_lines(self):
        self.stream_overlay()
        cross = max(self.camera.distance * 0.012, 1e-4)
        self._draw_template_fields()
        r, g, b = _rgb("geo.template")
        for t in self.overlay_templates:
            for pts in (t.edges, t.boxes, O.crosses(t.crosses, cross)):
                self._thick(pts, (r, g, b, 0.45), 1.0, depth=False)
        snap = self.snapshot
        for seg, rgb in (snap.hair.values() if snap is not None and getattr(snap, "hair", None) else ()):
            eye = self.camera.eye()
            light = np.asarray(eye, float) + np.array([0.6, -0.4, 1.0]) * max(self.camera.distance, 0.1)
            for pts, col in O.shade_fibres(seg, rgb, eye, light):
                self._thick(pts, (*col, 1.0), 1.0)
        m = self.overlay_display
        if m is None or not len(m.edges) or self.traced_field() is not None:
            self._drop_cached("overlay_wires")
        if m is None:
            return
        if len(m.fibres):
            eye = self.camera.eye()
            light = np.asarray(eye, float) + np.array([0.6, -0.4, 1.0]) * max(self.camera.distance, 0.1)
            for pts, col in O.shade_fibres(m.fibres, m.fibre_rgb, eye, light):
                self._thick(pts, (*col, 1.0), 1.0)
        r, g, b = _rgb("geo.wire")
        if self.traced_field() is None:
            self._thick(m.edges, (r, g, b, 0.9), 1.0, keep=("overlay_wires", (m.edges,)))
        r, g, b = _rgb("select")
        fp = getattr(self, "field_preview", None)
        if fp is not None and len(fp) >= 2:
            loop = np.asarray(fp, np.float32)
            self._thick(np.stack([loop, np.roll(loop, -1, axis=0)], 1).reshape(-1, 3), (r, g, b, 1.0), 2.0,
                        depth=False)
        self._thick(self.groom_preview(), (r, g, b, 1.0), 2.5, depth=False)
        self._thick(self.cloth_preview(), (r, g, b, 1.0), 2.0, depth=False)
        r, g, b = _rgb("vp.cursor")
        self._thick(self.groom_cursor(), (r, g, b, 0.9), 1.0, depth=False)
        r, g, b = _rgb("geo.points")
        if len(m.crosses) and len(m.cross_rgb) == len(m.crosses):
            for pts, col in O.colour_groups(m.crosses, m.cross_rgb):
                self._thick(O.crosses(pts, cross), (*col, 1.0), 1.5)
        else:
            self._thick(O.crosses(m.crosses, cross), (r, g, b, 1.0), 1.5)
        self._thick(m.boxes, (r, g, b, 0.95), 1.5)

    def _draw_arrange_points(self):
        if not self.arrange_points:
            return
        r, g, b = _rgb("solver.cloth")
        size = max(self.camera.distance * 0.008, 4e-3)
        pos = np.array([pt["position"] for pt in self.arrange_points], float)
        nrm = np.array([pt["normal"] for pt in self.arrange_points], float)
        stalks = np.stack([pos, pos + nrm * size * 4], 1).reshape(-1, 3)
        for depth, alpha in ((False, 0.3), (True, 1.0)):
            self._thick(O.crosses(pos, size), (r, g, b, alpha), 2.5, depth=depth)
            self._thick(stalks, (r, g, b, alpha), 1.5, depth=depth)

    def _draw_seam_lines(self):
        for c in self.cloth().values():
            for line, rgb, _dia in c.get("stitches", ()):
                if len(line) > 1:
                    col = tuple(min(1.0, x ** (1 / 2.2)) for x in rgb)
                    self._thick(np.stack([line[:-1], line[1:]], 1).reshape(-1, 3), (*col, 1.0), 2.0)
            for sm in c.get("seams", ()):
                q = QColor(ClothV.SEAM_COLOURS[sm["index"] % len(ClothV.SEAM_COLOURS)])
                r, g, b = q.redF(), q.greenF(), q.blueF()
                edges = np.concatenate([np.stack([e[:-1], e[1:]], 1).reshape(-1, 3) for e in (sm["a"], sm["b"])])
                rr, rg, rb = _rgb("state.error") if sm["twisted"] else (r, g, b)
                rungs = sm["rungs"].reshape(-1, 3)
                for depth, alpha in ((False, 0.25), (True, 1.0)):
                    self._thick(edges, (r, g, b, alpha), 3.0, depth=depth)
                    self._thick(rungs, (rr, rg, rb, alpha * 0.85), 1.5, depth=depth)

    def _draw_handles(self):
        self.follow_handles()
        for g in self.handles:
            if g.node in self.hidden:
                continue
            for sh in g.shapes(self.camera, max(1, self.height())):
                rgba = (*_rgb(sh.token), sh.alpha)
                if len(sh.lines):
                    self._thick(sh.lines, rgba, sh.width, depth=False)
                if len(sh.dots):
                    self._thick(np.repeat(sh.dots, 2, axis=0), rgba, sh.dot, depth=False)

    def _draw_tank(self):
        if self.scene is None or self.scene.tank is None:
            return
        lo, hi = np.array(self.scene.tank.lo), np.array(self.scene.tank.hi)
        c, s = (lo + hi) / 2, (hi - lo) / 2
        r, g, b = _rgb("vp.tank")
        self._lines(CUBE_EDGES * s + c, (r, g, b, 0.22), depth=False)
        self._lines(CUBE_EDGES * s + c, (r, g, b, 0.7))

    def _draw_selection(self):
        for name, m in self._boxes():
            if name != self.selected:
                continue
            pts = (CUBE_EDGES * 1.02) @ m[:3, :3].T + m[:3, 3]
            line = sel_colour("sel.line")
            r, g, b = line.redF(), line.greenF(), line.blueF()
            self._lines(pts, (r, g, b, 0.35), depth=False)
            self._lines(pts, (r, g, b, 1.0))
            key = sel_colour("sel.keyline")
            outer = (CUBE_EDGES * 1.035) @ m[:3, :3].T + m[:3, 3]
            if key.alphaF() > 0:
                self._lines(outer, (key.redF(), key.greenF(), key.blueF(), key.alphaF()))
            else:
                self._lines(outer, (r, g, b, 0.6))

    # -- Rendered ----------------------------------------------------------------------------------------------
    def render_look(self):
        """The Look Lit and Rendered light the scene with (the studio look, as the GL view's film)."""
        if self._film_pass is not None:
            return self._film_pass.look
        if self._look is None:
            from ...look import studio_look

            self._look = studio_look()
        return self._look

    def set_look(self, look) -> None:
        """Light Lit and Rendered with ``look`` (a Look; None = the studio)."""
        if look is None:
            from ...look import studio_look

            look = studio_look()
        self._look = look
        if self._film_pass is not None:
            self._film_pass.look = look
        self.update()

    def cancel_rendered(self) -> bool:
        """Esc while Rendered prepares its scene: back to Solid (the window's buttons follow); the job is dropped."""
        r = self._rendered
        if self.shading != "rendered" or r is None or not r.preparing:
            return False
        set_shading = getattr(self.window(), "set_shading", None)
        if callable(set_shading):
            set_shading("solid")
        else:
            self.set_shading("solid")
        return True

    def wants_frames(self) -> bool:
        r = self._rendered
        return self.shading == "rendered" and r is not None and r.sv is not None and r.converging()

    def _paint_rendered(self, enc, width: int, height: int) -> bool:
        """Rendered: the path-traced frame (rendered.py) under the wires and handles. False when the renderer
        has nothing to draw (no traced field): the view falls back to Solid's look for this frame."""
        from .rendered import RenderedView

        if self._rendered is None:
            self._rendered = RenderedView(self.device, self.textures, self.texture_budget,
                                          on_baked=self.update, results=self._bake_results,
                                          film_preview=self.film_preview)
        R = self.raster
        col, nrm, dep = self.targets
        R.end()
        tex = self._rendered.encode(enc, self, width, height, sync=getattr(self, "_picture", False))
        if tex is None:
            R.begin(enc, col, nrm, dep)
            return False
        enc.blit(col, tex)
        R.begin(enc, col, nrm, dep, load=True, clear=(0, 0, 0, 1))
        eye, view, proj, _, _ = self._camera(width, height)
        R.set_camera(view, proj, eye, LIGHT)
        self._vp, self._view_px = R.view_proj, (width, height)
        if self.show_bodies:
            self._draw_selection()
        self._draw_overlay_lines()
        self._draw_handles()
        return True

    # -- Lit ---------------------------------------------------------------------------------------------------
    def _film_material(self, name, fallback=None) -> dict:
        """Roughness and metalness of a library material for the Lit pass ({} outside Lit)."""
        if self._film is None or self._film_pass is None:
            return {}
        from ...look import LIBRARY

        look = self._film_pass.look
        if fallback is not None and name not in LIBRARY and name not in look.materials:
            name = fallback
        m = look.material(name)
        return {"rough": m.roughness, "metallic": m.metallic}

    def lit_bounds(self):
        b = self.scene_bounds()
        rb = SC.bounds(self.shader_spheres()) if b is not None and self.shader_check else None
        if b is not None and rb is not None:
            b = (np.minimum(b[0], rb[0]), np.maximum(b[1], rb[1]))
        return b

    def fluid_points(self):
        """(count, radius, points) of the liquid for Lit (0 when hidden or none)."""
        snap = self.snapshot
        if not self.show_particles or snap is None or snap.points is None or not len(snap.points):
            return 0, 0.0, None
        if self.scene is not None and any(f.name in self.hidden for f in self.scene.fluids):
            return 0, 0.0, None
        pos = snap.points
        off = self.ghost_offset(self.scene.fluids[0].name) if self.scene is not None and self.scene.fluids else None
        if off is not None:
            pos = pos + off
        spacing = self.scene.fluids[0].spacing if self.scene and self.scene.fluids else 0.04
        return len(pos), 0.5 * spacing, np.asarray(pos, np.float32)

    def grain_points(self) -> list:
        """[(points, radius, colour)] of each shown MPM body (sand, snow, mud) drawn as grains: those without a surface."""
        snap = self.snapshot
        if not self.show_particles or snap is None or not getattr(snap, "mpm", None):
            return []
        surf = {live.node for live, _ in self.mpm_lives()}  # a store that cannot be traced falls back to grains
        return [(np.asarray(rec[0], np.float32), snap.mpm_radius, tuple(float(c) for c in rec[2]))
                for name, rec in snap.mpm.items()
                if name not in self.hidden and len(rec[0]) and name not in surf]

    def _film_draw(self, prog: str, state, what, look=None, shadow_dir=None) -> None:
        """The scene's surfaces through a film program: "depth" (the shadow map) or "lit" (HDR)."""
        plastic = look.material("plastic").roughness if look is not None else 0.5
        self._film = (prog, state, plastic, 0.0)
        self._shadow_dir = shadow_dir
        try:
            if self.show_bodies:
                self._draw_boxes()
                self._draw_pieces()
                self._draw_sheets()
            self._film = (prog, state, look.material("clay").roughness if look is not None else 0.5, 0.0)
            self._draw_characters(what, surfels=prog == "lit")
            self._draw_cloth()
            self._film = (prog, state, 0.5, 0.0)
            self._draw_overlay_faces()
            self._draw_mpm_surfaces()
            self._draw_shader_check()
        finally:
            self._film = None

    def _paint_lit(self, enc, x0: int, w: int, h: int, what) -> None:
        """Lit (film.py), then the thin overlays drawn over the film frame."""
        from .film import FilmPass

        if self._film_pass is None:
            self._film_pass = FilmPass(self.raster)
            if self._look is not None:
                self._film_pass.look = self._look
        self._film_pass.render(enc, self, x0, w, h, what)
        R = self.raster
        eye, view, proj, _, _ = self._camera(w, h)
        R.set_camera(view, proj, eye, LIGHT)
        self._vp, self._view_px = R.view_proj, (w, h)
        tank = self.scene.tank if self.scene is not None else None
        if tank is not None and self.show_tank:
            lo, hi = np.array(tank.lo, float), np.array(tank.hi, float)
            self._lines(CUBE_EDGES * ((hi - lo) / 2) + (lo + hi) / 2, (0.85, 0.9, 0.95, 0.28))
        if self.show_bodies:
            self._draw_selection()
        self._draw_overlay_lines()
        self._draw_seam_lines()
        self._draw_arrange_points()
        self._draw_handles()

    # -- points ------------------------------------------------------------------------------------------------
    def _sprite_style(self, kind: str, values: str | None = None):
        """(mode, deep override, range, alpha, radius factor) of a kind of points in the current view mode."""
        mode = self.shading
        alpha = VM.XRAY_ALPHA if mode == "xray" else 1.0
        if mode in ("wire", "color"):
            return 2, self.mode_colour(kind) or VM.wire_colour(), (0.0, 1.0), alpha, \
                VM.WIRE_POINT if mode == "wire" else 1.0
        if mode == "heatmap":
            vals, rng = self.heat()
            if values in vals and rng is not None:
                return 1, None, rng, alpha, 1.0
            return 2, VM.nodata_colour(), (0.0, 1.0), alpha, 1.0
        return 0, None, (0.0, 1.0), alpha, 1.0

    def _sprites(self, pos, values, radius, deep, foam, kind, which, view, light):
        mode, flat, rng, alpha, k = self._sprite_style(kind, which)
        self.raster.spheres(pos, values, radius * k, flat or deep, foam, view[:3, :3] @ np.asarray(light),
                             mode=mode, rng=rng, alpha=alpha)

    def _draw_particles(self, view, light):
        snap = self.snapshot
        if snap is None or snap.points is None or not len(snap.points):
            return
        if self.scene is not None and any(f.name in self.hidden for f in self.scene.fluids):
            return
        pos = snap.points
        off = self.ghost_offset(self.scene.fluids[0].name) if self.scene is not None and self.scene.fluids else None
        if off is not None:
            pos = pos + off
        spd = snap.speeds if snap.speeds is not None else np.zeros(len(pos))
        spacing = self.scene.fluids[0].spacing if self.scene and self.scene.fluids else 0.04
        deep = (0.18, 0.56, 0.95)
        foam = (0.85, 0.95, 1.0) if self.shading == "debug" else deep
        self._sprites(pos, spd, 0.5 * spacing, deep, foam, "fluid", "particles", view, light)

    def _draw_mpm(self, view, light):
        """Sand, snow and mud grains, each body in its material's colour."""
        snap = self.snapshot
        if snap is None or not getattr(snap, "mpm", None):
            return
        for pos, radius, c in self.grain_points():
            self._sprites(pos, None, radius, c, c, "mpm", "particles", view, light)

    def _draw_sand_grains(self, view, light):
        """Sand's render grains in the flat views, each between the material's two colours (display gamma)."""
        for pos, radius, rgb, shade, rgb2, _, _ in self.sand_grains():
            c1, c2 = _gamma(rgb), _gamma(rgb2)
            self._sprites(pos, shade, radius, self._colour(c1, "mpm"), self._colour(c2, "mpm"), "mpm", "grains",
                          view, light)

    def gas_volume(self) -> dict | None:
        """The snapshot's gas as a volume (gas_volume.py), or None when hidden or there is none."""
        snap = self.snapshot
        vol = getattr(snap, "gas_volume", None) if snap is not None else None
        if vol is None or not self.show_particles:
            return None
        if self.scene is not None and any(d.name in self.hidden for d in getattr(self.scene, "gas_domains", ())):
            return None
        return vol

    def _gas_pass(self):
        from .film import software_device
        from .gas_volume import GasVolumePass

        if getattr(self, "_gas_vol_pass", None) is None:
            self._gas_vol_pass = GasVolumePass(self.device, software=software_device(self.device))
        return self._gas_vol_pass

    def _gas_flat(self, enc, x0: int, w: int, h: int) -> None:
        """Smoke and fire as a volume over a flat view (Solid, Wire, X-ray, Color): the raster pass is ended,
        the volume marched into the frame up to its depth, and the pass begun again loading what is there.
        Heatmap keeps per-voxel dots coloured by value (a data view)."""
        vol = self.gas_volume()
        if vol is None or self.shading == "heatmap":
            return
        from .gas_volume import GAS_COLOR_FLAT
        from .raster import vk_proj

        R = self.raster
        col, nrm, dep = self.targets
        eye, view, proj, _, _ = self._camera(w, h)
        R.end()
        k = GAS_COLOR_FLAT
        sky = tuple(0.35 * k * c for c in (1.0, 1.0, 1.0))
        self._gas_pass().draw(enc, vol, col, dep, (x0, 0, w, h), np.linalg.inv(vk_proj(proj) @ view), eye, LIGHT,
                              (k, k, k), sky, linear=False)
        R.begin(enc, col, nrm, dep, load=True)
        R.set_viewport(x0, w)

    def _draw_gas(self, view, light):
        snap = self.snapshot
        if snap is None or snap.gas_points is None or not len(snap.gas_points):
            return
        if self.scene is not None and any(d.name in self.hidden for d in getattr(self.scene, "gas_domains", ())):
            return
        if self.shading != "heatmap" and getattr(snap, "gas_volume", None) is not None:
            return  # drawn as a volume (_gas_flat; Lit: film.py)
        heat = np.asarray(snap.gas_heat) * 1.5 / 0.85
        if self.shading == "heatmap":
            vals, _ = self.heat()
            if "gas" in vals:
                heat = np.asarray(vals["gas"])
        self._sprites(snap.gas_points, heat, 0.35 * snap.gas_voxel, (0.42, 0.42, 0.44), (1.0, 0.55, 0.15), "gas",
                      "gas", view, light)

    def _draw_debris(self, view, light):
        snap = self.snapshot
        if snap is None:
            return
        for pts, radius, deep, foam in ((getattr(snap, "debris", None), max(getattr(snap, "debris_size", 0.0), 0.003),
                                         (0.42, 0.41, 0.39), (0.62, 0.6, 0.57)),
                                        (getattr(snap, "dust", None), 0.004, (0.7, 0.68, 0.64), (0.85, 0.83, 0.8))):
            if pts is None or not len(pts):
                continue
            self._sprites(pts, None, radius, deep, foam, "rigid", None, view, light)

    # -- the 2D layer ------------------------------------------------------------------------------------------
    def _overlay_2d(self) -> bool:
        return bool(len(self.views()) > 1 or self.shader_check or (self.field_label and self.field_drag is not None)
                    or self.rendered_status())

    def rendered_status(self) -> str | None:
        """The line over Rendered while its scene is prepared, or why it couldn't start (None otherwise)."""
        r = self._rendered
        return r.status if r is not None and self.shading == "rendered" and r.sv is None else None

    def _paint_rendered_status(self, p, text: str) -> None:
        """Rendered's status: a small tag at the view's top left, over Solid's look."""
        f = QFont(self.font())
        p.setFont(f)
        rect = QRectF(12, 10, max(40.0, self.width() - 24.0), 60)
        bg = QColor(TOKENS["bg.panel"])
        bg.setAlpha(215)
        p.fillRect(QRectF(8, 6, min(self.width() - 16.0, 9.0 * len(text) + 16), 26 if len(text) < 90 else 44), bg)
        p.setPen(QColor(TOKENS["text"]))
        p.drawText(rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap, text)

    def _paint_2d(self, enc, col, width: int) -> None:
        """Compare's labels, Shader Check's names and the field tool's tag: GPU text (vk/text.py: hinted glyphs from
        Qt's own rasteriser at device pixels), drawn by the same label code as the other viewports' QPainter."""
        if not self._overlay_2d():
            return
        from .text import GpuText, TextPainter

        p = TextPainter(width / max(1, self.width()))
        views = self.views()
        if len(views) > 1:
            self._paint_compare(p, views)
        if self.shader_check:
            self._label_shader_check(p, self.height())
        if self.field_label and self.field_drag is not None:
            self.paint_field_label(p)
        status = self.rendered_status()
        if status:
            self._paint_rendered_status(p, status)
        text = getattr(self, "_text", None)
        if text is None:
            text = self._text = GpuText(self.device)
        text.draw(enc, col, p)

    def _paint_compare(self, p, views) -> None:
        """Compare: a divider and, over each half, which output it shows (or why it is empty)."""
        h = self.height()
        bold, small = QFont(self.font()), QFont(self.font())
        bold.setWeight(QFont.Weight.DemiBold)
        x1 = views[1][0]
        p.fillRect(QRectF(x1 - 1, 0, 2, h), QColor(TOKENS["bg.app"]))
        for (x0, w, _), (token, title, sub) in zip(views, self.compare_texts(views), strict=True):
            p.setFont(bold)
            p.setPen(QColor(TOKENS[token]))
            p.drawText(QRectF(x0 + 12, 10, w - 24, 18), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop, title)
            p.setFont(small)
            p.setPen(QColor(TOKENS["vp.label"]))
            p.drawText(QRectF(x0 + 12, 28, w - 24, 36), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap, sub)

    def _label_shader_check(self, painter, h):
        f = QFont(self.font())
        f.setPointSizeF(max(7.5, f.pointSizeF() - 1))
        painter.setFont(f)
        painter.setPen(QColor(TOKENS["vp.label"]))
        for x0, w, _ in self.views():
            _, view, proj, _, _ = self._camera(max(1, w), h)
            vp = proj @ view
            for name, c, r in self.shader_spheres():
                q = vp @ np.array([c[0], c[1], c[2] - r * 1.08, 1.0])
                if q[3] <= 1e-6:
                    continue
                x = x0 + (q[0] / q[3] * 0.5 + 0.5) * w
                y = (1.0 - (q[1] / q[3] * 0.5 + 0.5)) * h
                if 0 <= x - x0 <= w and 0 <= y <= h:
                    painter.drawText(int(x - 50), int(y + 2), 100, 16, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
                                     name.replace("_", " ").title())

    # -- interaction (same controls as the other viewports) ------------------------------------------------------
    def wheelEvent(self, e):  # noqa: N802
        self.zoom_wheel(e)

    def keyPressEvent(self, e):  # noqa: N802
        if e.key() == Qt.Key.Key_Escape and self.cancel_handle_drag():
            return
        if e.key() == Qt.Key.Key_Escape and self.cancel_rendered():
            return
        if self.groom_key(e) or self.cloth_key(e):
            return
        if e.key() == Qt.Key.Key_F:
            self.frame_all()
        else:
            super().keyPressEvent(e)


def vulkan_available() -> bool:
    """True when the render device (Vulkan, a GPU or Mesa's lavapipe) can be made."""
    try:
        from .surface import render_device

        render_device()
        return True
    except Exception:  # noqa: BLE001
        return False


__all__ = ["VulkanViewport", "vulkan_available"]

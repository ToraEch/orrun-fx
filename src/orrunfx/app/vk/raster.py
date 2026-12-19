# SPDX-License-Identifier: GPL-3.0-or-later
"""The viewport's raster layer on Vulkan: meshes, thick lines, sphere sprites, surfels, the backdrop, the ground
grid and the traced field view, recorded into one render pass (SlangPy render pipelines, shaders in
``shaders/raster.slang`` and ``shaders/field_view.slang``).

The calls mirror what the GL viewport drew (``gl_viewport``: same looks, same view-mode rules), so the scene's
draw code reads the same on both. Vertex data is pulled from structured buffers: one pipeline per program and
render state draws any mesh. Arrays that stay the same objects between frames (a still mesh, a cooked field's
textures) are uploaded once (``keep``); the rest stream every frame.

Matrices: numpy row-major, OpenGL-style projections (``viewport.perspective``); ``vk_proj`` moves them to Vulkan's
0..1 depth. Targets: colour (rgba8, sRGB values as the GL view drew them), view-space normals (rgba16f: Solid's
cavity and outline), depth (d32).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SHADERS = Path(__file__).resolve().parent / "shaders"
COLOR_FORMAT = "rgba8_unorm"
NORMAL_FORMAT = "rgba16_float"
DEPTH_FORMAT = "d32_float"
KEEP_LIMIT = 64  # arrays kept on the GPU at once (least recently drawn dropped first)

_VK_DEPTH = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0.5, 0.5], [0, 0, 0, 1]], np.float64)


def vk_proj(proj) -> np.ndarray:
    """An OpenGL projection (depth -1..1) as Vulkan's (depth 0..1); x and y stay (the pipeline keeps GL's y up)."""
    return _VK_DEPTH @ np.asarray(proj, np.float64)


@dataclass(frozen=True)
class State:
    """Fixed-function state of one draw (a pipeline per distinct state)."""

    blend: bool | str = False  # True: alpha blending, "add": additive
    depth_test: bool = True
    depth_write: bool = True
    cull: str = "none"  # none, back, front
    wire: bool = False  # triangles as their edges (GL's polygon mode LINE)
    bias: float = 0.0  # depth bias (GL's polygon offset): + pushes away, - pulls towards the eye
    normals: bool = True  # write the normal target
    depth_func: str = "less"


FILM_PROGRAMS = frozenset({"sky", "ground", "lit", "depth", "glass", "sphere_shadow", "fluid_depth", "tonemap",
                           "field", "sphere_lit"})
OPAQUE = State()
OVERLAY = State(blend=True, depth_write=False, normals=False)
ON_TOP = State(blend=True, depth_test=False, depth_write=False, normals=False)


def _f4(v, w: float = 0.0):
    v = [float(x) for x in v]
    while len(v) < 3:
        v.append(0.0)
    return v[:4] if len(v) >= 4 else [*v, float(w)]


class Raster:
    """One device's raster programs, pipelines and kept buffers. ``begin`` a pass on a target, draw, ``end``."""

    def __init__(self, device):
        import slangpy as spy

        self.spy, self.dev = spy, device
        self._programs: dict[str, object] = {}
        self._pipes: dict[tuple, object] = {}
        self._kept: dict[str, tuple] = {}  # name -> (owner tuple, buffers...)
        self._frame_keep: list = []  # buffers streamed this frame (alive until the frame is submitted)
        self._frame_obj = None
        self._matcap = None
        self._matcap_key = None
        self._empty = None
        self.sampler = device.create_sampler(
            min_filter=spy.TextureFilteringMode.linear, mag_filter=spy.TextureFilteringMode.linear,
            address_u=spy.TextureAddressingMode.clamp_to_edge, address_v=spy.TextureAddressingMode.clamp_to_edge,
            address_w=spy.TextureAddressingMode.clamp_to_edge)
        self.rp = None
        self._frame: dict = {}
        self.film_block: dict | None = None  # the Lit pass's G block (film.py), bound for its programs
        self._formats = ((), None)
        self.size = (1, 1)
        self.view = self.proj = self.view_proj = np.eye(4)
        self.eye = np.zeros(3)
        self.draws = 0

    # -- resources ---------------------------------------------------------------------------------------------
    def _program(self, name: str):
        p = self._programs.get(name)
        if p is None:
            file, vs, fs = {
                "bg": ("raster.slang", "bg_vs", "bg_fs"), "grid": ("raster.slang", "grid_vs", "grid_fs"),
                "mesh": ("raster.slang", "mesh_vs", "mesh_fs"), "line": ("raster.slang", "line_vs", "line_fs"),
                "sphere": ("raster.slang", "sphere_vs", "sphere_fs"),
                "surfel": ("raster.slang", "surfel_vs", "surfel_fs"),
                "field": ("field_view.slang", "box_vs", "field_fs"),
                "sky": ("film.slang", "film_full_vs", "sky_fs"), "ground": ("film.slang", "ground_vs", "ground_fs"),
                "lit": ("film.slang", "film_mesh_vs", "lit_fs"), "depth": ("film.slang", "film_mesh_vs", "depth_fs"),
                "glass": ("film.slang", "film_mesh_vs", "glass_fs"),
                "sphere_shadow": ("film.slang", "film_sphere_vs", "sphere_shadow_fs"),
                "fluid_depth": ("film.slang", "film_sphere_vs", "fluid_depth_fs"),
                "sphere_lit": ("film.slang", "film_sphere_vs", "sphere_lit_fs"),
                "tonemap": ("film.slang", "film_full_vs", "tonemap_fs"),
            }[name]
            p = self._programs[name] = self.dev.load_program(str(SHADERS / file), [vs, fs])
        return p

    def _pipeline(self, prog: str, st: State):
        key = (prog, st, self._formats)
        pipe = self._pipes.get(key)
        if pipe is not None:
            return pipe
        spy = self.spy
        add = st.blend == "add"
        src = spy.BlendFactor.one if add else spy.BlendFactor.src_alpha
        dst = spy.BlendFactor.one if add else spy.BlendFactor.inv_src_alpha
        blend = {"enable_blend": True, "color": {"src_factor": src, "dst_factor": dst},
                 "alpha": {"src_factor": spy.BlendFactor.one, "dst_factor": dst}} if st.blend else {}
        targets = []
        for i, fmt in enumerate(self._formats[0]):
            t = {"format": fmt, **blend}
            if i == 1 and not st.normals:
                t["write_mask"] = spy.RenderTargetWriteMask.none
            targets.append(t)
        raster = {"cull_mode": getattr(spy.CullMode, st.cull), "fill_mode":
                  spy.FillMode.wireframe if st.wire else spy.FillMode.solid}
        if st.bias:
            raster["depth_bias"] = int(st.bias)
            raster["slope_scaled_depth_bias"] = float(np.sign(st.bias))
        pipe = self.dev.create_render_pipeline(
            program=self._program(prog), input_layout=self.dev.create_input_layout(input_elements=[], vertex_streams=[]),
            primitive_topology=spy.PrimitiveTopology.triangle_list, targets=targets, rasterizer=raster,
            depth_stencil={"format": self._formats[1], "depth_test_enable": st.depth_test,
                           "depth_write_enable": st.depth_write,
                           "depth_func": getattr(spy.ComparisonFunc, st.depth_func)})
        self._pipes[key] = pipe
        return pipe

    def buffer(self, data, dtype=np.float32, cols: int | None = None):
        """A structured buffer holding ``data`` for this frame only."""
        a = np.ascontiguousarray(data, dtype)
        if cols is not None:
            a = a.reshape(-1, cols)
        if a.size == 0:
            a = np.zeros((1, cols) if cols else 1, dtype)
        b = self.dev.create_buffer(data=a, usage=self.spy.BufferUsage.shader_resource)
        self._frame_keep.append(b)
        return b

    def kept(self, name: str, owner: tuple, make):
        """Buffers made by ``make()`` (a tuple), kept while ``owner`` holds the same objects."""
        got = self._kept.get(name)
        if got is not None and len(got[0]) == len(owner) and all(a is b for a, b in zip(got[0], owner, strict=True)):
            self._kept[name] = self._kept.pop(name)  # most recent last
            return got[1]
        bufs = make()
        self._kept.pop(name, None)
        self._kept[name] = (owner, bufs)
        while len(self._kept) > KEEP_LIMIT:
            self._kept.pop(next(iter(self._kept)))
        return bufs

    def drop(self, name: str) -> None:
        self._kept.pop(name, None)

    def static_buffer(self, data, dtype=np.float32, cols: int | None = None):
        a = np.ascontiguousarray(data, dtype)
        if cols is not None:
            a = a.reshape(-1, cols)
        if a.size == 0:
            a = np.zeros((1, cols) if cols else 1, dtype)
        return self.dev.create_buffer(data=a, usage=self.spy.BufferUsage.shader_resource)

    def _empty_bufs(self):
        if self._empty is None:
            spy = self.spy
            self._empty = {
                "f3": self.static_buffer(np.zeros((1, 3))), "u": self.static_buffer(np.zeros(1), np.uint32),
                "f": self.static_buffer(np.zeros(1)), "f4": self.static_buffer(np.zeros((2, 4))),
                "raw": self.dev.create_buffer(size=64, usage=spy.BufferUsage.shader_resource),
            }
        return self._empty

    def _default_film(self) -> dict:
        """The Lit block for programs that read it outside Lit (the field view): no shadow, plain sky."""
        if getattr(self, "_film_default", None) is None:
            spy = self.spy
            sm = self.dev.create_texture(format=spy.Format.r32_float, width=1, height=1,
                                         usage=spy.TextureUsage.shader_resource, data=np.ones((1, 1), np.float32))
            self._film_default = film_block_defaults(spy, sm, self.shadow_sampler())
        return self._film_default

    def shadow_sampler(self):
        if getattr(self, "_shadow_cmp", None) is None:
            spy = self.spy
            self._shadow_cmp = self.dev.create_sampler(
                min_filter=spy.TextureFilteringMode.linear, mag_filter=spy.TextureFilteringMode.linear,
                address_u=spy.TextureAddressingMode.clamp_to_edge, address_v=spy.TextureAddressingMode.clamp_to_edge,
                reduction_op=spy.TextureReductionOp.comparison, comparison_func=spy.ComparisonFunc.less_equal)
        return self._shadow_cmp

    def matcap(self, key, image) -> None:
        """Solid's MatCap sphere (an (h, w, 3) uint8 image), uploaded when it changes."""
        if self._matcap is not None and self._matcap_key == key:
            return
        spy = self.spy
        img = np.ascontiguousarray(image, np.uint8)
        rgba = np.concatenate([img, np.full(img.shape[:2] + (1,), 255, np.uint8)], axis=2)
        self._matcap = self.dev.create_texture(format=spy.Format.rgba8_unorm, width=img.shape[1],
                                               height=img.shape[0], usage=spy.TextureUsage.shader_resource,
                                               data=np.ascontiguousarray(rgba))
        self._matcap_key = key

    # -- frame -------------------------------------------------------------------------------------------------
    def set_camera(self, view, proj, eye, light, lighting: int = 0, tint: float = 0.0, heat=None) -> None:
        """The camera (``proj`` OpenGL-style), Solid's lighting (0 Studio, 1 MatCap, 2 Flat) and Heatmap's ramp."""
        spy = self.spy
        self.view = np.asarray(view, np.float64)
        self.proj = vk_proj(proj)
        self.view_proj = self.proj @ self.view
        self.eye = np.asarray(eye, np.float64)
        if self._matcap is None:
            self.matcap(None, np.full((2, 2, 3), 200, np.uint8))
        rot = np.eye(4)
        rot[:3, :3] = self.view[:3, :3]
        heat = np.zeros((2, 3)) if heat is None else np.asarray(heat, float)[:16]
        hs = np.zeros((16, 4), np.float32)
        hs[:len(heat), :3] = heat
        w, h = self.size
        self._frame = {
            "view_proj": spy.float4x4(self.view_proj.astype(np.float32)),
            "view": spy.float4x4(self.view.astype(np.float32)),
            "proj": spy.float4x4(self.proj.astype(np.float32)),
            "view_rot": spy.float4x4(rot.astype(np.float32)),
            "eye": spy.float4(*_f4(eye)), "light": spy.float4(*_f4(light)),
            "viewport": spy.float4(float(w), float(h), 1.0 / w, 1.0 / h),
            "lighting": int(lighting), "tint": float(tint), "heat_n": int(max(2, len(heat))), "pad0": 0.0,
            "heat": [spy.float4(*r) for r in hs], "matcap": self._matcap, "lin": self.sampler,
        }

    def begin(self, enc, color, normal, depth, clear=(0.0, 0.0, 0.0, 1.0), load: bool = False) -> None:
        """Start the pass on ``color`` / ``normal`` / ``depth`` textures (cleared unless ``load``)."""
        self.begin_targets(enc, [color, normal], depth, [clear, (0.0, 0.0, 0.0, 0.0)], load)

    def begin_targets(self, enc, colors, depth, clears=None, load: bool = False, clear_depth: bool | None = None):
        """Start a pass on any colour targets (none: depth only, a shadow map) and a depth target."""
        spy = self.spy
        ref = colors[0] if colors else depth
        self.size = (ref.width, ref.height)
        op = spy.LoadOp.load if load else spy.LoadOp.clear
        dop = op if clear_depth is None else (spy.LoadOp.clear if clear_depth else spy.LoadOp.load)
        clears = clears or [(0.0, 0.0, 0.0, 0.0)] * len(colors)
        self.rp = enc.begin_render_pass({
            "color_attachments": [{"view": c.create_view({}), "load_op": op, "store_op": spy.StoreOp.store,
                                   "clear_value": [float(v) for v in cl]} for c, cl in zip(colors, clears, strict=True)],
            "depth_stencil_attachment": {"view": depth.create_view({}), "depth_load_op": dop,
                                         "depth_store_op": spy.StoreOp.store, "depth_clear_value": 1.0}})
        self._formats = (tuple(c.format for c in colors), depth.format)
        self._viewport = (0, 0, *self.size)
        self.draws = 0

    def set_viewport(self, x0: int, w: int) -> None:
        """Draw into a column of the target (Compare's side-by-side views)."""
        self._viewport = (int(x0), 0, int(w), self.size[1])

    def end(self) -> None:
        if self.rp is not None:
            self.rp.end()
            self.rp = None

    def frame_done(self) -> None:
        """The frame was submitted and waited for: its streamed buffers can go."""
        self._frame_keep.clear()

    # -- draws ---------------------------------------------------------------------------------------------------
    def _draw(self, prog: str, st: State, count: int, d: dict, extra_blocks: dict | None = None) -> None:
        if count <= 0 or self.rp is None:
            return
        spy = self.spy
        ro = self.rp.bind_pipeline(self._pipeline(prog, st))
        cur = spy.ShaderCursor(ro)
        f = cur["F"]
        for k, v in self._frame.items():
            f[k] = v
        if prog in FILM_PROGRAMS:
            g = cur["G"]
            for k, v in (self.film_block or self._default_film()).items():
                g[k] = v
        e = self._empty_bufs()
        dd = cur["D"]
        full: dict[str, Any] = {"model": np.eye(4), "base": (1, 1, 1, 1), "tint": (1, 1, 1, 1), "foam": (0, 0, 0, 0),
                "extra": (0, 0, 0, 0), "centre": (0, 0, 0, 0), "first": 0, "indexed": 0, "stripes": 0, "flags": 0,
                "chunk": 1, "lighting_override": 0, "alpha": 1.0, "pad1": 0.0, "pos": e["f3"], "nrm": e["f3"],
                "idx": e["u"], "val": e["f"], "rec": e["raw"], "boxes": e["f4"]}
        full.update(d)
        for k, v in full.items():
            if k == "model":
                dd[k] = spy.float4x4(np.asarray(v, np.float32))
            elif k in ("base", "tint", "foam", "extra", "centre"):
                dd[k] = spy.float4(*_f4(v, 1.0 if k in ("base", "tint") else 0.0))
            elif k in ("first", "chunk", "lighting_override"):
                dd[k] = int(v)
            elif k in ("indexed", "stripes", "flags"):
                dd[k] = int(v)
            elif k in ("alpha", "pad1"):
                dd[k] = float(v)
            else:
                dd[k] = v
        for name, vals in (extra_blocks or {}).items():
            blk = cur[name]
            for k, v in vals.items():
                blk[k] = v
        x0, y0, w, h = self._viewport
        self.rp.set_render_state({"viewports": [spy.Viewport({"x": float(x0), "y": float(y0), "width": float(w),
                                                              "height": float(h), "min_depth": 0.0,
                                                              "max_depth": 1.0})],
                                  "scissor_rects": [spy.ScissorRect({"min_x": x0, "min_y": y0, "max_x": x0 + w,
                                                                     "max_y": y0 + h})]})
        self.rp.draw({"vertex_count": int(count)})
        self.draws += 1

    def backdrop(self, top, bottom) -> None:
        self._draw("bg", State(depth_test=False, depth_write=False), 3, {"tint": top, "foam": bottom})

    def fullscreen(self, prog: str, state: State, blocks: dict | None = None, d: dict | None = None) -> None:
        self._draw(prog, state, 3, d or {}, blocks)

    def grid(self, centre, extent: float, minor, major, fade: float) -> None:
        self._draw("grid", OVERLAY, 6, {"centre": centre, "extra": (extent, fade, 0, 0), "tint": minor,
                                        "foam": major})

    def mesh(self, pos, nrm, idx=None, *, model=None, base=(1, 1, 1), veil: float = 0.0, inside=None,
             first: int = 0, count: int | None = None, state: State = OPAQUE, flat: bool = False,
             keep: tuple | None = None, prog: str = "mesh", extra=(0.0, -1.0, 0.0, 0.0)) -> None:
        """Triangles (``idx`` rows, or every three of ``pos``) lit as Solid (or flat), ``veil`` see-through.
        ``keep`` = (name, owner): the vertex buffers stay while ``owner``'s arrays are the same objects.
        ``first`` / ``count``: a range of the index (or vertex) list."""
        if keep is not None:
            def make():
                bufs = [self.static_buffer(pos, cols=3), self.static_buffer(nrm, cols=3)]
                bufs.append(self.static_buffer(np.asarray(idx).ravel(), np.uint32) if idx is not None else None)
                bufs.append(self.static_buffer(inside) if inside is not None else None)
                return tuple(bufs)

            bp, bn, bi, bv = self.kept(keep[0], keep[1], make)
        else:
            bp, bn = self.buffer(pos, cols=3), self.buffer(nrm, cols=3)
            bi = self.buffer(np.asarray(idx).ravel(), np.uint32) if idx is not None else None
            bv = self.buffer(inside) if inside is not None else None
        n = (np.asarray(idx).size if idx is not None else len(pos)) if count is None else count
        d = {"model": np.eye(4) if model is None else model, "base": (*base[:3], 1.0 - veil), "first": first,
             "indexed": int(bi is not None), "stripes": int(bv is not None), "lighting_override": int(flat),
             "pos": bp, "nrm": bn, "extra": extra}
        if bi is not None:
            d["idx"] = bi
        if bv is not None:
            d["val"] = bv
        self._draw(prog, state, int(n), d)

    def lines(self, pts, rgba, width: float = 1.0, depth: bool = True, keep: tuple | None = None) -> None:
        """Segments (pairs of points) ``width`` device pixels wide, blended; ``depth`` False draws on top."""
        pts = np.asarray(pts)
        n = len(pts) - len(pts) % 2
        if n < 2:
            return
        if keep is not None:
            (b,) = self.kept(keep[0], keep[1], lambda: (self.static_buffer(pts[:n], cols=3),))
        else:
            b = self.buffer(pts[:n], cols=3)
        st = OVERLAY if depth else ON_TOP
        self._draw("line", st, 3 * n, {"pos": b, "tint": rgba, "extra": (float(width), 0, 0, 0)})

    def spheres(self, pos, values, radius: float, deep, foam, light_view, mode: int = 0, rng=(0.0, 1.0),
                alpha: float = 1.0, prog: str = "sphere", state: State | None = None, blocks=None) -> None:
        """Round sprites with true depth (particles, smoke, debris). mode 0: deep to foam by value, 1: Heatmap's
        ramp over ``rng``, 2: flat deep."""
        pos = np.asarray(pos)
        if not len(pos):
            return
        d = {"pos": self.buffer(pos, cols=3), "extra": (float(radius), float(mode), *map(float, rng)),
             "tint": deep, "foam": foam, "centre": light_view, "alpha": alpha}
        if values is not None:
            d["val"], d["indexed"] = self.buffer(values), 1
        st = state or State(blend=alpha < 1.0, depth_write=alpha >= 1.0)
        self._draw(prog, st, 6 * len(pos), d, blocks)

    def surfels(self, block, override=None, alpha: float = 1.0, shrink: float = 1.0) -> None:
        """One SplatBlock of the compact store (core/splatstore), records decoded in the shader."""
        n = len(block)
        if not n:
            return
        quantized = block.positions is None
        pos = np.ascontiguousarray(block.q if quantized else block.positions)
        rec = np.ascontiguousarray(block.records).view(np.uint8).ravel()
        head = pos.view(np.uint8).ravel()
        pad = (-len(head)) % 4
        raw = np.concatenate([head, np.zeros(pad, np.uint8), rec])
        raw = np.concatenate([raw, np.zeros((-len(raw)) % 4, np.uint8)])
        b = self.dev.create_buffer(data=raw.view(np.uint32), usage=self.spy.BufferUsage.shader_resource)
        self._frame_keep.append(b)
        d = {"rec": b, "first": len(head) + pad, "flags": int(quantized), "chunk": int(max(1, block.chunk)),
             "extra": (float(shrink), 0, 0, 0), "alpha": alpha,
             "centre": (*(override or (0.0, 0.0, 0.0)), 1.0 if override else 0.0)}
        if quantized:
            boxes = np.zeros((len(block.lo), 2, 4), np.float32)
            boxes[:, 0, :3], boxes[:, 1, :3] = block.lo, block.hi
            d["boxes"] = self.buffer(boxes.reshape(-1, 4), cols=4)
        st = State(blend=alpha < 1.0, depth_write=alpha >= 1.0)
        self._draw("surfel", st, 6 * n, d)

    # -- the field view ------------------------------------------------------------------------------------------
    def _field_textures(self, packed: dict):
        spy = self.spy

        def make():
            idx = np.ascontiguousarray(packed["index"], np.int32)
            at = np.ascontiguousarray(packed["atlas"], np.uint8)
            rg = np.ascontiguousarray(packed["ranges"], np.float32)
            rg4 = np.zeros(rg.shape[:2] + (4,), np.float32)
            rg4[..., :2] = rg
            rc = np.ascontiguousarray(packed["records"], np.float32)
            use = spy.TextureUsage.shader_resource
            t_idx = self.dev.create_texture(type=spy.TextureType.texture_3d, format=spy.Format.r32_sint,
                                            width=idx.shape[2], height=idx.shape[1], depth=idx.shape[0], usage=use,
                                            data=idx)
            t_at = self.dev.create_texture(type=spy.TextureType.texture_3d, format=spy.Format.r8_unorm,
                                           width=at.shape[2], height=at.shape[1], depth=at.shape[0], usage=use,
                                           data=at)
            t_rg = self.dev.create_texture(format=spy.Format.rgba32_float, width=rg4.shape[1], height=rg4.shape[0],
                                           usage=use, data=rg4)
            t_rc = self.dev.create_texture(format=spy.Format.rgba32_float, width=rc.shape[1], height=rc.shape[0],
                                           usage=use, data=rc)
            rs = packed.get("rest")
            rs = np.zeros((1, 1, 1, 4), np.float32) if rs is None else np.ascontiguousarray(rs, np.float32)
            t_rs = self.dev.create_texture(type=spy.TextureType.texture_3d, format=spy.Format.rgba32_float,
                                           width=rs.shape[2], height=rs.shape[1], depth=rs.shape[0], usage=use, data=rs)
            return (t_idx, t_at, t_rg, t_rc, t_rs)

        return self.kept("field:%x" % id(packed), (packed,), make)

    def field(self, live, *, base, pixel: float, mode: int = 0, line=(1.0, 1.0, 1.0), alpha: float = 1.0,
              edge_alpha: float = 0.35, grid_step: float = 1.0, state: State = OPAQUE, ortho_dir=None,
              look=None) -> None:
        """Trace ``live`` (gl_field.LiveField) over its box: mode 0 Solid, 1 Wire, 2 X-ray, 3 Lit (HDR, the film
        block's light), 4 depth only (``ortho_dir``: parallel rays, the shadow map). ``look`` (Lit): (roughness,
        mottle scale m, mottle amount, second colour[, snow (F0, micro depth m, glints per m^2, micro scale m),
        wrap rgb]) of the surface's own material; None: the film's roughness. Textures read through the store's rest
        offsets (MPM) where it has them."""
        spy = self.spy
        pk = live.packed
        t_idx, t_at, t_rg, t_rc, t_rs = self._field_textures(pk)
        lev_lo = [spy.int4(0, 0, 0, 0)] * 8
        lev_dim = [spy.int4(0, 0, 0, 0)] * 8
        for i in range(pk["levels"]):
            lev_lo[i] = spy.int4(*pk["lo"][i], int(pk["zoff"][i]))
            lev_dim[i] = spy.int4(*pk["dims"][i], 0)
        v = {"lev_lo": lev_lo, "lev_dim": lev_dim, "slots": spy.int4(*pk["slots"], int(pk["levels"])),
             "origin": spy.float4(*pk["origin"], float(pk["cell"])), "lo": spy.float4(*live.lo, float(pk["band"])),
             "hi": spy.float4(*live.hi, float(pk["lip"])), "line_col": spy.float4(*line[:3], float(edge_alpha)),
             "pixel": float(pixel), "mode": int(mode), "has_edges": int(bool(pk["edges"])), "alpha": float(alpha),
             "grid_step": float(grid_step), "ortho": int(ortho_dir is not None), "pad": spy.float2(0, 0),
             "ortho_dir": spy.float4(*_f4(ortho_dir if ortho_dir is not None else (0, 0, 1))),
             "look": spy.float4(*((float(look[0]), float(look[1]), float(look[2]), 0.0) if look else (-1.0, 0, 0, 0))),
             "look2": spy.float4(*((*map(float, look[3][:3]), 0.0) if look else (0.0, 0.0, 0.0, 0.0))),
             "look3": spy.float4(*(tuple(float(c) for c in look[4][:4]) if look and len(look) > 4 else (0, 0, 0, 0))),
             "look4": spy.float4(*(tuple(float(c) for c in look[5][:3]) if look and len(look) > 5 else (0, 0, 0)),
                                 1.0 if pk.get("rest") is not None else 0.0),
             "index": t_idx, "rest": t_rs,
             "atlas": t_at,
             "ranges": t_rg, "recs": t_rc}
        st = State(blend=state.blend or mode in (1, 2, 3), depth_test=state.depth_test,
                   depth_write=state.depth_write, cull="none" if ortho_dir is not None else "front",
                   normals=state.normals, bias=state.bias)
        self._draw("field", st, 36, {"base": (*base[:3], 1.0)}, {"V": v})


def film_block_defaults(spy, shadow_map, shadow_cmp) -> dict:
    """Every field of film.slang's Film block, neutral: no shadow, a grey studio sky."""
    eye4 = spy.float4x4(np.eye(4, dtype=np.float32))
    g = (0.5, 0.5, 0.5, 0.0)
    return {"light_vp": eye4, "inv_view_proj": eye4, "inv_view": eye4, "inv_proj": eye4,
            "zenith": spy.float4(*g), "horizon": spy.float4(*g), "ground": spy.float4(*g),
            "key_dir": spy.float4(0.35, -0.5, 0.8, 0.0), "key_col": spy.float4(3.0, 3.0, 3.0, 0.0),
            "absorb": spy.float4(6.0, 2.2, 1.2, 0.0), "scatter": spy.float4(0.06, 0.22, 0.3, 0.0),
            "ground_centre": spy.float4(0, 0, 0, 1), "ground_albedo": spy.float4(0.5, 0.5, 0.5, 0.0),
            "proj_xy": spy.float4(1, 1, 0, 0), "shadow_texel": 0.0, "shadow_offset": 0.0, "rough": 0.5,
            "metallic": 0.0, "linear_base": 0.0, "exposure": 1.0, "fade": 10.0, "ss": 1, "fxaa": 0, "has_shadow": 0,
            "pad": spy.float2(0, 0), "shadow_map": shadow_map, "shadow_cmp": shadow_cmp}


def make_targets(device, width: int, height: int, color_format: str = COLOR_FORMAT):
    """(colour, normal, depth) textures for a frame of ``width`` x ``height``."""
    import slangpy as spy

    U = spy.TextureUsage
    col = device.create_texture(format=getattr(spy.Format, color_format), width=width, height=height,
                                usage=U.render_target | U.shader_resource | U.unordered_access | U.copy_source
                                | U.copy_destination)
    nrm = device.create_texture(format=getattr(spy.Format, NORMAL_FORMAT), width=width, height=height,
                                usage=U.render_target | U.shader_resource)
    dep = device.create_texture(format=getattr(spy.Format, DEPTH_FORMAT), width=width, height=height,
                                usage=U.depth_stencil | U.shader_resource)
    return col, nrm, dep

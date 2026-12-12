# SPDX-License-Identifier: GPL-3.0-or-later
"""GPU viewport (OpenGL 3.3 core).

Draws everything on the GPU: a gradient backdrop, an anti-aliased infinite
ground grid that fades with distance, the tank, lit rigid boxes with
selection outlines, and fluid particles as instanced sphere impostors
(per-pixel normals and depth, so they intersect boxes correctly) coloured by
speed. Millions of particles stay interactive.

Data is uploaded from the latest snapshot each frame. A later step maps
Warp's CUDA buffers straight into GL so nothing goes through the CPU.

Falls back to the software Viewport when OpenGL 3.3 is not available.
"""

from __future__ import annotations

import ctypes
import math

import numpy as np
from OpenGL import GL
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QSurfaceFormat
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from . import character_view as CV
from . import geo_overlay as O
from .gl_film import FilmPipeline, light_radius
from .theme import TOKENS
from .viewport import OrbitCamera, ViewportControls, quat_to_matrix

# --------------------------------------------------------------------------- shaders
_BG_VS = """#version 330 core
out vec2 uv;
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    uv = p;
    gl_Position = vec4(p * 2.0 - 1.0, 0.999, 1.0);
}"""
_BG_FS = """#version 330 core
in vec2 uv; out vec4 color;
uniform vec3 top; uniform vec3 bottom;
void main() {
    float v = clamp(uv.y, 0.0, 1.0);
    vec3 c = mix(bottom, top, smoothstep(0.0, 1.0, v));
    // soft vignette
    vec2 d = uv - 0.5; c *= 1.0 - 0.35 * dot(d, d);
    color = vec4(c, 1.0);
}"""

_GRID_VS = """#version 330 core
uniform mat4 viewProj; uniform vec3 centre; uniform float extent;
out vec3 world;
void main() {
    vec2 c[4] = vec2[](vec2(-1,-1), vec2(1,-1), vec2(-1,1), vec2(1,1));
    world = vec3(centre.xy + c[gl_VertexID] * extent, 0.0);
    gl_Position = viewProj * vec4(world, 1.0);
}"""
_GRID_FS = """#version 330 core
in vec3 world; out vec4 color;
uniform vec3 eye; uniform vec3 minor; uniform vec3 major; uniform float fade;
float lines(vec2 p, float step) {
    vec2 g = abs(fract(p / step - 0.5) - 0.5) / fwidth(p / step);
    return 1.0 - min(min(g.x, g.y), 1.0);
}
void main() {
    float a1 = lines(world.xy, 0.1);
    float a2 = lines(world.xy, 0.5);
    float d = length(world.xy - eye.xy);
    float f = exp(-pow(d / fade, 2.0));
    vec3 c = mix(minor, major, a2);
    float a = max(a1 * 0.55, a2) * f;
    // axis lines
    vec2 ax = abs(world.xy) / fwidth(world.xy);
    if (ax.y < 1.0) { c = vec3(0.85, 0.32, 0.38); a = max(a, (1.0 - ax.y) * f); }
    if (ax.x < 1.0) { c = vec3(0.26, 0.78, 0.55); a = max(a, (1.0 - ax.x) * f); }
    if (a < 0.01) discard;
    color = vec4(c, a);
}"""

_LINE_VS = """#version 330 core
layout(location = 0) in vec3 pos;
uniform mat4 viewProj;
void main() { gl_Position = viewProj * vec4(pos, 1.0); }"""
_LINE_FS = """#version 330 core
out vec4 color; uniform vec4 tint;
void main() { color = tint; }"""

_MESH_VS = """#version 330 core
layout(location = 0) in vec3 pos;
layout(location = 1) in vec3 nrm;
uniform mat4 viewProj; uniform mat4 model;
out vec3 n; out vec3 wpos;
void main() {
    vec4 w = model * vec4(pos, 1.0);
    wpos = w.xyz; n = mat3(model) * nrm;
    gl_Position = viewProj * w;
}"""
SHEET_METAL = (0.62, 0.64, 0.68)  # bare sheet metal, a cool grey

_MESH_FS = """#version 330 core
in vec3 n; in vec3 wpos; out vec4 color;
uniform vec3 base; uniform vec3 eye; uniform vec3 light;
void main() {
    vec3 N = normalize(n), V = normalize(eye - wpos), L = normalize(light);
    if (dot(N, V) < 0.0) N = -N;  // thin sheets show both sides; closed meshes never see their back faces
    float diff = max(dot(N, L), 0.0);
    float hemi = 0.5 + 0.5 * N.z;
    vec3 H = normalize(L + V);
    float spec = pow(max(dot(N, H), 0.0), 48.0) * 0.35;
    float rim = pow(1.0 - max(dot(N, V), 0.0), 3.0) * 0.25;
    vec3 c = base * (0.18 + 0.32 * hemi + 0.65 * diff) + spec + rim * vec3(0.6, 0.7, 1.0);
    color = vec4(c, 1.0);
}"""

_SURFEL_VS = """#version 330 core
layout(location = 0) in vec3 centre;
layout(location = 1) in vec3 normal;
layout(location = 2) in float radius;
layout(location = 3) in vec3 albedo;
uniform mat4 viewProj;
out vec2 uv; out vec3 n; out vec3 wpos; out vec3 col;
void main() {
    vec2 c[4] = vec2[](vec2(-1,-1), vec2(1,-1), vec2(-1,1), vec2(1,1));
    uv = c[gl_VertexID];
    n = normalize(normal);
    vec3 a = abs(n.z) < 0.9 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
    vec3 t = normalize(cross(n, a));
    vec3 b = cross(n, t);
    wpos = centre + (uv.x * t + uv.y * b) * radius;
    col = albedo;
    gl_Position = viewProj * vec4(wpos, 1.0);
}"""

_SURFEL_FS = """#version 330 core
in vec2 uv; in vec3 n; in vec3 wpos; in vec3 col; out vec4 color;
uniform vec3 eye; uniform vec3 light;
void main() {
    float r2 = dot(uv, uv);
    if (r2 > 1.0) discard;  // a round splat on the skin's tangent plane
    vec3 V = normalize(eye - wpos);
    vec3 N = dot(n, V) < 0.0 ? -n : n;
    vec3 L = normalize(light);
    float diff = max(dot(N, L), 0.0);
    float hemi = 0.5 + 0.5 * N.z;
    float edge = 1.0 - 0.25 * r2;  // a little darker at the rim, so single splats read
    color = vec4(col * (0.22 + 0.3 * hemi + 0.6 * diff) * edge, 1.0);
}"""

_SPHERE_VS = """#version 330 core
layout(location = 0) in vec3 centre;
layout(location = 1) in float speed;
uniform mat4 view; uniform mat4 proj; uniform float radius;
out vec2 uv; out vec3 vcentre; out float vspeed;
void main() {
    vec2 c[4] = vec2[](vec2(-1,-1), vec2(1,-1), vec2(-1,1), vec2(1,1));
    uv = c[gl_VertexID];
    vec4 vc = view * vec4(centre, 1.0);
    vcentre = vc.xyz; vspeed = speed;
    gl_Position = proj * vec4(vc.xy + uv * radius, vc.z, 1.0);
}"""
_SPHERE_FS = """#version 330 core
in vec2 uv; in vec3 vcentre; in float vspeed; out vec4 color;
uniform mat4 proj; uniform float radius; uniform vec3 deep; uniform vec3 foam; uniform vec3 lightView;
void main() {
    float r2 = dot(uv, uv);
    if (r2 > 1.0) discard;
    vec3 N = vec3(uv, sqrt(1.0 - r2));
    vec3 p = vcentre + N * radius;
    vec4 clip = proj * vec4(p, 1.0);
    gl_FragDepth = clip.z / clip.w * 0.5 + 0.5;
    vec3 L = normalize(lightView);
    float diff = max(dot(N, L), 0.0);
    float spec = pow(max(dot(N, normalize(L + vec3(0, 0, 1))), 0.0), 64.0);
    float t = clamp(vspeed / 1.5, 0.0, 1.0);
    vec3 base = mix(deep, foam, t * 0.85);
    float fres = pow(1.0 - N.z, 2.5);
    vec3 c = base * (0.45 + 0.6 * diff) + spec * 0.5 + fres * 0.3 * vec3(0.7, 0.9, 1.0);
    color = vec4(c, 1.0);
}"""


LIGHT = (0.35, -0.5, 0.8)  # Solid and Debug: a fixed studio light


def _compile(vs: str, fs: str) -> int:
    def shader(src, kind):
        s = GL.glCreateShader(kind)
        GL.glShaderSource(s, src)
        GL.glCompileShader(s)
        if not GL.glGetShaderiv(s, GL.GL_COMPILE_STATUS):
            raise RuntimeError(GL.glGetShaderInfoLog(s).decode())
        return s

    prog = GL.glCreateProgram()
    for s in (shader(vs, GL.GL_VERTEX_SHADER), shader(fs, GL.GL_FRAGMENT_SHADER)):
        GL.glAttachShader(prog, s)
    GL.glLinkProgram(prog)
    if not GL.glGetProgramiv(prog, GL.GL_LINK_STATUS):
        raise RuntimeError(GL.glGetProgramInfoLog(prog).decode())
    return prog


def _rgb(token: str) -> tuple[float, float, float]:
    c = QColor(TOKENS[token])
    return c.redF(), c.greenF(), c.blueF()


def look_at(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    f = np.asarray(target, float) - eye
    f /= np.linalg.norm(f)
    s = np.cross(f, up)
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def perspective(fov: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(fov / 2)
    m = np.zeros((4, 4))
    m[0, 0], m[1, 1] = f / aspect, f
    m[2, 2], m[2, 3] = (far + near) / (near - far), 2 * far * near / (near - far)
    m[3, 2] = -1.0
    return m


def _cube():
    v, n = [], []
    for axis in range(3):
        for sign in (-1.0, 1.0):
            normal = [0.0, 0.0, 0.0]
            normal[axis] = sign
            a, b = [(axis + 1) % 3, (axis + 2) % 3]
            quad = []
            for i, j in ((-1, -1), (1, -1), (1, 1), (-1, -1), (1, 1), (-1, 1)):
                p = [0.0, 0.0, 0.0]
                p[axis], p[a], p[b] = sign, i * sign, j
                quad.append(p)
            v += quad
            n += [normal] * 6
    return np.array(v, np.float32), np.array(n, np.float32)


_CUBE_EDGES = np.array(
    [[x, y, z] for (a, b) in [((-1, -1, -1), (1, -1, -1)), ((-1, 1, -1), (1, 1, -1)), ((-1, -1, 1), (1, -1, 1)),
                               ((-1, 1, 1), (1, 1, 1)), ((-1, -1, -1), (-1, 1, -1)), ((1, -1, -1), (1, 1, -1)),
                               ((-1, -1, 1), (-1, 1, 1)), ((1, -1, 1), (1, 1, 1)), ((-1, -1, -1), (-1, -1, 1)),
                               ((1, -1, -1), (1, -1, 1)), ((-1, 1, -1), (-1, 1, 1)), ((1, 1, -1), (1, 1, 1))]
     for (x, y, z) in (a, b)], np.float32)  # fmt: skip


def gl_format() -> QSurfaceFormat:
    f = QSurfaceFormat()
    f.setVersion(3, 3)
    f.setProfile(QSurfaceFormat.CoreProfile)
    f.setDepthBufferSize(24)
    f.setSamples(4)
    return f


class GLViewport(ViewportControls, QOpenGLWidget):
    """Drop-in replacement for Viewport, drawn with OpenGL."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFormat(gl_format())
        self.setMinimumSize(320, 240)
        self.setFocusPolicy(Qt.StrongFocus)
        self.camera = OrbitCamera()
        self.snapshot = None
        self.scene = None
        self.selected: str | None = None
        self._init_controls()
        self.ready = False
        self.error: str | None = None
        self._drag = None

    # same data API as the software viewport
    def set_scene(self, scene) -> None:
        self.scene = scene
        if scene is not None and scene.tank is not None:
            self.camera.frame(scene.tank.lo, scene.tank.hi)
        self.update()

    def set_snapshot(self, snap) -> None:
        self.snapshot = snap
        self.update_compare_labels()
        self.update()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.update_compare_labels()

    # -- GL setup ----------------------------------------------------------------------
    def initializeGL(self):
        try:
            self.p_bg = _compile(_BG_VS, _BG_FS)
            self.p_grid = _compile(_GRID_VS, _GRID_FS)
            self.p_line = _compile(_LINE_VS, _LINE_FS)
            self.p_mesh = _compile(_MESH_VS, _MESH_FS)
            self.p_sphere = _compile(_SPHERE_VS, _SPHERE_FS)
            self.p_surfel = _compile(_SURFEL_VS, _SURFEL_FS)
        except Exception as e:  # noqa: BLE001 - report and let the window fall back
            self.error = str(e)
            return
        try:  # the Lit look needs float render targets; without them Solid still works
            self.film = FilmPipeline(_compile)
            self.film_error = None
        except Exception as e:  # noqa: BLE001
            self.film, self.film_error = None, str(e)
            if self.shading == "lit":
                self.shading = "solid"
        self.vao_empty = GL.glGenVertexArrays(1)
        # cube mesh
        verts, norms = _cube()
        self.vao_cube = GL.glGenVertexArrays(1)
        GL.glBindVertexArray(self.vao_cube)
        for loc, data in ((0, verts), (1, norms)):
            buf = GL.glGenBuffers(1)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, buf)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, data.nbytes, data, GL.GL_STATIC_DRAW)
            GL.glEnableVertexAttribArray(loc)
            GL.glVertexAttribPointer(loc, 3, GL.GL_FLOAT, False, 0, None)
        # dynamic lines
        self.vao_lines = GL.glGenVertexArrays(1)
        GL.glBindVertexArray(self.vao_lines)
        self.buf_lines = GL.glGenBuffers(1)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.buf_lines)
        GL.glEnableVertexAttribArray(0)
        GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, False, 0, None)
        # particles: per-instance centre and speed
        self.vao_parts = GL.glGenVertexArrays(1)
        GL.glBindVertexArray(self.vao_parts)
        self.buf_pos = GL.glGenBuffers(1)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.buf_pos)
        GL.glEnableVertexAttribArray(0)
        GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, False, 0, None)
        GL.glVertexAttribDivisor(0, 1)
        self.buf_speed = GL.glGenBuffers(1)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.buf_speed)
        GL.glEnableVertexAttribArray(1)
        GL.glVertexAttribPointer(1, 1, GL.GL_FLOAT, False, 0, None)
        GL.glVertexAttribDivisor(1, 1)
        # character meshes: positions and normals, indexed
        self.vao_char = GL.glGenVertexArrays(1)
        GL.glBindVertexArray(self.vao_char)
        self.buf_char = GL.glGenBuffers(2)
        for loc in (0, 1):
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.buf_char[loc])
            GL.glEnableVertexAttribArray(loc)
            GL.glVertexAttribPointer(loc, 3, GL.GL_FLOAT, False, 0, None)
        self.buf_char_idx = GL.glGenBuffers(1)
        GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self.buf_char_idx)
        # surfels: one instance each (centre, normal, radius, albedo)
        self.vao_surf = GL.glGenVertexArrays(1)
        GL.glBindVertexArray(self.vao_surf)
        self.buf_surf = GL.glGenBuffers(4)
        for loc, size in ((0, 3), (1, 3), (2, 1), (3, 3)):
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.buf_surf[loc])
            GL.glEnableVertexAttribArray(loc)
            GL.glVertexAttribPointer(loc, size, GL.GL_FLOAT, False, 0, None)
            GL.glVertexAttribDivisor(loc, 1)
        GL.glBindVertexArray(0)
        self._normals_cache: dict[str, tuple[int, np.ndarray]] = {}
        self.ready = True

    def _u(self, prog, name):
        return GL.glGetUniformLocation(prog, name)

    def _mat(self, prog, name, m):
        GL.glUniformMatrix4fv(self._u(prog, name), 1, GL.GL_TRUE, np.asarray(m, np.float32))

    # -- drawing ------------------------------------------------------------------------
    def paintGL(self):
        if not self.ready:
            return
        h = max(1, self.height())
        ratio = self.devicePixelRatioF()
        GL.glViewport(0, 0, int(self.width() * ratio), int(h * ratio))
        GL.glClearColor(0, 0, 0, 1)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        for x0, w, what in self.views():  # one view, or two side by side in Compare (same camera)
            if self.shading == "lit" and self.film is not None:
                self._paint_film(x0, max(1, w), h, what, ratio)
                continue
            GL.glViewport(int(x0 * ratio), 0, int(w * ratio), int(h * ratio))
            self._paint_view(max(1, w), h, what)
        GL.glBindVertexArray(0)

    def _camera(self, w, h):
        cam = self.camera
        eye = cam.eye()
        near, far = max(cam.distance * 0.01, 1e-3), cam.distance * 50
        return eye, look_at(eye, cam.target), perspective(cam.fov, w / h, near, far), near, far

    def _paint_film(self, x0, w, h, what, ratio):
        """The Lit look: shadows, a cyclorama, a liquid surface and AgX (see gl_film)."""
        film = self.film
        pw, ph = max(1, int(w * ratio)), max(1, int(h * ratio))
        film.resize(pw, ph)
        eye, view, proj, near, far = self._camera(w, h)
        tank = self.scene.tank if self.scene is not None else None
        centre, radius = light_radius(tank.lo if tank else None, tank.hi if tank else None,
                                      max(1.0, self.camera.distance * 0.8))
        if tank is None:
            centre = np.asarray(self.camera.target, float)
        film.fit_light(centre, radius)
        count, pradius = self._upload_particles() if self.show_particles else (0, 0.0)
        mesh_what = tuple(x for x in what if x == "mesh")
        # 1. shadow map: everything that should cast
        prog = film.begin_shadow()
        if self.show_bodies:
            self._draw_boxes(film.light_vp, eye, None, prog=prog)
            self._draw_pieces(film.light_vp, eye, None, prog=prog)
            self._draw_sheets(film.light_vp, eye, None, prog=prog)
        self._draw_characters(film.light_vp, eye, None, mesh_what, prog=prog, surfels=False)
        self._draw_overlay_faces(film.light_vp, eye, None, prog=prog)
        if count:
            film.shadow_spheres(self.vao_parts, count, pradius)
        # 2. the opaque scene in HDR
        ground_z = min(0.0, float(tank.lo[2])) - 1e-4 if tank is not None else 0.0
        film.begin_scene(view, proj, eye, ground_z, max(6.0, self.camera.distance * 6), self.show_grid)
        tank_model = None
        if tank is not None and self.show_tank:
            lo, hi = np.array(tank.lo, float), np.array(tank.hi, float)
            tank_model = np.eye(4)
            tank_model[:3, :3] = np.diag((hi - lo) / 2)
            tank_model[:3, 3] = (lo + hi) / 2
            film.glass(self.vao_cube, tank_model, eye, GL.GL_FRONT, 0.6)  # far walls, seen through the water
        lit = film.lit_program(eye, rough=0.42)
        if self.show_bodies:
            self._draw_boxes(film.vp, eye, None, prog=lit)
            self._draw_pieces(film.vp, eye, None, prog=lit)
            lit = film.lit_program(eye, rough=0.3)  # bare metal is smoother
            self._draw_sheets(film.vp, eye, None, prog=lit)
        lit = film.lit_program(eye, rough=0.6)
        self._draw_characters(film.vp, eye, None, what, prog=lit)
        self._draw_overlay_faces(film.vp, eye, None, prog=film.lit_program(eye, rough=0.5))
        # 3. the liquid surface, then the near glass
        film.fluid(self.vao_parts, count, pradius, near, far)
        if tank_model is not None:
            film.glass(self.vao_cube, tank_model, eye, GL.GL_BACK, 1.0)
        # 4. tone map into the window, then thin overlays
        film.finish(self.defaultFramebufferObject(), int(x0 * ratio), 0, pw, ph)
        GL.glViewport(int(x0 * ratio), 0, pw, ph)
        vp = proj @ view
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        if tank_model is not None:
            c, s = tank_model[:3, 3], np.diag(tank_model[:3, :3])
            self._lines(vp, _CUBE_EDGES * s + c, (0.85, 0.9, 0.95, 0.28))
        if self.show_bodies:
            self._draw_selection(vp)
        self._vp, self._view_px = vp, (pw, ph)
        self._draw_overlay_lines(vp)  # display/template wires and handles, on top of the film image
        GL.glDisable(GL.GL_BLEND)

    def _paint_view(self, w, h, what):
        cam = self.camera
        eye = cam.eye()
        view = look_at(eye, cam.target)
        proj = perspective(cam.fov, w / h, max(cam.distance * 0.01, 1e-3), cam.distance * 50)
        vp = proj @ view

        # backdrop
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glUseProgram(self.p_bg)
        GL.glUniform3f(self._u(self.p_bg, "top"), *_rgb("vp.top"))
        GL.glUniform3f(self._u(self.p_bg, "bottom"), *_rgb("vp.bottom"))
        GL.glBindVertexArray(self.vao_empty)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 3)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthFunc(GL.GL_LESS)

        light = np.array(LIGHT)
        if self.show_bodies:
            self._draw_boxes(vp, eye, light)
            self._draw_pieces(vp, eye, light)
            self._draw_joints(vp)
        if self.show_particles:
            self._draw_particles(view, proj, light)
            self._draw_gas(view, proj, light)
        if self.show_bodies:
            self._draw_debris(view, proj, light)
        if self.show_bodies:
            self._draw_sheets(vp, eye, light)
        self._draw_characters(vp, eye, light, what)
        self._vp, self._view_px = vp, (w * self.devicePixelRatioF(), h * self.devicePixelRatioF())
        self._draw_overlay_faces(vp, eye, light)

        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        if self.show_grid:
            GL.glDepthMask(GL.GL_FALSE)
            GL.glUseProgram(self.p_grid)
            self._mat(self.p_grid, "viewProj", vp)
            GL.glUniform3f(self._u(self.p_grid, "centre"), *cam.target)
            GL.glUniform1f(self._u(self.p_grid, "extent"), max(4.0, cam.distance * 4))
            GL.glUniform3f(self._u(self.p_grid, "eye"), *eye)
            GL.glUniform3f(self._u(self.p_grid, "minor"), *_rgb("vp.grid"))
            GL.glUniform3f(self._u(self.p_grid, "major"), *_rgb("vp.grid.major"))
            GL.glUniform1f(self._u(self.p_grid, "fade"), max(1.5, cam.distance * 1.2))
            GL.glBindVertexArray(self.vao_empty)
            GL.glDrawArrays(GL.GL_TRIANGLE_STRIP, 0, 4)
            GL.glDepthMask(GL.GL_TRUE)
        if self.show_tank:
            self._draw_tank(vp)
        if self.show_bodies:
            self._draw_selection(vp)
        self._draw_overlay_lines(vp)
        GL.glDisable(GL.GL_BLEND)

    def _draw_characters(self, vp, eye, light, what, prog=None, surfels=True):
        chars = self.characters()
        # a character with no surfels yet stands in as a dim mesh in a surfel view, so it never just vanishes
        ghosts = {n for n, c in chars.items() if "surfels" in what and not c.get("surfels") and c.get("mesh")}
        p = prog or self.p_mesh
        if "mesh" in what or ghosts:
            GL.glUseProgram(p)
            self._mat(p, "viewProj", vp)
            self._mat(p, "model", np.eye(4))
            GL.glUniform3f(self._u(p, "eye"), *eye)
            if light is not None:
                GL.glUniform3f(self._u(p, "light"), *light)
            GL.glBindVertexArray(self.vao_char)
            for name, c in chars.items():
                m = c.get("mesh")
                if not m or not len(m["triangles"]) or ("mesh" not in what and name not in ghosts):
                    continue
                pts = np.ascontiguousarray(m["points"], np.float32)
                key = id(m["points"])
                cached = self._normals_cache.get(name)
                if cached is None or cached[0] != key:
                    cached = (key, CV.vertex_normals(pts, m["triangles"]))
                    self._normals_cache[name] = cached
                tris = np.ascontiguousarray(m["triangles"], np.uint32)
                for loc, data in ((0, pts), (1, cached[1])):
                    GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.buf_char[loc])
                    GL.glBufferData(GL.GL_ARRAY_BUFFER, data.nbytes, data, GL.GL_STREAM_DRAW)
                GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self.buf_char_idx)
                GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, tris.nbytes, tris, GL.GL_STREAM_DRAW)
                base = _rgb("char.clay")
                if name in ghosts:
                    base = tuple(0.5 * b for b in base)
                elif name == self.selected:  # the active object's orange, mixed in
                    base = tuple(0.75 * b + 0.25 * a for b, a in zip(base, _rgb("active"), strict=True))
                GL.glUniform3f(self._u(p, "base"), *base)
                GL.glDrawElements(GL.GL_TRIANGLES, tris.size, GL.GL_UNSIGNED_INT, None)
        if "surfels" in what and surfels:
            if light is None:
                light = np.array(LIGHT)
            GL.glUseProgram(self.p_surfel)
            self._mat(self.p_surfel, "viewProj", vp)
            GL.glUniform3f(self._u(self.p_surfel, "eye"), *eye)
            GL.glUniform3f(self._u(self.p_surfel, "light"), *light)
            GL.glBindVertexArray(self.vao_surf)
            for c in chars.values():
                sf = c.get("surfels")
                if not sf or not len(sf["centres"]):
                    continue
                for loc, key in enumerate(("centres", "normals", "radii", "albedo")):
                    data = np.ascontiguousarray(sf[key], np.float32)
                    GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.buf_surf[loc])
                    GL.glBufferData(GL.GL_ARRAY_BUFFER, data.nbytes, data, GL.GL_STREAM_DRAW)
                GL.glDrawArraysInstanced(GL.GL_TRIANGLE_STRIP, 0, 4, len(sf["centres"]))

    def _draw_sheets(self, vp, eye, light, prog=None):
        """Metal sheets (the "metal" solver), as lit two-sided meshes."""
        sheets = getattr(self.snapshot, "sheets", None) if self.snapshot is not None else None
        if not sheets:
            return
        pm = prog or self.p_mesh
        GL.glUseProgram(pm)
        self._mat(pm, "viewProj", vp)
        self._mat(pm, "model", np.eye(4))
        GL.glUniform3f(self._u(pm, "eye"), *eye)
        if light is not None:
            GL.glUniform3f(self._u(pm, "light"), *light)
        GL.glBindVertexArray(self.vao_char)
        for name, (pts, tris) in sheets.items():
            if name in self.hidden:
                continue
            pts = np.ascontiguousarray(pts, np.float32)
            idx = np.ascontiguousarray(tris, np.uint32)
            for loc, data in ((0, pts), (1, CV.vertex_normals(pts, tris))):
                GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.buf_char[loc])
                GL.glBufferData(GL.GL_ARRAY_BUFFER, data.nbytes, data, GL.GL_STREAM_DRAW)
            GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self.buf_char_idx)
            GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, idx.nbytes, idx, GL.GL_STREAM_DRAW)
            base = SHEET_METAL
            if name == self.selected:
                base = tuple(0.75 * b + 0.25 * a for b, a in zip(base, _rgb("active"), strict=True))
            GL.glUniform3f(self._u(pm, "base"), *base)
            GL.glDrawElements(GL.GL_TRIANGLES, idx.size, GL.GL_UNSIGNED_INT, None)

    def _draw_joints(self, vp):
        """A small cross at every joint bond that still holds (welds, bolts, hinges...); broken ones vanish."""
        pts = getattr(self.snapshot, "joints", None) if self.snapshot is not None else None
        if pts is None or not len(pts):
            return
        r = 0.012
        segs = np.concatenate([np.stack([pts - r * e, pts + r * e], axis=1) for e in np.eye(3)]).reshape(-1, 3)
        self._lines(vp, segs, (*_rgb("accent"), 1.0), depth=False)

    def _lines(self, vp, pts: np.ndarray, rgba, depth=True):
        # core profile only guarantees 1 px lines; thicker strokes come from layering
        if not len(pts):
            return
        GL.glUseProgram(self.p_line)
        self._mat(self.p_line, "viewProj", vp)
        GL.glUniform4f(self._u(self.p_line, "tint"), *rgba)
        GL.glBindVertexArray(self.vao_lines)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.buf_lines)
        data = np.ascontiguousarray(pts, np.float32)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, data.nbytes, data, GL.GL_DYNAMIC_DRAW)
        if not depth:
            GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glDrawArrays(GL.GL_LINES, 0, len(data))
        GL.glEnable(GL.GL_DEPTH_TEST)

    def _thick(self, pts: np.ndarray, rgba, width: float, depth: bool = True) -> None:
        """Lines ``width`` logical pixels wide (times the screen's pixel ratio, so they read at 4K)."""
        if len(pts) < 2:
            return
        wpx, hpx = self._view_px
        tris = O.thick_line_tris(self._vp, pts, width * self.devicePixelRatioF(), wpx, hpx)
        if not len(tris):
            return
        GL.glUseProgram(self.p_line)
        self._mat(self.p_line, "viewProj", np.eye(4))
        GL.glUniform4f(self._u(self.p_line, "tint"), *rgba)
        GL.glBindVertexArray(self.vao_lines)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.buf_lines)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, tris.nbytes, tris, GL.GL_DYNAMIC_DRAW)
        if not depth:
            GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, len(tris))
        GL.glEnable(GL.GL_DEPTH_TEST)

    def _draw_overlay_faces(self, vp, eye, light, prog=None):
        """The displayed node's faces: solid shading, or a film program (shadow depth or lit HDR) in Lit."""
        m = self.overlay_display
        if m is None or not len(m.tris):
            return
        p = prog or self.p_mesh
        GL.glUseProgram(p)
        self._mat(p, "viewProj", vp)
        self._mat(p, "model", np.eye(4))
        GL.glUniform3f(self._u(p, "eye"), *eye)
        if light is not None:
            GL.glUniform3f(self._u(p, "light"), *light)
        GL.glBindVertexArray(self.vao_char)
        nrm = CV.vertex_normals(m.points, m.tris)
        for loc, data in ((0, m.points), (1, np.ascontiguousarray(nrm, np.float32))):
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.buf_char[loc])
            GL.glBufferData(GL.GL_ARRAY_BUFFER, data.nbytes, data, GL.GL_STREAM_DRAW)
        GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self.buf_char_idx)
        GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, m.tris.nbytes, m.tris, GL.GL_STREAM_DRAW)
        GL.glUniform3f(self._u(p, "base"), *_rgb("geo.display"))
        GL.glEnable(GL.GL_POLYGON_OFFSET_FILL)
        GL.glPolygonOffset(1.0, 1.0)  # edges drawn later sit on top of the faces
        GL.glDrawElements(GL.GL_TRIANGLES, m.tris.size, GL.GL_UNSIGNED_INT, None)
        GL.glDisable(GL.GL_POLYGON_OFFSET_FILL)

    def _draw_overlay_lines(self, vp):
        cross = max(self.camera.distance * 0.012, 1e-4)
        r, g, b = _rgb("geo.template")
        for t in self.overlay_templates:
            for pts in (t.edges, t.boxes, O.crosses(t.crosses, cross)):
                self._thick(pts, (r, g, b, 0.45), 1.0, depth=False)
        m = self.overlay_display
        if m is None:
            return
        r, g, b = _rgb("geo.wire")
        self._thick(m.edges, (r, g, b, 0.9), 1.0)
        r, g, b = _rgb("geo.points")
        self._thick(O.crosses(m.crosses, cross), (r, g, b, 1.0), 1.5)
        self._thick(m.boxes, (r, g, b, 0.95), 1.5)

    def _draw_tank(self, vp):
        if self.scene is None or self.scene.tank is None:
            return
        lo, hi = np.array(self.scene.tank.lo), np.array(self.scene.tank.hi)
        c, s = (lo + hi) / 2, (hi - lo) / 2
        r, g, b = _rgb("text.dim")
        self._lines(vp, _CUBE_EDGES * s + c, (r, g, b, 0.22), depth=False)  # see-through ghost
        self._lines(vp, _CUBE_EDGES * s + c, (r, g, b, 0.7))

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

    def _draw_boxes(self, vp, eye, light, prog=None):
        p = prog or self.p_mesh
        GL.glUseProgram(p)
        self._mat(p, "viewProj", vp)
        GL.glUniform3f(self._u(p, "eye"), *eye)
        if light is not None:
            GL.glUniform3f(self._u(p, "light"), *light)
        GL.glUniform3f(self._u(p, "base"), *_rgb("solver.rigid"))
        GL.glBindVertexArray(self.vao_cube)
        for _, m in self._boxes():
            self._mat(p, "model", m)
            GL.glDrawArrays(GL.GL_TRIANGLES, 0, 36)

    # -- breakable solids: their pieces, moved by the rigid solver --------------------------------
    def _piece_meshes(self, b):
        """Upload a breakable's pieces once per fracture: one buffer, each piece's outside then inside faces."""
        from ..destruction.build import break_up

        cache = self.__dict__.setdefault("_pieces", {})
        fr = break_up(b)
        key = (b.name, id(fr))
        hit = cache.get(b.name)
        if hit is not None and hit[0] == key:
            return hit[1], fr
        if hit is not None:
            GL.glDeleteVertexArrays(1, [hit[1][0]])
            GL.glDeleteBuffers(2, hit[1][2])
        verts, norms, ranges, start = [], [], [], 0
        for p in fr.pieces:
            counts = []
            for inside in (False, True):
                f = p.faces[p.interior == inside]
                tri = p.vertices[f].reshape(-1, 3)
                n = np.cross(tri[1::3] - tri[0::3], tri[2::3] - tri[0::3])
                n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
                verts.append(tri)
                norms.append(np.repeat(n, 3, axis=0))
                counts.append(len(tri))
            ranges.append((start, counts[0], counts[1]))
            start += sum(counts)
        vao = GL.glGenVertexArrays(1)
        GL.glBindVertexArray(vao)
        bufs = []
        for loc, data in ((0, np.concatenate(verts)), (1, np.concatenate(norms))):
            data = np.ascontiguousarray(data, np.float32)
            buf = GL.glGenBuffers(1)
            bufs.append(buf)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, buf)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, data.nbytes, data, GL.GL_STATIC_DRAW)
            GL.glEnableVertexAttribArray(loc)
            GL.glVertexAttribPointer(loc, 3, GL.GL_FLOAT, False, 0, None)
        GL.glBindVertexArray(0)
        entry = (vao, ranges, bufs)
        cache[b.name] = (key, entry)
        return entry, fr

    def _draw_pieces(self, vp, eye, light, prog=None):
        if self.scene is None or not getattr(self.scene, "breakables", None):
            return
        bodies = self.snapshot.bodies if self.snapshot is not None else None
        first = sum(1 for b in self.scene.rigid_boxes if b.solver == "rigid")
        pm = prog or self.p_mesh
        GL.glUseProgram(pm)
        self._mat(pm, "viewProj", vp)
        GL.glUniform3f(self._u(pm, "eye"), *eye)
        if light is not None:
            GL.glUniform3f(self._u(pm, "light"), *light)
        outside, inside = _rgb("solver.rigid"), _rgb("text.dim")
        for b in self.scene.breakables:
            if b.solver != "rigid":
                continue
            try:
                (vao, ranges, _), fr = self._piece_meshes(b)
            except (ValueError, KeyError):  # a breakable that cannot be built yet: the panel reports why
                continue
            if b.name not in self.hidden:
                GL.glBindVertexArray(vao)
                for p, (start, n_out, n_in) in zip(fr.pieces, ranges, strict=True):
                    k = first + p.index
                    xf = bodies[k] if bodies is not None and k < len(bodies) else np.array([*p.centre, 0, 0, 0, 1.0])
                    m = np.eye(4)
                    m[:3, :3] = quat_to_matrix(xf[3:])
                    m[:3, 3] = xf[:3]
                    self._mat(pm, "model", m)
                    GL.glUniform3f(self._u(pm, "base"), *outside)
                    GL.glDrawArrays(GL.GL_TRIANGLES, start, n_out)
                    if n_in:
                        GL.glUniform3f(self._u(pm, "base"), *inside)
                        GL.glDrawArrays(GL.GL_TRIANGLES, start + n_out, n_in)
            first += len(fr.pieces)

    def _draw_selection(self, vp):
        for name, m in self._boxes():
            if name == self.selected:
                pts = (_CUBE_EDGES * 1.02) @ m[:3, :3].T + m[:3, 3]
                r, g, b = _rgb("active")
                self._lines(vp, pts, (r, g, b, 0.35), depth=False)
                self._lines(vp, pts, (r, g, b, 1.0))
                self._lines(vp, (_CUBE_EDGES * 1.035) @ m[:3, :3].T + m[:3, 3], (r, g, b, 0.6))

    def _upload_particles(self) -> tuple[int, float]:
        """Send the fluid's particles to the GPU: (count, radius), or (0, 0) when there is nothing to draw."""
        snap = self.snapshot
        if snap is None or snap.points is None or not len(snap.points):
            return 0, 0.0
        if self.scene is not None and any(f.name in self.hidden for f in self.scene.fluids):
            return 0, 0.0
        pos = snap.points
        off = self.ghost_offset(self.scene.fluids[0].name) if self.scene is not None and self.scene.fluids else None
        if off is not None:
            pos = pos + off
        pos = np.ascontiguousarray(pos, np.float32)
        spd = np.ascontiguousarray(snap.speeds if snap.speeds is not None else np.zeros(len(pos)), np.float32)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.buf_pos)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, pos.nbytes, pos, GL.GL_STREAM_DRAW)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.buf_speed)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, spd.nbytes, spd, GL.GL_STREAM_DRAW)
        spacing = self.scene.fluids[0].spacing if self.scene and self.scene.fluids else 0.04
        return len(pos), 0.5 * spacing

    def _draw_particles(self, view, proj, light):
        count, radius = self._upload_particles()
        if not count:
            return
        GL.glUseProgram(self.p_sphere)
        self._mat(self.p_sphere, "view", view)
        self._mat(self.p_sphere, "proj", proj)
        GL.glUniform1f(self._u(self.p_sphere, "radius"), radius)
        deep = (0.18, 0.56, 0.95)
        # Debug colours particles by speed (foam = fast); Solid shows the fluid in one colour
        foam = (0.85, 0.95, 1.0) if self.shading == "debug" else deep
        GL.glUniform3f(self._u(self.p_sphere, "deep"), *deep)
        GL.glUniform3f(self._u(self.p_sphere, "foam"), *foam)
        lv = view[:3, :3] @ light
        GL.glUniform3f(self._u(self.p_sphere, "lightView"), *lv)
        GL.glBindVertexArray(self.vao_parts)
        GL.glDrawArraysInstanced(GL.GL_TRIANGLE_STRIP, 0, 4, count)

    def _draw_gas(self, view, proj, light):
        """Smoke and fire preview: smoky voxels as small grey spheres, hot ones shading to flame orange."""
        snap = self.snapshot
        if snap is None or snap.gas_points is None or not len(snap.gas_points):
            return
        if self.scene is not None and any(d.name in self.hidden for d in getattr(self.scene, "gas_domains", ())):
            return
        pos = np.ascontiguousarray(snap.gas_points, np.float32)
        heat = np.ascontiguousarray(snap.gas_heat * 1.5 / 0.85, np.float32)  # the shader maps 1.5 to full mix
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.buf_pos)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, pos.nbytes, pos, GL.GL_STREAM_DRAW)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.buf_speed)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, heat.nbytes, heat, GL.GL_STREAM_DRAW)
        GL.glUseProgram(self.p_sphere)
        self._mat(self.p_sphere, "view", view)
        self._mat(self.p_sphere, "proj", proj)
        GL.glUniform1f(self._u(self.p_sphere, "radius"), 0.35 * snap.gas_voxel)
        GL.glUniform3f(self._u(self.p_sphere, "deep"), 0.42, 0.42, 0.44)
        GL.glUniform3f(self._u(self.p_sphere, "foam"), 1.0, 0.55, 0.15)
        GL.glUniform3f(self._u(self.p_sphere, "lightView"), *(view[:3, :3] @ light))
        GL.glBindVertexArray(self.vao_parts)
        GL.glDrawArraysInstanced(GL.GL_TRIANGLE_STRIP, 0, 4, len(pos))

    def _draw_debris(self, view, proj, light):
        """Debris chunks as small grey spheres and dust as fine pale specks (destruction, D3)."""
        snap = self.snapshot
        if snap is None:
            return
        for pts, radius, deep, foam in ((getattr(snap, "debris", None), max(getattr(snap, "debris_size", 0.0), 0.003),
                                         (0.42, 0.41, 0.39), (0.62, 0.6, 0.57)),
                                        (getattr(snap, "dust", None), 0.004, (0.7, 0.68, 0.64), (0.85, 0.83, 0.8))):
            if pts is None or not len(pts):
                continue
            pos = np.ascontiguousarray(pts, np.float32)
            spd = np.zeros(len(pos), np.float32)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.buf_pos)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, pos.nbytes, pos, GL.GL_STREAM_DRAW)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.buf_speed)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, spd.nbytes, spd, GL.GL_STREAM_DRAW)
            GL.glUseProgram(self.p_sphere)
            self._mat(self.p_sphere, "view", view)
            self._mat(self.p_sphere, "proj", proj)
            GL.glUniform1f(self._u(self.p_sphere, "radius"), radius)
            GL.glUniform3f(self._u(self.p_sphere, "deep"), *deep)
            GL.glUniform3f(self._u(self.p_sphere, "foam"), *foam)
            GL.glUniform3f(self._u(self.p_sphere, "lightView"), *(view[:3, :3] @ light))
            GL.glBindVertexArray(self.vao_parts)
            GL.glDrawArraysInstanced(GL.GL_TRIANGLE_STRIP, 0, 4, len(pos))

    # -- interaction (same controls as the software viewport) ------------------------------
    def wheelEvent(self, e):
        self.camera.distance *= 0.9 ** (e.angleDelta().y() / 120.0)
        self.update()

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_F:
            self.frame_all()
        else:
            super().keyPressEvent(e)


def gl_available() -> bool:
    """True when an OpenGL 3.3 core context can be created on this platform."""
    from PySide6.QtGui import QGuiApplication, QOffscreenSurface, QOpenGLContext

    if QGuiApplication.platformName() in ("offscreen", "minimal"):
        return False
    ctx = QOpenGLContext()
    ctx.setFormat(gl_format())
    if not ctx.create():
        return False
    v = ctx.format().version()
    if v < (3, 3):
        return False
    surf = QOffscreenSurface()
    surf.setFormat(ctx.format())
    surf.create()
    ok = ctx.makeCurrent(surf)
    ctx.doneCurrent()
    return bool(ok)


__all__ = ["GLViewport", "gl_available", "look_at", "perspective", "ctypes"]

# SPDX-License-Identifier: GPL-3.0-or-later
"""Film look for the GPU viewport: the "Lit" shading mode.

The debug look (shiny balls, flat light, a wire tank) is good for checking a
solver and bad for judging a shot. Lit draws the same data the way a lighter
would set it up:

- **HDR and AgX.** The scene renders into a 16-bit float buffer and is tone
  mapped with an AgX fit (the default view transform in Blender 4 and later),
  with FXAA, a soft vignette and dither against banding.
- **One key light with soft shadows.** A directional shadow map fitted to the
  scene; boxes, characters and the fluid all cast and receive, filtered with a
  rotated Poisson disc so edges are soft.
- **A studio cyclorama.** A sky gradient that the ground plane fades into, so
  there is no hard horizon; the ground catches shadows and keeps a faint grid.
- **Liquid as a surface.** Screen-space fluid rendering (van der Laan, Green and
  Sainz, "Screen space fluid rendering with curvature flow", I3D 2009; Green,
  GDC 2010): particle depths are drawn as spheres, smoothed with a bilateral
  filter, turned into normals, then shaded with refraction of what is behind,
  Beer-Lambert absorption by thickness, Fresnel reflection of the sky and a
  sharp specular from the key light.
- **Glass tank.** Back faces before the liquid (so they refract), front faces
  after, both with Fresnel.

Everything here is plain OpenGL 3.3 core, so it runs on any GPU the viewport
already supports (and on Mesa's llvmpipe for CI screenshots).
"""

from __future__ import annotations

import math

import numpy as np
from OpenGL import GL

# --------------------------------------------------------------------------- shared GLSL
_SKY = """
uniform vec3 skyZenith; uniform vec3 skyHorizon; uniform vec3 skyGround;
vec3 sky(vec3 d) {
    float z = d.z;
    vec3 up = mix(skyHorizon, skyZenith, pow(clamp(z, 0.0, 1.0), 0.6));
    vec3 dn = mix(skyHorizon, skyGround, pow(clamp(-z, 0.0, 1.0), 0.35));
    vec3 c = z >= 0.0 ? up : dn;
    // a broad softbox up and behind the key light, so reflections have something to show
    c += vec3(1.0, 0.97, 0.92) * 1.8 * pow(max(dot(d, normalize(vec3(-0.45, 0.55, 0.70))), 0.0), 24.0);
    return c;
}
"""

_SHADOW = """
uniform sampler2D shadowMap; uniform mat4 lightVP; uniform float shadowTexel; uniform float shadowOffset;
const vec2 POISSON[12] = vec2[](
    vec2(-0.326, -0.406), vec2(-0.840, -0.074), vec2(-0.696, 0.457), vec2(-0.203, 0.621),
    vec2(0.962, -0.195), vec2(0.473, -0.480), vec2(0.519, 0.767), vec2(0.185, -0.893),
    vec2(0.507, 0.064), vec2(0.896, 0.412), vec2(-0.322, -0.933), vec2(-0.792, -0.598));
float shadowAt(vec3 wpos, vec3 N, vec3 L) {
    vec4 p = lightVP * vec4(wpos + N * shadowOffset + L * shadowOffset * 0.5, 1.0);
    vec3 s = p.xyz / p.w * 0.5 + 0.5;
    if (s.x < 0.0 || s.x > 1.0 || s.y < 0.0 || s.y > 1.0 || s.z > 1.0) return 1.0;
    float bias = 0.0008 + 0.0025 * (1.0 - clamp(dot(N, L), 0.0, 1.0));
    float a = fract(sin(dot(wpos.xy, vec2(12.9898, 78.233))) * 43758.5453) * 6.2831853;
    mat2 r = mat2(cos(a), sin(a), -sin(a), cos(a));
    float lit = 0.0;
    for (int i = 0; i < 12; i++) {
        float d = texture(shadowMap, s.xy + r * POISSON[i] * shadowTexel * 2.5).r;
        lit += s.z - bias <= d ? 1.0 : 0.0;
    }
    return lit / 12.0;
}
"""

_PBR = """
const float PI = 3.14159265;
vec3 shade(vec3 albedo, float rough, vec3 N, vec3 V, vec3 L, vec3 lightCol, float shadow) {
    vec3 H = normalize(L + V);
    float NL = max(dot(N, L), 0.0), NV = max(dot(N, V), 1e-3), NH = max(dot(N, H), 0.0);
    float a = rough * rough, a2 = a * a;
    float D = a2 / (PI * pow(NH * NH * (a2 - 1.0) + 1.0, 2.0));
    float k = (rough + 1.0) * (rough + 1.0) / 8.0;
    float G = (NL / (NL * (1.0 - k) + k)) * (NV / (NV * (1.0 - k) + k));
    float F = 0.04 + 0.96 * pow(1.0 - max(dot(H, V), 0.0), 5.0);
    vec3 spec = vec3(D * G * F / max(4.0 * NL * NV, 1e-3));
    vec3 direct = (albedo / PI * (1.0 - F) + spec) * lightCol * NL * shadow;
    // image-based fill: the sky above, the ground bounce below, darker in crevices facing down
    vec3 amb = albedo * mix(skyGround * 1.4, skyZenith * 1.1 + skyHorizon * 0.4, 0.5 + 0.5 * N.z);
    float fres = pow(1.0 - NV, 5.0);
    vec3 refl = sky(reflect(-V, N)) * mix(0.04, 1.0, fres) * (1.0 - rough) * 0.6;
    return direct + amb + refl;
}
"""

# --------------------------------------------------------------------------- programs
FULLSCREEN_VS = """#version 330 core
out vec2 uv;
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    uv = p;
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}"""

SKY_FS = """#version 330 core
in vec2 uv; out vec4 color;
uniform mat4 invViewProj;
""" + _SKY + """
void main() {
    vec4 a = invViewProj * vec4(uv * 2.0 - 1.0, -1.0, 1.0);
    vec4 b = invViewProj * vec4(uv * 2.0 - 1.0, 1.0, 1.0);
    vec3 d = normalize(b.xyz / b.w - a.xyz / a.w);
    color = vec4(sky(d), 1.0);
}"""

GROUND_VS = """#version 330 core
uniform mat4 viewProj; uniform vec3 centre; uniform float extent; uniform float height;
out vec3 wpos;
void main() {
    vec2 c[4] = vec2[](vec2(-1,-1), vec2(1,-1), vec2(-1,1), vec2(1,1));
    wpos = vec3(centre.xy + c[gl_VertexID] * extent, height);
    gl_Position = viewProj * vec4(wpos, 1.0);
}"""
GROUND_FS = """#version 330 core
in vec3 wpos; out vec4 color;
uniform vec3 eye; uniform vec3 lightDir; uniform vec3 lightCol; uniform vec3 albedo;
uniform float fade; uniform float gridOn; uniform vec3 gridCol;
""" + _SKY + _SHADOW + _PBR + """
float lines(vec2 p, float step) {
    vec2 g = abs(fract(p / step - 0.5) - 0.5) / fwidth(p / step);
    return 1.0 - min(min(g.x, g.y), 1.0);
}
void main() {
    vec3 N = vec3(0.0, 0.0, 1.0), V = normalize(eye - wpos), L = normalize(lightDir);
    float sh = shadowAt(wpos, N, L);
    vec3 c = shade(albedo, 0.85, N, V, L, lightCol, sh);
    float g = max(lines(wpos.xy, 0.1) * 0.35, lines(wpos.xy, 0.5)) * gridOn;
    c = mix(c, gridCol, g * 0.18);
    // the floor melts into the cyclorama: no hard horizon
    float d = length(wpos.xy - eye.xy);
    float f = 1.0 - exp(-pow(d / fade, 2.0));
    c = mix(c, sky(normalize(wpos - eye)), clamp(f, 0.0, 1.0));
    color = vec4(c, 1.0);
}"""

LIT_VS = """#version 330 core
layout(location = 0) in vec3 pos;
layout(location = 1) in vec3 nrm;
uniform mat4 viewProj; uniform mat4 model;
out vec3 n; out vec3 wpos;
void main() {
    vec4 w = model * vec4(pos, 1.0);
    wpos = w.xyz; n = mat3(model) * nrm;
    gl_Position = viewProj * w;
}"""
LIT_FS = """#version 330 core
in vec3 n; in vec3 wpos; out vec4 color;
uniform vec3 base; uniform vec3 eye; uniform vec3 light; uniform vec3 lightCol; uniform float rough;
""" + _SKY + _SHADOW + _PBR + """
void main() {
    vec3 N = normalize(n), V = normalize(eye - wpos), L = normalize(light);
    if (dot(N, V) < 0.0) N = -N;
    vec3 albedo = pow(base, vec3(2.2));
    color = vec4(shade(albedo, rough, N, V, L, lightCol, shadowAt(wpos, N, L)), 1.0);
}"""

DEPTH_VS = """#version 330 core
layout(location = 0) in vec3 pos;
uniform mat4 viewProj; uniform mat4 model;
void main() { gl_Position = viewProj * model * vec4(pos, 1.0); }"""
DEPTH_FS = """#version 330 core
void main() {}"""

# sphere impostors from the light (orthographic), so particles cast shadows
SPHERE_SHADOW_VS = """#version 330 core
layout(location = 0) in vec3 centre;
uniform mat4 lightView; uniform mat4 lightProj; uniform float radius;
out vec2 uv; out vec3 vc;
void main() {
    vec2 c[4] = vec2[](vec2(-1,-1), vec2(1,-1), vec2(-1,1), vec2(1,1));
    uv = c[gl_VertexID];
    vc = (lightView * vec4(centre, 1.0)).xyz;
    gl_Position = lightProj * vec4(vc.xy + uv * radius, vc.z, 1.0);
}"""
SPHERE_SHADOW_FS = """#version 330 core
in vec2 uv; in vec3 vc;
uniform mat4 lightProj; uniform float radius;
void main() {
    float r2 = dot(uv, uv);
    if (r2 > 1.0) discard;
    vec4 clip = lightProj * vec4(vc.xy + uv * radius, vc.z + sqrt(1.0 - r2) * radius, 1.0);
    gl_FragDepth = clip.z / clip.w * 0.5 + 0.5;
}"""

# the fluid's nearest surface, in view space, as spheres (later smoothed)
FLUID_DEPTH_VS = """#version 330 core
layout(location = 0) in vec3 centre;
uniform mat4 view; uniform mat4 proj; uniform float radius;
out vec2 uv; out vec3 vc;
void main() {
    vec2 c[4] = vec2[](vec2(-1,-1), vec2(1,-1), vec2(-1,1), vec2(1,1));
    uv = c[gl_VertexID];
    vc = (view * vec4(centre, 1.0)).xyz;
    gl_Position = proj * vec4(vc.xy + uv * radius, vc.z, 1.0);
}"""
FLUID_DEPTH_FS = """#version 330 core
in vec2 uv; in vec3 vc; out vec4 color;
uniform mat4 proj; uniform float radius; uniform sampler2D sceneDepth; uniform vec2 size;
uniform float near; uniform float far; uniform float thicknessPass;
float linearZ(float d) { float z = d * 2.0 - 1.0; return -2.0 * near * far / (far + near - z * (far - near)); }
void main() {
    float r2 = dot(uv, uv);
    if (r2 > 1.0) discard;
    float h = sqrt(1.0 - r2);
    float z = vc.z + h * radius;
    float scene = linearZ(texture(sceneDepth, gl_FragCoord.xy / size).r);
    if (z < scene) discard;  // behind a box or the floor
    vec4 clip = proj * vec4(vc.xy + uv * radius, z, 1.0);
    gl_FragDepth = clip.z / clip.w * 0.5 + 0.5;
    color = thicknessPass > 0.5 ? vec4(2.0 * h * radius, 0.0, 0.0, 1.0) : vec4(z, 0.0, 0.0, 1.0);
}"""

# bilateral blur of the fluid depth: smooths the spheres into one surface, keeps silhouettes
FLUID_BLUR_FS = """#version 330 core
in vec2 uv; out vec4 color;
uniform sampler2D src; uniform vec2 dir; uniform float worldRadius; uniform float projScale; uniform float plain; uniform float stepPlain;
void main() {
    float z = texture(src, uv).r;
    if (plain > 0.5) {  // thickness: an ordinary Gaussian
        float sum = 0.0, wsum = 0.0;
        for (int i = -10; i <= 10; i++) {
            float w = exp(-float(i * i) / 32.0);
            sum += texture(src, uv + dir * float(i) * stepPlain).r * w; wsum += w;
        }
        color = vec4(sum / wsum, 0.0, 0.0, 1.0);
        return;
    }
    if (z >= 0.0) { color = vec4(0.0); return; }
    float px = clamp(worldRadius * projScale / -z, 1.0, 90.0);
    float stepPx = max(px / 10.0, 1.0);
    float sigma = px * 0.5, depthFall = worldRadius * 2.0;
    float sum = 0.0, wsum = 0.0;
    for (int i = -10; i <= 10; i++) {
        float s = texture(src, uv + dir * float(i) * stepPx).r;
        if (s >= 0.0) continue;
        float r = float(i) * stepPx;
        float w = exp(-r * r / (2.0 * sigma * sigma));
        // allow more depth change further out, so steep walls smooth too, while true gaps stay sharp
        float dz = (s - z) / (depthFall * (1.0 + 2.0 * abs(r) / px));
        w *= exp(-dz * dz);
        sum += s * w; wsum += w;
    }
    color = vec4(wsum > 0.0 ? sum / wsum : z, 0.0, 0.0, 1.0);
}"""

FLUID_SHADE_FS = """#version 330 core
in vec2 uv; out vec4 color;
uniform sampler2D sceneColor; uniform sampler2D fluidDepth; uniform sampler2D thickness;
uniform mat4 invView; uniform vec2 projXY; uniform vec2 texel0;
uniform vec3 lightDir; uniform vec3 lightCol; uniform vec3 absorb; uniform vec3 scatter;
""" + _SKY + _SHADOW + """
vec3 viewPos(vec2 t) {
    float z = texture(fluidDepth, t).r;
    vec2 ndc = t * 2.0 - 1.0;
    return vec3(ndc / projXY * -z, z);
}
void main() {
    vec3 scene = texture(sceneColor, uv).rgb;
    float z = texture(fluidDepth, uv).r;
    if (z >= 0.0) { color = vec4(scene, 1.0); return; }
    vec3 P = viewPos(uv);
    vec2 texel = texel0 * 2.0;
    float zr = texture(fluidDepth, uv + vec2(texel.x, 0.0)).r, zl = texture(fluidDepth, uv - vec2(texel.x, 0.0)).r;
    float zu = texture(fluidDepth, uv + vec2(0.0, texel.y)).r, zd = texture(fluidDepth, uv - vec2(0.0, texel.y)).r;
    vec3 dx1 = viewPos(uv + vec2(texel.x, 0.0)) - P, dx2 = P - viewPos(uv - vec2(texel.x, 0.0));
    vec3 dy1 = viewPos(uv + vec2(0.0, texel.y)) - P, dy2 = P - viewPos(uv - vec2(0.0, texel.y));
    // pick the flatter side, never a side that steps off the fluid (that would tear the silhouette)
    vec3 dx = (zl >= 0.0 || (zr < 0.0 && abs(dx1.z) < abs(dx2.z))) ? dx1 : dx2;
    vec3 dy = (zd >= 0.0 || (zu < 0.0 && abs(dy1.z) < abs(dy2.z))) ? dy1 : dy2;
    vec3 Nv = normalize(cross(dx, dy));
    mat3 r = mat3(invView);
    vec3 N = normalize(r * Nv);
    vec3 wpos = (invView * vec4(P, 1.0)).xyz;
    vec3 eye = (invView * vec4(0.0, 0.0, 0.0, 1.0)).xyz;
    vec3 V = normalize(eye - wpos), L = normalize(lightDir);
    if (dot(N, V) < 0.0) N = -N;
    float t = texture(thickness, uv).r;
    // refraction: look through the water at a slightly bent spot, absorbed by its thickness
    vec2 off = Nv.xy * clamp(t, 0.0, 0.25) * 0.35;
    vec3 behind = texture(sceneColor, clamp(uv + off, vec2(0.001), vec2(0.999))).rgb;
    vec3 trans = exp(-absorb * t);
    float sh = shadowAt(wpos, N, L);
    // light scattered inside the water: lit from the key where it is not shadowed, and from the sky
    vec3 inscatter = scatter * (lightCol * (0.25 + 0.75 * sh) * max(L.z, 0.2) + skyHorizon * 2.0);
    vec3 body = behind * trans + inscatter * (1.0 - trans.g);
    float NV = max(dot(N, V), 0.0);
    float F = 0.02 + 0.98 * pow(1.0 - NV, 5.0);
    vec3 refl = sky(reflect(-V, N));
    vec3 H = normalize(L + V);
    float spec = pow(max(dot(N, H), 0.0), 600.0) * 18.0 + pow(max(dot(N, H), 0.0), 60.0) * 0.6;
    // walls seen edge-on are where a screen-space surface is least sure of its normal: calm them down
    float steep = clamp(1.0 - abs(Nv.z), 0.0, 1.0);
    F *= 1.0 - 0.75 * steep * steep;
    spec *= (1.0 - steep) * (1.0 - steep);
    vec3 c = mix(body, refl, F) + lightCol * spec * sh * 0.25;
    // thin edges fade into what is behind instead of ending in a hard, stepped rim
    color = vec4(mix(scene, c, smoothstep(0.0, 0.03, t)), 1.0);
}"""

GLASS_FS = """#version 330 core
in vec3 n; in vec3 wpos; out vec4 color;
uniform vec3 eye; uniform float strength;
""" + _SKY + """
void main() {
    vec3 N = normalize(n), V = normalize(eye - wpos);
    if (dot(N, V) < 0.0) N = -N;
    float F = 0.04 + 0.96 * pow(1.0 - max(dot(N, V), 0.0), 5.0);
    vec3 refl = sky(reflect(-V, N));
    color = vec4(refl * strength + vec3(0.02, 0.03, 0.035), clamp(F * strength + 0.035, 0.0, 0.85));
}"""

# AgX (Troy Sobotka's view transform) as fitted by Benjamin Wrensch, plus FXAA and finishing
TONEMAP_FS = """#version 330 core
in vec2 uv; out vec4 color;
uniform sampler2D hdr; uniform sampler2D depth; uniform vec2 texel; uniform float exposure;
vec3 agxContrast(vec3 x) {
    vec3 x2 = x * x, x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}
vec3 agx(vec3 c) {
    const mat3 inset = mat3(0.842479062253094, 0.0423282422610123, 0.0423756549057051,
                            0.0784335999999992, 0.878468636469772, 0.0784336,
                            0.0792237451477643, 0.0791661274605434, 0.879142973793104);
    const mat3 outset = mat3(1.19687900512017, -0.0528968517574562, -0.0529716355144438,
                             -0.0980208811401368, 1.15190312990417, -0.0980434501171241,
                             -0.0990297440797205, -0.0989611768448433, 1.15107367264116);
    const float lo = -12.47393, hi = 4.026069;
    c = inset * c;
    c = clamp(log2(max(c, 1e-10)), lo, hi);
    c = (c - lo) / (hi - lo);
    c = agxContrast(c);
    c = outset * c;
    return pow(max(c, 0.0), vec3(2.2));  // AgX's curve already includes the display encoding
}
vec3 tone(vec2 t) { return agx(texture(hdr, t).rgb * exposure); }
float luma(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }
void main() {
    // FXAA, light: blend along the edge where local contrast is high
    vec3 c = tone(uv);
    vec3 n = tone(uv + vec2(0.0, texel.y)), s = tone(uv - vec2(0.0, texel.y));
    vec3 e = tone(uv + vec2(texel.x, 0.0)), w = tone(uv - vec2(texel.x, 0.0));
    float lc = luma(c), ln = luma(n), ls = luma(s), le = luma(e), lw = luma(w);
    float mx = max(lc, max(max(ln, ls), max(le, lw))), mn = min(lc, min(min(ln, ls), min(le, lw)));
    if (mx - mn > max(0.0312, mx * 0.125)) {
        vec2 dir = vec2(-((ln + ls) - (le + lw)), (le + lw) - (ln + ls));
        dir = normalize(vec2((ls - ln), (le - lw)) + 1e-5) * texel;
        vec3 a = 0.5 * (tone(uv + dir * (1.0 / 3.0 - 0.5)) + tone(uv + dir * (2.0 / 3.0 - 0.5)));
        vec3 b = a * 0.5 + 0.25 * (tone(uv + dir * -0.5) + tone(uv + dir * 0.5));
        c = luma(b) < mn || luma(b) > mx ? a : b;
    }
    vec2 d = uv - 0.5;
    c *= 1.0 - 0.28 * dot(d, d) * 2.0;  // gentle lens vignette
    c += (fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) - 0.5) / 255.0;
    color = vec4(c, 1.0);
    gl_FragDepth = texture(depth, uv).r;  // so selection outlines drawn after still hide behind things
}"""


def ortho(l: float, r: float, b: float, t: float, n: float, f: float) -> np.ndarray:
    m = np.eye(4)
    m[0, 0], m[1, 1], m[2, 2] = 2 / (r - l), 2 / (t - b), -2 / (f - n)
    m[0, 3], m[1, 3], m[2, 3] = -(r + l) / (r - l), -(t + b) / (t - b), -(f + n) / (f - n)
    return m


# Look settings: plain numbers, one place to tune (linear light, before AgX).
LOOK = {
    "key_dir": (0.45, -0.55, 0.70),  # towards the key light: upper left, in front
    "key_col": (3.2, 3.05, 2.85),  # warm white
    "sky_zenith": (0.13, 0.14, 0.16),
    "sky_horizon": (0.34, 0.345, 0.355),
    "sky_ground": (0.07, 0.07, 0.072),
    "ground": (0.2, 0.2, 0.205),
    "exposure": 1.25,
    "water_absorb": (6.0, 2.2, 1.2),  # per metre: red goes first, so deep water turns blue-green
    "water_scatter": (0.06, 0.22, 0.30),
    "shadow_size": 2048,
}


class FilmPipeline:
    """GPU resources and passes for the Lit mode. Owned by GLViewport; needs a current GL context."""

    def __init__(self, compile_fn):
        c = compile_fn
        self.p_sky = c(FULLSCREEN_VS, SKY_FS)
        self.p_ground = c(GROUND_VS, GROUND_FS)
        self.p_lit = c(LIT_VS, LIT_FS)
        self.p_depth = c(DEPTH_VS, DEPTH_FS)
        self.p_sphere_shadow = c(SPHERE_SHADOW_VS, SPHERE_SHADOW_FS)
        self.p_fluid_depth = c(FLUID_DEPTH_VS, FLUID_DEPTH_FS)
        self.p_blur = c(FULLSCREEN_VS, FLUID_BLUR_FS)
        self.p_fluid = c(FULLSCREEN_VS, FLUID_SHADE_FS)
        self.p_glass = c(LIT_VS, GLASS_FS)
        self.p_tone = c(FULLSCREEN_VS, TONEMAP_FS)
        self.size = (0, 0)
        self._make_shadow(LOOK["shadow_size"])

    # -- targets ----------------------------------------------------------------------------
    @staticmethod
    def _tex(w, h, internal, fmt, typ, filt=GL.GL_LINEAR):
        t = GL.glGenTextures(1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, t)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, internal, w, h, 0, fmt, typ, None)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, filt)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, filt)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
        return t

    @staticmethod
    def _fbo(color=None, depth=None):
        f = GL.glGenFramebuffers(1)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, f)
        if color is not None:
            GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, color, 0)
        else:
            GL.glDrawBuffer(GL.GL_NONE)
            GL.glReadBuffer(GL.GL_NONE)
        if depth is not None:
            GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT, GL.GL_TEXTURE_2D, depth, 0)
        status = GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER)
        if status != GL.GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError(f"framebuffer incomplete ({status:#x})")
        return f

    def _make_shadow(self, n):
        self.shadow_n = n
        self.t_shadow = self._tex(n, n, GL.GL_DEPTH_COMPONENT24, GL.GL_DEPTH_COMPONENT, GL.GL_FLOAT)
        self.f_shadow = self._fbo(depth=self.t_shadow)

    def resize(self, w: int, h: int) -> None:
        if (w, h) == self.size:
            return
        if self.size != (0, 0):
            GL.glDeleteFramebuffers(6, [self.f_hdr, self.f_comp, self.f_fdepth, self.f_fthick, self.f_blur, self.f_blur2])
            GL.glDeleteTextures([self.t_hdr, self.t_comp, self.t_depth, self.t_fdepth, self.t_fthick, self.t_blur,
                                 self.t_blur2, self.t_fz])
        self.size = (w, h)
        F16, F32 = GL.GL_RGBA16F, GL.GL_R32F
        self.t_hdr = self._tex(w, h, F16, GL.GL_RGBA, GL.GL_FLOAT)
        self.t_comp = self._tex(w, h, F16, GL.GL_RGBA, GL.GL_FLOAT)
        self.t_depth = self._tex(w, h, GL.GL_DEPTH_COMPONENT24, GL.GL_DEPTH_COMPONENT, GL.GL_FLOAT, GL.GL_NEAREST)
        self.t_fz = self._tex(w, h, GL.GL_DEPTH_COMPONENT24, GL.GL_DEPTH_COMPONENT, GL.GL_FLOAT, GL.GL_NEAREST)
        self.t_fdepth = self._tex(w, h, F32, GL.GL_RED, GL.GL_FLOAT, GL.GL_NEAREST)
        self.t_fthick = self._tex(w, h, GL.GL_R16F, GL.GL_RED, GL.GL_FLOAT)
        self.t_blur = self._tex(w, h, F32, GL.GL_RED, GL.GL_FLOAT, GL.GL_NEAREST)
        self.t_blur2 = self._tex(w, h, F32, GL.GL_RED, GL.GL_FLOAT, GL.GL_NEAREST)
        self.f_hdr = self._fbo(self.t_hdr, self.t_depth)
        self.f_comp = self._fbo(self.t_comp, self.t_depth)
        self.f_fdepth = self._fbo(self.t_fdepth, self.t_fz)
        self.f_fthick = self._fbo(self.t_fthick)
        self.f_blur = self._fbo(self.t_blur)
        self.f_blur2 = self._fbo(self.t_blur2)

    # -- uniforms ---------------------------------------------------------------------------
    @staticmethod
    def _u(prog, name):
        return GL.glGetUniformLocation(prog, name)

    def mat(self, prog, name, m):
        GL.glUniformMatrix4fv(self._u(prog, name), 1, GL.GL_TRUE, np.asarray(m, np.float32))

    def v3(self, prog, name, v):
        GL.glUniform3f(self._u(prog, name), *[float(x) for x in v])

    def sky_uniforms(self, prog):
        self.v3(prog, "skyZenith", LOOK["sky_zenith"])
        self.v3(prog, "skyHorizon", LOOK["sky_horizon"])
        self.v3(prog, "skyGround", LOOK["sky_ground"])

    def shadow_uniforms(self, prog, unit=3, offset=0.004):
        GL.glUniform1f(self._u(prog, "shadowOffset"), offset)
        GL.glActiveTexture(GL.GL_TEXTURE0 + unit)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.t_shadow)
        GL.glUniform1i(self._u(prog, "shadowMap"), unit)
        self.mat(prog, "lightVP", self.light_vp)
        GL.glUniform1f(self._u(prog, "shadowTexel"), 1.0 / self.shadow_n)

    def lit_program(self, eye, rough=0.45):
        """Bind the lit surface program, ready for draws that set model and base."""
        p = self.p_lit
        GL.glUseProgram(p)
        self.mat(p, "viewProj", self.vp)
        self.v3(p, "eye", eye)
        self.v3(p, "light", LOOK["key_dir"])
        self.v3(p, "lightCol", LOOK["key_col"])
        GL.glUniform1f(self._u(p, "rough"), rough)
        self.sky_uniforms(p)
        self.shadow_uniforms(p)
        return p

    # -- frame ------------------------------------------------------------------------------
    def fit_light(self, centre, radius) -> None:
        L = np.asarray(LOOK["key_dir"], float)
        L /= np.linalg.norm(L)
        from .gl_viewport import look_at

        centre = np.asarray(centre, float)
        up = (0.0, 0.0, 1.0) if abs(L[2]) < 0.99 else (0.0, 1.0, 0.0)
        self.light_view = look_at(centre + L * radius * 2.0, centre, up)
        self.light_proj = ortho(-radius, radius, -radius, radius, 0.01, radius * 4.0)
        self.light_vp = self.light_proj @ self.light_view

    def begin_shadow(self):
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.f_shadow)
        GL.glViewport(0, 0, self.shadow_n, self.shadow_n)
        GL.glClear(GL.GL_DEPTH_BUFFER_BIT)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthFunc(GL.GL_LESS)
        GL.glUseProgram(self.p_depth)
        self.mat(self.p_depth, "viewProj", self.light_vp)
        return self.p_depth

    def shadow_spheres(self, vao, count, radius):
        p = self.p_sphere_shadow
        GL.glUseProgram(p)
        self.mat(p, "lightView", self.light_view)
        self.mat(p, "lightProj", self.light_proj)
        GL.glUniform1f(self._u(p, "radius"), radius)
        GL.glBindVertexArray(vao)
        GL.glDrawArraysInstanced(GL.GL_TRIANGLE_STRIP, 0, 4, count)

    def begin_scene(self, view, proj, eye, ground_z, extent, grid_on):
        w, h = self.size
        self.view, self.proj, self.vp = view, proj, proj @ view
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.f_hdr)
        GL.glViewport(0, 0, w, h)
        GL.glClearColor(0, 0, 0, 1)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glUseProgram(self.p_sky)
        self.mat(self.p_sky, "invViewProj", np.linalg.inv(self.vp))
        self.sky_uniforms(self.p_sky)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 3)
        GL.glEnable(GL.GL_DEPTH_TEST)
        p = self.p_ground
        GL.glUseProgram(p)
        self.mat(p, "viewProj", self.vp)
        self.v3(p, "centre", (eye[0], eye[1], 0.0))
        GL.glUniform1f(self._u(p, "extent"), extent)
        GL.glUniform1f(self._u(p, "height"), ground_z)
        self.v3(p, "eye", eye)
        self.v3(p, "lightDir", LOOK["key_dir"])
        self.v3(p, "lightCol", LOOK["key_col"])
        self.v3(p, "albedo", LOOK["ground"])
        GL.glUniform1f(self._u(p, "fade"), extent * 0.45)
        GL.glUniform1f(self._u(p, "gridOn"), 1.0 if grid_on else 0.0)
        self.v3(p, "gridCol", (0.5, 0.5, 0.52))
        self.sky_uniforms(p)
        self.shadow_uniforms(p)
        GL.glDrawArrays(GL.GL_TRIANGLE_STRIP, 0, 4)

    def glass(self, vao, model, eye, cull, strength=1.0):
        p = self.p_glass
        GL.glUseProgram(p)
        self.mat(p, "viewProj", self.vp)
        self.mat(p, "model", model)
        self.v3(p, "eye", eye)
        GL.glUniform1f(self._u(p, "strength"), strength)
        self.sky_uniforms(p)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        GL.glDepthMask(GL.GL_FALSE)
        GL.glEnable(GL.GL_CULL_FACE)
        GL.glCullFace(cull)
        GL.glBindVertexArray(vao)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 36)
        GL.glDisable(GL.GL_CULL_FACE)
        GL.glDepthMask(GL.GL_TRUE)
        GL.glDisable(GL.GL_BLEND)

    def fluid(self, vao, count, radius, near, far):
        """Smooth liquid surface from particle centres in vao; result lands in the comp target."""
        w, h = self.size
        view, proj = self.view, self.proj
        has = count > 0
        if has:
            p = self.p_fluid_depth
            GL.glUseProgram(p)
            self.mat(p, "view", view)
            self.mat(p, "proj", proj)
            GL.glUniform1f(self._u(p, "radius"), radius * 1.35)  # a little fuller, so neighbours merge
            GL.glUniform2f(self._u(p, "size"), w, h)
            GL.glUniform1f(self._u(p, "near"), near)
            GL.glUniform1f(self._u(p, "far"), far)
            GL.glActiveTexture(GL.GL_TEXTURE0)
            GL.glBindTexture(GL.GL_TEXTURE_2D, self.t_depth)
            GL.glUniform1i(self._u(p, "sceneDepth"), 0)
            GL.glBindVertexArray(vao)
            # nearest surface
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.f_fdepth)
            GL.glClearColor(0, 0, 0, 0)
            GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
            GL.glUniform1f(self._u(p, "thicknessPass"), 0.0)
            GL.glEnable(GL.GL_DEPTH_TEST)
            GL.glDrawArraysInstanced(GL.GL_TRIANGLE_STRIP, 0, 4, count)
            # thickness: every sphere adds its chord
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.f_fthick)
            GL.glClear(GL.GL_COLOR_BUFFER_BIT)
            GL.glUniform1f(self._u(p, "thicknessPass"), 1.0)
            GL.glDisable(GL.GL_DEPTH_TEST)
            GL.glEnable(GL.GL_BLEND)
            GL.glBlendFunc(GL.GL_ONE, GL.GL_ONE)
            GL.glDrawArraysInstanced(GL.GL_TRIANGLE_STRIP, 0, 4, count)
            GL.glDisable(GL.GL_BLEND)
            # smooth: two separable bilateral passes, twice
            b = self.p_blur
            GL.glUseProgram(b)
            GL.glUniform1f(self._u(b, "worldRadius"), radius * 2.2)
            GL.glUniform1f(self._u(b, "projScale"), proj[1, 1] * h * 0.5)
            GL.glUniform1i(self._u(b, "src"), 0)
            GL.glUniform1f(self._u(b, "plain"), 1.0)
            GL.glUniform1f(self._u(b, "stepPlain"), max(1.5, h / 400.0))
            for fbo, tex, d in ((self.f_blur, self.t_fthick, (1.0 / w, 0.0)), (self.f_fthick, self.t_blur, (0.0, 1.0 / h))):
                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, fbo)
                GL.glBindTexture(GL.GL_TEXTURE_2D, tex)
                GL.glUniform2f(self._u(b, "dir"), *d)
                GL.glDrawArrays(GL.GL_TRIANGLES, 0, 3)
            GL.glUniform1f(self._u(b, "plain"), 0.0)
            src = self.t_fdepth
            for _ in range(3):
                for fbo, tex, d in ((self.f_blur, self.t_blur, (1.0 / w, 0.0)), (self.f_blur2, self.t_blur2, (0.0, 1.0 / h))):
                    GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, fbo)
                    GL.glBindTexture(GL.GL_TEXTURE_2D, src)
                    GL.glUniform2f(self._u(b, "dir"), *d)
                    GL.glDrawArrays(GL.GL_TRIANGLES, 0, 3)
                    src = tex
        # shade into comp (copies the scene where there is no fluid)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.f_comp)
        GL.glDisable(GL.GL_DEPTH_TEST)
        p = self.p_fluid
        GL.glUseProgram(p)
        for unit, tex, name in ((0, self.t_hdr, "sceneColor"), (1, self.t_blur2, "fluidDepth"),
                                (2, self.t_fthick, "thickness")):
            GL.glActiveTexture(GL.GL_TEXTURE0 + unit)
            GL.glBindTexture(GL.GL_TEXTURE_2D, tex)
            GL.glUniform1i(self._u(p, name), unit)
        if not has:  # nothing to shade: make sure the depth target reads "no fluid"
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.f_blur2)
            GL.glClearColor(0, 0, 0, 0)
            GL.glClear(GL.GL_COLOR_BUFFER_BIT)
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.f_comp)
        self.mat(p, "invView", np.linalg.inv(view))
        GL.glUniform2f(self._u(p, "projXY"), proj[0, 0], proj[1, 1])
        GL.glUniform2f(self._u(p, "texel0"), 1.0 / w, 1.0 / h)
        self.v3(p, "lightDir", LOOK["key_dir"])
        self.v3(p, "lightCol", LOOK["key_col"])
        self.v3(p, "absorb", LOOK["water_absorb"])
        self.v3(p, "scatter", LOOK["water_scatter"])
        self.sky_uniforms(p)
        self.shadow_uniforms(p, offset=max(radius * 3.0, 0.004))  # the smoothed surface sits off the spheres
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 3)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glEnable(GL.GL_DEPTH_TEST)

    def finish(self, target_fbo, x0, y0, w, h):
        """Tone map comp into the widget's framebuffer at (x0, y0, w, h), writing scene depth too."""
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, target_fbo)
        GL.glViewport(x0, y0, w, h)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthFunc(GL.GL_ALWAYS)
        p = self.p_tone
        GL.glUseProgram(p)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.t_comp)
        GL.glUniform1i(self._u(p, "hdr"), 0)
        GL.glActiveTexture(GL.GL_TEXTURE1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.t_depth)
        GL.glUniform1i(self._u(p, "depth"), 1)
        GL.glUniform2f(self._u(p, "texel"), 1.0 / self.size[0], 1.0 / self.size[1])
        GL.glUniform1f(self._u(p, "exposure"), LOOK["exposure"])
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 3)
        GL.glDepthFunc(GL.GL_LESS)
        GL.glActiveTexture(GL.GL_TEXTURE0)


def light_radius(lo, hi, fallback: float) -> tuple[np.ndarray, float]:
    """Centre and radius the shadow map should cover."""
    if lo is None:
        return np.zeros(3), fallback
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return (lo + hi) / 2, max(0.5, float(np.linalg.norm(hi - lo)) * 0.85)


__all__ = ["FilmPipeline", "LOOK", "light_radius", "ortho", "math"]

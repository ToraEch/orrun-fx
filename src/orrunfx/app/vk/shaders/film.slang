// SPDX-License-Identifier: GPL-3.0-or-later
// Lit, the viewport's film look on Vulkan (the GL viewport's gl_film.py ported to Slang, same looks):
// one key light with soft shadows (a directional shadow map, tent-filtered depth compares), metals and dielectrics
// from the shared material library, a studio cyclorama the ground fades into, the liquid as a screen-space surface
// (van der Laan, Green and Sainz, I3D 2009: sphere depths, bilateral smoothing, normals, refraction, Beer-Lambert
// absorption, Fresnel), a glass tank, and AgX into the display (Troy Sobotka's transform, Wrensch's fit).
// The scene renders in linear HDR (rgba16f), supersampled where the view is small enough, then tone mapped.

import raster;

struct Film {
    float4x4 light_vp;  // Vulkan depth
    float4x4 inv_view_proj;
    float4x4 inv_view;
    float4x4 inv_proj;
    float4 zenith;
    float4 horizon;
    float4 ground;
    float4 key_dir;
    float4 key_col;
    float4 absorb;
    float4 scatter;
    float4 ground_centre;  // xy, z: height, w: extent
    float4 ground_albedo;  // rgb, w: grid on
    float4 proj_xy;  // xy: proj[0][0], proj[1][1]; zw: texel of the HDR target
    float shadow_texel;
    float shadow_offset;
    float rough;
    float metallic;
    float linear_base;
    float exposure;
    float fade;
    int ss;  // supersampling factor of the HDR target (1 or 2)
    int fxaa;
    int has_shadow;
    float2 pad;
    Texture2D<float> shadow_map;
    SamplerComparisonState shadow_cmp;
};
ParameterBlock<Film> G;

static const float PI = 3.14159265;

// the raster module's vertex stages, as entry points of this module
[shader("vertex")] MeshOut film_mesh_vs(uint vid : SV_VertexID) { return mesh_vert(vid); }
[shader("vertex")] SphereOut film_sphere_vs(uint vid : SV_VertexID) { return sphere_vert(vid); }
[shader("vertex")] BgOut film_full_vs(uint vid : SV_VertexID) { return full_vert(vid, 0.0); }

float3 sky(float3 d) {
    float z = d.z;
    float3 up = lerp(G.horizon.rgb, G.zenith.rgb, pow(clamp(z, 0.0, 1.0), 0.6));
    float3 dn = lerp(G.horizon.rgb, G.ground.rgb, pow(clamp(-z, 0.0, 1.0), 0.35));
    float3 c = z >= 0.0 ? up : dn;
    c += float3(1.0, 0.97, 0.92) * 1.8 * pow(max(dot(d, normalize(float3(-0.45, 0.55, 0.70))), 0.0), 24.0);
    return c;
}

// texture coordinates of an NDC point (row 0 at the top: NDC +y)
float2 ndc_uv(float2 ndc) { return float2(ndc.x * 0.5 + 0.5, 0.5 - 0.5 * ndc.y); }

float shadow_at(float3 wpos, float3 N, float3 L, float offset) {
    if (G.has_shadow == 0) return 1.0;
    float NL = clamp(dot(N, L), 0.0, 1.0);
    float4 p = mul(G.light_vp, float4(wpos + N * offset * (1.0 + 1.5 * (1.0 - NL)) + L * offset * 0.5, 1.0));
    float3 s = p.xyz / p.w;
    float2 uv = ndc_uv(s.xy);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || s.z > 1.0) return 1.0;
    float ref = s.z - 0.0001;
    float lit = 0.0, wsum = 0.0;
    for (int y = -2; y <= 2; y++)
        for (int x = -2; x <= 2; x++) {
            float w = (3.0 - abs(float(x))) * (3.0 - abs(float(y)));
            lit += w * G.shadow_map.SampleCmpLevelZero(G.shadow_cmp, uv + float2(x, y) * G.shadow_texel * 1.25, ref);
            wsum += w;
        }
    return lit / wsum;
}
float shadow_at(float3 wpos, float3 N, float3 L) { return shadow_at(wpos, N, L, G.shadow_offset); }

float3 ambient(float3 N) {
    return lerp(G.ground.rgb * 1.4, G.zenith.rgb * 1.1 + G.horizon.rgb * 0.4, 0.5 + 0.5 * N.z);
}

float3 shade_m(float3 albedo, float rough, float metallic, float3 N, float3 V, float3 L, float3 light_col, float sh) {
    rough = clamp(rough, 0.04, 1.0);
    float3 H = normalize(L + V);
    float NL = max(dot(N, L), 0.0), NV = max(dot(N, V), 1e-3), NH = max(dot(N, H), 0.0);
    float a = rough * rough, a2 = a * a;
    float D = a2 / (PI * pow(NH * NH * (a2 - 1.0) + 1.0, 2.0));
    float k = (rough + 1.0) * (rough + 1.0) / 8.0;
    float Gs = (NL / (NL * (1.0 - k) + k)) * (NV / (NV * (1.0 - k) + k));
    float3 F0 = lerp(float3(0.04), albedo, metallic);
    float3 F = F0 + (1.0 - F0) * pow(1.0 - max(dot(H, V), 0.0), 5.0);
    float3 spec = D * Gs * F / max(4.0 * NL * NV, 1e-3);
    float3 diff = albedo * (1.0 - metallic);
    float3 direct = (diff / PI * (1.0 - F) + spec) * light_col * NL * sh;
    float3 amb = diff * ambient(N);
    float3 R = reflect(-V, N);
    float3 env = lerp(sky(R), ambient(N), rough * rough);
    float3 Fr = F0 + (max(float3(1.0 - rough), F0) - F0) * pow(1.0 - NV, 5.0);
    return direct + amb + env * Fr * lerp(0.6, 1.0, metallic);
}

// Snow, and translucent ice-like grains (docs/MPM.md "Look"; the snow judge round's spec, Sola): Lambert with a
// per-channel wrap (light diffuses millimetres under snow, further in blue than in red: a soft terminator tinged
// cyan, a cheap stand-in for subsurface diffusion; wrap / (1 + wrap)^2 keeps the energy), ice's F0 (n = 1.31:
// 0.018) on a rough GGX lobe, and that lobe's energy handed out as sparse glints: ``spark`` is k / lambda for a
// facet count k drawn with mean lambda, so it averages 1 and a far view reads as the plain lobe. A glint is at
// most 40x a white Lambert surface under the same light, and only the key light makes them: none in shadow, none
// from the sky. Snow's lobe holds little energy (F0 0.018 over a rough lobe: a lobe-conserving glint peaked at
// about 0.6x white Lambert, 0.95 on screen against 0.84 snow, judge rounds 4-5), while a real ice facet mirrors the
// sun's tiny disc: a sub-pixel facet comes out near 10x the snow round it (F * E_sun / sun solid angle * facet
// area / pixel area, 0.1 mm facets in 1 mm pixels). So glints get GLINT_GAIN over the lobe's energy: the snow's
// mean brightens by a few percent near the highlight, as snow's forward sheen does.
static const float GLINT_GAIN = 32.0;  // (8 with a 5 deg cone; 10 deg spreads it over 4x the dots)
float3 shade_snow(float3 albedo, float rough, float f0, float3 wrap, float spark, float3 N, float3 V, float3 L,
                  float3 light_col, float sh, float ao = 1.0) {
    rough = clamp(rough, 0.04, 1.0);
    float3 H = normalize(L + V);
    float NLs = dot(N, L);
    float NL = max(NLs, 0.0), NV = max(dot(N, V), 1e-3), NH = max(dot(N, H), 0.0);
    float a = rough * rough, a2 = a * a;
    float D = a2 / (PI * pow(NH * NH * (a2 - 1.0) + 1.0, 2.0));
    float k = (rough + 1.0) * (rough + 1.0) / 8.0;
    float Gs = (NL / (NL * (1.0 - k) + k)) * (NV / (NV * (1.0 - k) + k));
    float F = f0 + (1.0 - f0) * pow(1.0 - max(dot(H, V), 0.0), 5.0);
    float spec = D * Gs * F / max(4.0 * NL * NV, 1e-3);
    float3 NLw = max((NLs + wrap) / ((1.0 + wrap) * (1.0 + wrap)), float3(0.0));
    float3 diff = albedo / PI * (1.0 - F) * NLw * light_col * sh;
    float3 glint = min(spec * spark * NL * GLINT_GAIN, 40.0 / PI) * light_col * sh;
    // ao: how open the point is to the sky; snow's bright bounces fill most of a crease back (Jimenez et al.
    // 2016's multi-bounce fit, per channel with the albedo)
    float3 aa = 2.0404 * albedo - 0.3324, ab = -4.7951 * albedo + 0.6417, ac = 2.7552 * albedo + 0.6903;
    float3 occ = max(float3(ao), ((aa * ao + ab) * ao + ac) * ao);
    float3 amb = albedo * ambient(N) * occ;
    float3 R = reflect(-V, N);
    float3 env = lerp(sky(R), ambient(N), rough * rough);
    float Fr = f0 + (max(1.0 - rough, f0) - f0) * pow(1.0 - NV, 5.0);
    return diff + glint + amb + env * Fr * 0.6 * occ;
}

// ---------------------------------------------------------------- sky and ground
[shader("fragment")]
float4 sky_fs(BgOut i) : SV_Target0 {
    float2 ndc = i.uv * 2.0 - 1.0;
    float4 a = mul(G.inv_view_proj, float4(ndc, 0.0, 1.0));
    float4 b = mul(G.inv_view_proj, float4(ndc, 1.0, 1.0));
    return float4(sky(normalize(b.xyz / b.w - a.xyz / a.w)), 1.0);
}

[shader("vertex")]
GridOut ground_vs(uint vid : SV_VertexID) {
    const float2 c[6] = { float2(-1, -1), float2(1, -1), float2(-1, 1), float2(-1, 1), float2(1, -1), float2(1, 1) };
    GridOut o;
    o.world = float3(G.ground_centre.xy + c[vid] * G.ground_centre.w, G.ground_centre.z);
    o.pos = mul(F.view_proj, float4(o.world, 1.0));
    return o;
}

[shader("fragment")]
float4 ground_fs(GridOut i) : SV_Target0 {
    float3 N = float3(0.0, 0.0, 1.0), V = normalize(F.eye.xyz - i.world), L = normalize(G.key_dir.xyz);
    float sh = shadow_at(i.world, N, L);
    float3 c = shade_m(G.ground_albedo.rgb, 0.85, 0.0, N, V, L, G.key_col.rgb, sh);
    float g = max(grid_lines(i.world.xy, 0.1) * 0.35, grid_lines(i.world.xy, 0.5)) * G.ground_albedo.w;
    c = lerp(c, float3(0.5, 0.5, 0.52), g * 0.18);
    float d = length(i.world.xy - F.eye.xy);
    float f = 1.0 - exp(-pow(d / G.fade, 2.0));
    c = lerp(c, sky(normalize(i.world - F.eye.xyz)), clamp(f, 0.0, 1.0));
    return float4(c, 1.0);
}

// ---------------------------------------------------------------- lit surfaces, shadow depth, glass
[shader("fragment")]
float4 lit_fs(MeshOut i) : SV_Target0 {
    float3 N = normalize(i.n), V = normalize(F.eye.xyz - i.wpos), L = normalize(G.key_dir.xyz);
    float3 Ng = normalize(cross(ddx(i.wpos), ddy(i.wpos)));
    if (dot(Ng, V) < 0.0) Ng = -Ng;
    N = normalize(N - 2.0 * min(dot(N, Ng), 0.0) * Ng + 1e-6 * Ng);
    float3 base = D.base.rgb;
    float3 albedo = (G.linear_base > 0.5 || D.extra.z > 0.5) ? base : pow(base, float3(2.2));
    float rough = D.extra.x > 0.0 ? D.extra.x : G.rough;
    float metallic = D.extra.y >= 0.0 ? D.extra.y : G.metallic;
    return float4(shade_m(albedo, rough, metallic, N, V, L, G.key_col.rgb, shadow_at(i.wpos, N, L)), 1.0);
}

[shader("fragment")]
void depth_fs(MeshOut i) {}

[shader("fragment")]
float4 glass_fs(MeshOut i) : SV_Target0 {
    float3 N = normalize(i.n), V = normalize(F.eye.xyz - i.wpos);
    if (dot(N, V) < 0.0) N = -N;
    float strength = D.extra.x;
    float Fr = 0.04 + 0.96 * pow(1.0 - max(dot(N, V), 0.0), 5.0);
    float3 refl = sky(reflect(-V, N));
    return float4(refl * strength + float3(0.02, 0.03, 0.035), clamp(Fr * strength + 0.035, 0.0, 0.85));
}

// sphere impostors from the light (orthographic: F.view / F.proj are the light's), so particles cast shadows
[shader("fragment")]
float sphere_shadow_fs(SphereOut i) : SV_Depth {
    float r2 = dot(i.uv, i.uv);
    if (r2 > 1.0) discard;
    float radius = D.extra.x;
    float4 clip = mul(F.proj, float4(i.vcentre.xy + i.uv * radius, i.vcentre.z + sqrt(1.0 - r2) * radius, 1.0));
    return clip.z / clip.w;
}

// opaque grains (sand, snow, mud: MPM particles) as lit sphere impostors in the HDR pass, with true depth and the
// key light's shadow; D.tint is the material colour (sRGB), D.extra.z the roughness
struct LitSphereOut { float4 color : SV_Target0; float depth : SV_Depth; };

[shader("fragment")]
LitSphereOut sphere_lit_fs(SphereOut i) {
    float r2 = dot(i.uv, i.uv);
    if (r2 > 1.0) discard;
    float radius = D.extra.x;
    float3 Nv = float3(i.uv, sqrt(1.0 - r2));
    float3 pv = i.vcentre + Nv * radius;
    float4 clip = mul(F.proj, float4(pv, 1.0));
    float3 wpos = mul(G.inv_view, float4(pv, 1.0)).xyz;
    float3 N = normalize(mul(G.inv_view, float4(Nv, 0.0)).xyz);
    float3 V = normalize(F.eye.xyz - wpos), L = normalize(G.key_dir.xyz);
    LitSphereOut o;
    o.depth = clip.z / clip.w;
    // indexed: each sphere's value picks its colour between tint and foam (sand's grains: light and dark minerals)
    float3 albedo = pow(D.indexed != 0 ? lerp(D.tint.rgb, D.foam.rgb, i.value) : D.tint.rgb, float3(2.2));
    if (D.extra.w < 0.999)  // extra.w: F0 of a translucent ice grain (snow); 1: an opaque mineral grain (sand)
    {
        // a grain is a millimetre of ice: light reaches its back through it (full wrap; Sola, look round 1:
        // grains read as beads otherwise); its shadow stays a shadow (lifting it lit crumbs in the block's shade);
        // one grain in 400 holds a glinting facet (spark 400, mean 1)
        float spark = frac(i.value * 977.0 + 0.37) < 0.00025 ? 400.0 : 0.0;  // (1 in 400: 1 in 50 over 24 grains a
        // particle was 3000 glints per 100k px, glitter: judges round 9; real fresh snow's are sparse)
        o.color = float4(shade_snow(albedo, max(D.extra.z, 0.9), D.extra.w, float3(1.0), spark, N, V, L, G.key_col.rgb,
                                    shadow_at(wpos, N, L)), 1.0);
    }
    else
        o.color = float4(shade_m(albedo, D.extra.z, 0.0, N, V, L, G.key_col.rgb, shadow_at(wpos, N, L)), 1.0);
    return o;
}

// ---------------------------------------------------------------- the liquid surface
struct FluidDepthOut { float4 value : SV_Target0; float depth : SV_Depth; };

struct FluidArgs {
    Texture2D<float> scene_depth;
    int thickness;  // 1: every sphere adds its chord (additive), 0: the nearest surface's view z
    float3 pad;
};
ParameterBlock<FluidArgs> FL;

float view_z(int2 px) {
    float d = FL.scene_depth.Load(int3(px, 0));
    float2 ndc = float2((px.x + 0.5) * F.viewport.z * 2.0 - 1.0, 1.0 - (px.y + 0.5) * F.viewport.w * 2.0);
    float4 p = mul(G.inv_proj, float4(ndc, d, 1.0));
    return p.z / p.w;
}

[shader("fragment")]
FluidDepthOut fluid_depth_fs(SphereOut i) {
    float r2 = dot(i.uv, i.uv);
    if (r2 > 1.0) discard;
    float radius = D.extra.x;
    float h = sqrt(1.0 - r2);
    float z = i.vcentre.z + h * radius;
    if (z < view_z(int2(i.pos.xy))) discard;  // behind a box or the floor
    float4 clip = mul(F.proj, float4(i.vcentre.xy + i.uv * radius, z, 1.0));
    FluidDepthOut o;
    o.depth = clip.z / clip.w;
    o.value = FL.thickness != 0 ? float4(2.0 * h * radius, 0.0, 0.0, 1.0) : float4(z, 0.0, 0.0, 1.0);
    return o;
}

// compute passes on the fluid targets (8x8 groups over the HDR target)
struct BlurArgs {
    Texture2D<float> src;
    RWTexture2D<float> dst;
    int2 dir;
    int plain;  // 1: an ordinary Gaussian (thickness)
    float world_radius;
    float proj_scale;  // pixels per unit at depth 1
    float step_plain;
    int2 size;
};
ParameterBlock<BlurArgs> B;

float blur_tap(int2 p) { return B.src.Load(int3(clamp(p, int2(0), B.size - 1), 0)); }

[shader("compute")]
[numthreads(8, 8, 1)]
void fluid_blur(uint3 tid : SV_DispatchThreadID) {
    int2 p = int2(tid.xy);
    if (any(p >= B.size)) return;
    float z = blur_tap(p);
    if (B.plain != 0) {
        float sum = 0.0, wsum = 0.0;
        for (int k = -10; k <= 10; k++) {
            float w = exp(-float(k * k) / 32.0);
            sum += blur_tap(p + B.dir * int(round(float(k) * B.step_plain))) * w;
            wsum += w;
        }
        B.dst[p] = sum / wsum;
        return;
    }
    if (z >= 0.0) { B.dst[p] = 0.0; return; }
    float px = clamp(B.world_radius * B.proj_scale / -z, 1.0, 90.0);
    float step_px = max(px / 10.0, 1.0);
    float sigma = px * 0.5, fall = B.world_radius * 2.0;
    float sum = 0.0, wsum = 0.0;
    for (int k = -10; k <= 10; k++) {
        float r = float(k) * step_px;
        float s = blur_tap(p + B.dir * int(round(r)));
        if (s >= 0.0) continue;
        float w = exp(-r * r / (2.0 * sigma * sigma));
        float dz = (s - z) / (fall * (1.0 + 2.0 * abs(r) / px));
        w *= exp(-dz * dz);
        sum += s * w;
        wsum += w;
    }
    B.dst[p] = wsum > 0.0 ? sum / wsum : z;
}

struct ShadeArgs {
    Texture2D<float4> scene;
    Texture2D<float> depth;  // smoothed fluid view z (0: none)
    Texture2D<float> thick;
    RWTexture2D<float4> dst;
    SamplerState lin;
    int2 size;
    float shadow_offset;
    float pad;
};
ParameterBlock<ShadeArgs> S;

float fz(int2 p) { return S.depth.Load(int3(clamp(p, int2(0), S.size - 1), 0)); }

float3 view_pos(int2 p) {
    float z = fz(p);
    float2 ndc = float2((p.x + 0.5) / S.size.x * 2.0 - 1.0, 1.0 - (p.y + 0.5) / S.size.y * 2.0);
    return float3(ndc / G.proj_xy.xy * -z, z);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void fluid_shade(uint3 tid : SV_DispatchThreadID) {
    int2 p = int2(tid.xy);
    if (any(p >= S.size)) return;
    float3 scene = S.scene.Load(int3(p, 0)).rgb;
    float z = fz(p);
    if (z >= 0.0) { S.dst[p] = float4(scene, 1.0); return; }
    float3 P = view_pos(p);
    const int2 R = int2(2, 0), U = int2(0, -2);  // right; up the image (rows go down)
    float zr = fz(p + R), zl = fz(p - R), zu = fz(p + U), zd = fz(p - U);
    float3 dx1 = view_pos(p + R) - P, dx2 = P - view_pos(p - R);
    float3 dy1 = view_pos(p + U) - P, dy2 = P - view_pos(p - U);
    float3 dx = (zl >= 0.0 || (zr < 0.0 && abs(dx1.z) < abs(dx2.z))) ? dx1 : dx2;
    float3 dy = (zd >= 0.0 || (zu < 0.0 && abs(dy1.z) < abs(dy2.z))) ? dy1 : dy2;
    float3 Nv = normalize(cross(dx, dy));
    float3 N = normalize(mul((float3x3)G.inv_view, Nv));
    float3 wpos = mul(G.inv_view, float4(P, 1.0)).xyz;
    float3 V = normalize(F.eye.xyz - wpos), L = normalize(G.key_dir.xyz);
    if (dot(N, V) < 0.0) N = -N;
    float t = S.thick.Load(int3(p, 0));
    float2 uv = (float2(p) + 0.5) / float2(S.size);
    float2 off = float2(Nv.x, -Nv.y) * clamp(t, 0.0, 0.25) * 0.35;
    float3 behind = S.scene.SampleLevel(S.lin, clamp(uv + off, float2(0.001), float2(0.999)), 0.0).rgb;
    float3 trans = exp(-G.absorb.rgb * t);
    float sh = shadow_at(wpos, N, L, S.shadow_offset);
    float3 inscatter = G.scatter.rgb * (G.key_col.rgb * (0.25 + 0.75 * sh) * max(L.z, 0.2) + G.horizon.rgb * 2.0);
    float3 body = behind * trans + inscatter * (1.0 - trans.g);
    float NV = max(dot(N, V), 0.0);
    float Fr = 0.02 + 0.98 * pow(1.0 - NV, 5.0);
    float3 refl = sky(reflect(-V, N));
    float3 H = normalize(L + V);
    float spec = pow(max(dot(N, H), 0.0), 600.0) * 18.0 + pow(max(dot(N, H), 0.0), 60.0) * 0.6;
    float steep = clamp(1.0 - abs(Nv.z), 0.0, 1.0);
    Fr *= 1.0 - 0.75 * steep * steep;
    spec *= (1.0 - steep) * (1.0 - steep);
    float3 c = lerp(body, refl, Fr) + G.key_col.rgb * spec * sh * 0.25;
    S.dst[p] = float4(lerp(scene, c, smoothstep(0.0, 0.03, t)), 1.0);
}

// ---------------------------------------------------------------- AgX into the display (and the scene's depth)
struct ToneArgs {
    Texture2D<float4> hdr;
    Texture2D<float> depth;
    int2 origin;  // the view's first pixel in the output (Compare)
    int2 size;  // the view's size in output pixels
};
ParameterBlock<ToneArgs> T;

float3 agx_contrast(float3 x) {
    float3 x2 = x * x, x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

float3 agx(float3 c) {
    // GLSL's column-major constructors, as rows here
    const float3x3 inset = float3x3(0.842479062253094, 0.0784335999999992, 0.0792237451477643,
                                    0.0423282422610123, 0.878468636469772, 0.0791661274605434,
                                    0.0423756549057051, 0.0784336, 0.879142973793104);
    const float3x3 outset = float3x3(1.19687900512017, -0.0980208811401368, -0.0990297440797205,
                                     -0.0528968517574562, 1.15190312990417, -0.0989611768448433,
                                     -0.0529716355144438, -0.0980434501171241, 1.15107367264116);
    const float lo = -12.47393, hi = 4.026069;
    c = mul(inset, c);
    c = clamp(log2(max(c, float3(1e-10))), lo, hi);
    c = (c - lo) / (hi - lo);
    c = agx_contrast(c);
    c = mul(outset, c);
    return pow(max(c, float3(0.0)), float3(2.2));
}

float3 tone_at(int2 p) {
    uint w, h;
    T.hdr.GetDimensions(w, h);
    return agx(T.hdr.Load(int3(clamp(p, int2(0), int2(w - 1, h - 1)), 0)).rgb * G.exposure);
}

float luma(float3 c) { return dot(c, float3(0.299, 0.587, 0.114)); }

struct ToneOut { float4 color : SV_Target0; float4 normal : SV_Target1; float depth : SV_Depth; };

[shader("fragment")]
ToneOut tonemap_fs(BgOut i) {
    int2 q = int2(i.pos.xy) - T.origin;  // pixel of this view
    int ss = G.ss;
    float3 c = float3(0.0);
    float dmin = 1.0;
    for (int y = 0; y < ss; y++)
        for (int x = 0; x < ss; x++) {
            int2 p = q * ss + int2(x, y);
            c += tone_at(p);
            dmin = min(dmin, T.depth.Load(int3(p, 0)));
        }
    c /= float(ss * ss);
    if (G.fxaa != 0) {  // FXAA 3 style, only without supersampling
        float3 nw = tone_at(q + int2(-1, -1)), ne = tone_at(q + int2(1, -1));
        float3 sw = tone_at(q + int2(-1, 1)), se = tone_at(q + int2(1, 1));
        float lc = luma(c), lnw = luma(nw), lne = luma(ne), lsw = luma(sw), lse = luma(se);
        float mx = max(lc, max(max(lnw, lne), max(lsw, lse))), mn = min(lc, min(min(lnw, lne), min(lsw, lse)));
        if (mx - mn > max(0.0312, mx * 0.125)) {
            float2 dir = float2(-((lnw + lne) - (lsw + lse)), (lnw + lsw) - (lne + lse));
            float red = max((lnw + lne + lsw + lse) * 0.03125, 1.0 / 128.0);
            dir = clamp(dir / (min(abs(dir.x), abs(dir.y)) + red), float2(-8.0), float2(8.0));
            float3 a = 0.5 * (tone_at(q + int2(round(dir * (1.0 / 3.0 - 0.5)))) + tone_at(q + int2(round(dir * (2.0 / 3.0 - 0.5)))));
            float3 b = a * 0.5 + 0.25 * (tone_at(q + int2(round(dir * -0.5))) + tone_at(q + int2(round(dir * 0.5))));
            c = luma(b) < mn || luma(b) > mx ? a : b;
        }
    }
    float2 uv = (float2(q) + 0.5) / float2(T.size);
    float2 d = uv - 0.5;
    c *= 1.0 - 0.28 * dot(d, d) * 2.0;
    c += (frac(sin(dot(i.pos.xy, float2(12.9898, 78.233))) * 43758.5453) - 0.5) / 255.0;
    ToneOut o;
    o.color = float4(c, 1.0);
    o.normal = float4(0.0);
    o.depth = dmin;
    return o;
}

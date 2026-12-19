// SPDX-License-Identifier: GPL-3.0-or-later
// The field view on Vulkan: a field node traced from its brick store in every view mode, drawn over the store's
// box like a mesh, writing its true depth (the GL field pass, gl_field.py, ported to Slang; same packed data:
// gl_field.pack). Solid (and Heatmap, Color, Debug), Wire (brick-grid lines, creases, outlines on every layer),
// X-ray (every layer, see through). Lit and Rendered trace the store with the path tracer instead.

import raster;
import film;

static const int MAX_LEVELS = 8;
static const int STEPS = 256;
static const int LAYERS = 4;
static const int ES = 4096;

struct FieldView {
    int4 lev_lo[MAX_LEVELS];  // xyz: the level's lowest brick coord, w: its z offset in the index
    int4 lev_dim[MAX_LEVELS];
    int4 slots;  // xyz: atlas slots per axis, w: levels
    float4 origin;  // xyz, w: level-0 cell
    float4 lo;  // xyz: box, w: band
    float4 hi;  // xyz: box, w: lipschitz bound
    float4 line_col;  // rgb, a: edge alpha
    float pixel;  // radians per pixel (tan): the march's tolerance
    int mode;  // 0 solid, 1 wire, 2 x-ray
    int has_edges;
    float alpha;
    float grid_step;
    int ortho;  // 1: parallel rays along ortho_dir (the shadow map's view)
    float2 pad;
    float4 ortho_dir;
    float4 look;  // Lit, the surface's own material: x roughness (< 0: the film's), y mottle scale (m), z amount
    float4 look2;  // rgb: the colour the mottling goes towards (display, as base)
    float4 look3;  // snow: x F0 (0: the plain material), y micro-normal depth (m), z glints per m^2, w micro scale (m)
    float4 look4;  // rgb: snow's light wrap per channel (subsurface), w: 1 when ``rest`` holds rest offsets
    Texture3D<int> index;
    Texture3D<float4> rest;  // level-0 slots, 4^3 texels each: offset to the material's place at rest (MPM)
    Texture3D<float> atlas;
    Texture2D<float4> ranges;
    Texture2D<float4> recs;
};
ParameterBlock<FieldView> V;

float4 rec(int i, int k) {
    int j = 4 * i + k;
    return V.recs.Load(int3(j % ES, j / ES, 0));
}

float edge_dist(int slot, int3 c, float3 rel, out float gap) {
    gap = 1e30;
    if (V.has_edges == 0) return 1e30;
    float4 r = V.ranges.Load(int3(slot % ES, slot / ES, 0));
    int a = int(r.x), n = int(r.y);
    if (n == 0) return 1e30;
    int want = c.z * 64 + c.y * 8 + c.x, b = a + n;
    while (a < b) {
        int m = (a + b) / 2;
        if (int(rec(m, 3).x) < want) a = m + 1; else b = m;
    }
    if (a >= int(r.x) + n) return 1e30;
    float4 h = rec(a, 3);
    if (int(h.x) != want) return 1e30;
    int cnt = int(h.y);
    bool use_min = h.z > 0.5;
    float d = 0.0;
    float dk[3];
    float3 nk[3];
    for (int k = 0; k < 3; ++k) {
        float4 p = rec(a, k);
        nk[k] = p.xyz;
        dk[k] = dot(p.xyz, rel) - p.w;
        if (k == 0) d = dk[0];
        else if (k < cnt) d = use_min ? min(d, dk[k]) : max(d, dk[k]);
    }
    for (int i = 0; i < 3; ++i)
        for (int j = i + 1; j < 3; ++j)
            if (j < cnt) gap = min(gap, abs(dk[i] - dk[j]) / max(length(nk[i] - nk[j]), 1e-3));
    return d;
}

float atlas_at(int3 i) { return V.atlas.Load(int4(i, 0)); }

float sdf_at(float3 p, out float gap, bool exact) {
    gap = 1e30;
    int nlev = V.slots.w;
    float cell0 = V.origin.w, band = V.lo.w;
    for (int l = 0; l < nlev; ++l) {
        float c = cell0 * float(1 << l);
        float3 g = (p - V.origin.xyz) / c;
        int3 llo = V.lev_lo[l].xyz, ldim = V.lev_dim[l].xyz;
        if (l == nlev - 1)
            g = clamp(g, float3(llo * 8), float3((llo + ldim) * 8) - 1e-3);
        int3 b = int3(floor(g / 8.0));
        int3 ib = b - llo;
        if (any(ib < int3(0)) || any(ib >= ldim)) continue;
        int slot = V.index.Load(int4(ib + int3(0, 0, V.lev_lo[l].w), 0));
        if (slot < 0) continue;
        float3 local = clamp(g - float3(b) * 8.0, 0.0, 8.0);
        int3 s = int3(slot % V.slots.x, (slot / V.slots.x) % V.slots.y, slot / (V.slots.x * V.slots.y));
        float q;
        if (exact) {
            int3 i0 = min(int3(floor(local)), int3(7)) + s * 9;
            float3 f = local - float3(i0 - s * 9);
            float4 z0 = float4(atlas_at(i0), atlas_at(i0 + int3(1, 0, 0)), atlas_at(i0 + int3(0, 1, 0)),
                               atlas_at(i0 + int3(1, 1, 0)));
            float4 z1 = float4(atlas_at(i0 + int3(0, 0, 1)), atlas_at(i0 + int3(1, 0, 1)),
                               atlas_at(i0 + int3(0, 1, 1)), atlas_at(i0 + int3(1, 1, 1)));
            float4 z = lerp(z0, z1, f.z);
            float2 y = lerp(z.xz, z.yw, f.x);
            q = lerp(y.x, y.y, f.y);
        } else {
            uint w, h, dd;
            V.atlas.GetDimensions(w, h, dd);
            q = V.atlas.SampleLevel(F.lin, (float3(s) * 9.0 + local + 0.5) / float3(w, h, dd), 0.0);
        }
        float d = (q * 2.0 - 1.0) * band * c;
        if (l == 0 && V.has_edges != 0) {
            int3 ci = clamp(int3(floor(local)), int3(0), int3(7));
            float e = edge_dist(slot, ci, p - (V.origin.xyz + (float3(b * 8 + ci) + 0.5) * c), gap);
            if (e < 1e29) d = e;
        }
        return d;
    }
    return band * cell0 * float(1 << (nlev - 1));
}
float sdf(float3 p) { float g; return sdf_at(p, g, false); }
float sdf_exact(float3 p) { float g; return sdf_at(p, g, true); }

float3 normal_at(float3 x, float e) {
    return normalize(float3(1, -1, -1) * sdf_exact(x + e * float3(1, -1, -1))
                   + float3(-1, -1, 1) * sdf_exact(x + e * float3(-1, -1, 1))
                   + float3(-1, 1, -1) * sdf_exact(x + e * float3(-1, 1, -1))
                   + float3(1, 1, 1) * sdf_exact(x + e * float3(1, 1, 1)));
}

float2 slab(float3 o, float3 d) {
    float3 inv = 1.0 / d, a = (V.lo.xyz - o) * inv, b = (V.hi.xyz - o) * inv;
    float3 n = min(a, b), f = max(a, b);
    return float2(max(max(n.x, n.y), max(n.z, 0.0)), min(f.x, min(f.y, f.z)));
}

float crossing(float3 o, float3 d, float t, float far, inout int steps, out float closest, out float tclose) {
    closest = 1e9;
    tclose = t;
    float lip = V.hi.w;
    float fp = sdf(o + t * d);
    while (steps < STEPS) {
        steps += 1;
        float tol = V.pixel * (V.ortho != 0 ? 1.0 : max(t, 1e-3));
        float af = abs(fp);
        if (af / tol < closest) { closest = af / tol; tclose = t; }
        float tn = t + max(0.9 * af / lip, 0.5 * tol);
        if (tn > far) return -1.0;
        float f = sdf(o + tn * d);
        if ((f < 0.0) != (fp < 0.0)) {
            float a = t, b = tn;
            for (int k = 0; k < 14; ++k) {
                float m = 0.5 * (a + b), fm = sdf_exact(o + m * d);
                if ((fm < 0.0) == (fp < 0.0)) a = m; else b = m;
            }
            return 0.5 * (a + b);
        }
        t = tn;
        fp = f;
    }
    return -1.0;
}

// value noise in 0..1 (trilinear over a hashed lattice): the MPM looks' mottling
float lattice(int3 c) {
    uint h = uint(c.x) * 73856093u ^ uint(c.y) * 19349663u ^ uint(c.z) * 83492791u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return float(h & 0xFFFFu) / 65535.0;
}
float vnoise(float3 p) {
    float3 f = floor(p), u = p - f;
    u = u * u * (3.0 - 2.0 * u);
    int3 c = int3(f);
    float a = lerp(lerp(lattice(c), lattice(c + int3(1, 0, 0)), u.x),
                   lerp(lattice(c + int3(0, 1, 0)), lattice(c + int3(1, 1, 0)), u.x), u.y);
    float b = lerp(lerp(lattice(c + int3(0, 0, 1)), lattice(c + int3(1, 0, 1)), u.x),
                   lerp(lattice(c + int3(0, 1, 1)), lattice(c + int3(1, 1, 1)), u.x), u.y);
    return lerp(a, b, u.z);
}

// where the material at x was at rest (MPM: x + the store's rest offset, trilinear in its level-0 brick; x where
// there is none), so the Lit textures move with the material and never slide through it
float3 rest_at(float3 x) {
    if (V.look4.w < 0.5) return x;
    float c = V.origin.w;
    float3 g = (x - V.origin.xyz) / c;
    int3 llo = V.lev_lo[0].xyz, ldim = V.lev_dim[0].xyz;
    int3 b = int3(floor(g / 8.0));
    int3 ib = b - llo;
    if (any(ib < int3(0)) || any(ib >= ldim)) return x;
    int slot = V.index.Load(int4(ib + int3(0, 0, V.lev_lo[0].w), 0));
    if (slot < 0) return x;
    int3 s = int3(slot % V.slots.x, (slot / V.slots.x) % V.slots.y, slot / (V.slots.x * V.slots.y));
    // 4 samples a side, at block centres; past the outer ones (the half sample next to each brick face) the
    // edge pair is extended linearly, so both bricks reach the same value at their shared face (no seams)
    float3 q = (g - float3(b) * 8.0) / 2.0 - 0.5;
    int3 i0 = clamp(int3(floor(q)), int3(0), int3(2));
    float3 f = q - float3(i0);
    int3 o = s * 4 + i0;
    float3 r = lerp(lerp(lerp(V.rest.Load(int4(o, 0)).xyz, V.rest.Load(int4(o + int3(1, 0, 0), 0)).xyz, f.x),
                         lerp(V.rest.Load(int4(o + int3(0, 1, 0), 0)).xyz, V.rest.Load(int4(o + int3(1, 1, 0), 0)).xyz, f.x), f.y),
                    lerp(lerp(V.rest.Load(int4(o + int3(0, 0, 1), 0)).xyz, V.rest.Load(int4(o + int3(1, 0, 1), 0)).xyz, f.x),
                         lerp(V.rest.Load(int4(o + int3(0, 1, 1), 0)).xyz, V.rest.Load(int4(o + int3(1, 1, 1), 0)).xyz, f.x), f.y),
                    f.z);
    return x + r;
}

uint hash3(int3 c, uint salt) {
    uint h = uint(c.x) * 73856093u ^ uint(c.y) * 19349663u ^ uint(c.z) * 83492791u ^ salt * 2654435761u;
    h = (h ^ (h >> 16)) * 0x7feb352du;
    h = (h ^ (h >> 15)) * 0x846ca68bu;
    return h ^ (h >> 16);
}

// glints (Sola's rule 1, after Zirr & Kaplanyan 2016 / Deliot & Belcour 2023's counting): crystal facets lie
// ``rate`` per m^2 of the rest surface; a pixel sees a cell of its own size there (rest space, a power of two:
// the facets move with the snow, stand still for a still camera) holding k of them, k Poisson with mean lambda.
// Returns k / lambda (mean 1, so the lobe's energy is only handed out unevenly), blended over two cell sizes.
float spark_at(float3 X, float foot, float rate, uint salt = 0u, float cell_mean = 0.0) {
    if (rate <= 0.0 && cell_mean <= 0.0) return 1.0;
    float lf = log2(max(foot, 1e-6));
    float l0 = floor(lf), fr = lf - l0;
    float out = 0.0;
    for (int j = 0; j < 2; ++j) {
        float size = exp2(l0 + 2.0 + float(j));  // (cells of 4 pixels: a glint survives supersampling and JPEG)
        float lam = cell_mean > 0.0 ? cell_mean : rate * size * size;  // (cell_mean: a count per cell given)
        uint h = hash3(int3(floor(X / size)), uint(int(l0) + j + 64) ^ salt);
        float u = float(h & 0xFFFFFFu) / 16777216.0;
        float k;
        if (lam > 8.0) {  // many: about normal
            float u2 = float(hash3(int3(floor(X / size)), uint(int(l0) + j + 977) ^ salt) & 0xFFFFFFu) / 16777216.0;
            k = max(lam + sqrt(lam) * sqrt(-2.0 * log(max(u, 1e-6))) * cos(6.2831853 * u2), 0.0);
        } else {  // Poisson by its CDF
            float p = exp(-lam), c = p;
            k = 0.0;
            while (u > c && k < 32.0) { k += 1.0; p *= lam / k; c += p; }
        }
        out += (j == 0 ? 1.0 - fr : fr) * k / lam;
    }
    return out;
}

// Glints, one ice facet per cell (snow look round 6: counting facets on the smooth lobe lit whole crests at once,
// shards up to 65 px). A pixel-sized cell (4 pixels, rest space, two sizes blended) holds a facet with chance q =
// GLINT_CELLS * rate / 10^4; its normal is drawn from the snow's own GGX lobe round N with the cell's hash, and it
// flashes when that normal lies within GLINT_COS of H (the sun's disc blurred by the crystal's own unevenness), as
// a dot of one to two pixels (one was averaged away by the jittered samples) round a hashed point of the cell. The chance of a flash is q * D(H) (N.H) * solid angle,
// so a flash returns 1 over it: the lobe's energy on average (less the dot's share of its cell), handed out as
// rare points, independent from cell to cell. shade_snow scales them by GLINT_GAIN and caps them. ``rate``: the
// material's glints per m^2 / 10^4 scale (20000 packed: a facet in half the cells).
static const float GLINT_CELLS = 0.25;
static const float GLINT_COS = 0.985;  // 10 degrees (5 left 7 dots per 100k px, dust not sparkle: round 7)
float spark_lobe(float3 X, float foot, float rate, float3 N, float3 H, float rough, float3 Ng) {
    if (rate <= 0.0) return 1.0;
    float a = max(rough * rough, 1e-3), a2 = a * a, NH = max(dot(N, H), 0.0);
    float D = a2 / (3.14159265 * pow(NH * NH * (a2 - 1.0) + 1.0, 2.0));
    float q = clamp(GLINT_CELLS * rate * 1e-4, 1e-4, 1.0);
    float P = clamp(D * NH * 6.2831853 * (1.0 - GLINT_COS), 1e-6, 1.0);
    float3 T = normalize(cross(N, abs(N.z) < 0.9 ? float3(0, 0, 1) : float3(1, 0, 0)));
    float3 B = cross(N, T);
    float lf = log2(max(foot, 1e-6));
    float l0 = floor(lf), fr = lf - l0;
    float out = 0.0;
    for (int j = 0; j < 2; ++j) {
        float size = exp2(l0 + 2.0 + float(j));
        int3 c = int3(floor(X / size));
        uint salt = uint(int(l0) + j + 64);
        float u1 = float(hash3(c, salt) & 0xFFFFFFu) / 16777216.0;
        if (u1 >= q) continue;
        float u2 = float(hash3(c, salt + 977u) & 0xFFFFFFu) / 16777216.0;
        float u3 = float(hash3(c, salt + 1931u) & 0xFFFFFFu) / 16777216.0;
        float th = atan(a * sqrt(u2 / max(1.0 - u2, 1e-6))), ph = 6.2831853 * u3;
        float3 m = sin(th) * (cos(ph) * T + sin(ph) * B) + cos(th) * N;
        if (dot(m, H) < GLINT_COS) continue;
        uint hc = hash3(c, salt + 3089u);
        float3 at = (float3(c) + 0.25 + 0.5 * float3(float(hc & 1023u), float((hc >> 10) & 1023u),
                                                    float((hc >> 20) & 1023u)) / 1024.0) * size;
        float3 d = X - at;
        float r = length(d - Ng * dot(d, Ng));  // across the surface (the true one: round the micro-relief
        // normal, deep grain tilted the dot into slivers up to 30 px, round 8)
        out += (j == 0 ? 1.0 - fr : fr) * (1.0 - smoothstep(0.75 * foot, 1.5 * foot, r)) / (q * P);
    }
    return out;
}

// micro relief of the material at rest (four octaves an octave apart, faded by the pixel's footprint so it never shimmers): the
// normal tilted by the gradient of a height ``depth`` deep at ``scale``, two thirds of it at half the size, and so on
float3 micro_normal(float3 N, float3 X, float depth, float scale, float foot) {
    if (depth <= 0.0) return N;
    float3 g = float3(0.0);
    float s = scale, d = depth;
    for (int o = 0; o < 4; ++o, s *= 0.5, d *= 0.67) {  // (each octave keeps a third of the slope: round 8)
        float w = smoothstep(2.0 * foot, 4.0 * foot, s);
        if (w <= 0.0) break;
        float e = 0.25 * s;
        float h0 = vnoise(X / s);
        g += w * d / e * float3(vnoise((X + float3(e, 0, 0)) / s) - h0, vnoise((X + float3(0, e, 0)) / s) - h0,
                                vnoise((X + float3(0, 0, e)) / s) - h0);
    }
    return normalize(N - (g - dot(g, N) * N));
}

float wire_lines(float3 x, float3 N, float3 d, float t) {
    float w = V.pixel * (V.ortho != 0 ? 1.0 : max(t, 1e-3));
    float gap;
    sdf_at(x, gap, false);
    float l = 1.0 - smoothstep(0.6 * w, 1.4 * w, gap);
    float sil = 1.0 - smoothstep(0.12, 0.28, abs(dot(N, d)));
    l = max(l, sil);
    float sp = V.grid_step;
    float3 g = (x - V.origin.xyz) / sp;
    for (int a = 0; a < 3; ++a) {
        if (abs(N[a]) > 0.92) continue;
        float dist = abs(frac(g[a] + 0.5) - 0.5) * sp / max(sqrt(1.0 - N[a] * N[a]), 0.2);
        l = max(l, 0.55 * (1.0 - smoothstep(0.5 * w, 1.1 * w, dist)));
    }
    return l;
}

struct BoxOut { float4 pos : SV_Position; float3 wpos : TEXCOORD0; };

[shader("vertex")]
BoxOut box_vs(uint vid : SV_VertexID) {
    // the box's 36 corners from the vertex id: face f = vid / 6 (axis f / 2, side f % 2)
    uint f = vid / 6, c = vid % 6;
    const float2 q[6] = { float2(-1, -1), float2(1, -1), float2(1, 1), float2(-1, -1), float2(1, 1), float2(-1, 1) };
    uint axis = f / 2;
    float side = (f % 2) == 0 ? -1.0 : 1.0;
    float3 p = float3(0.0);
    p[axis] = side;
    p[(axis + 1) % 3] = q[c].x * side;
    p[(axis + 2) % 3] = q[c].y;
    BoxOut o;
    o.wpos = lerp(V.lo.xyz, V.hi.xyz, p * 0.5 + 0.5);
    o.pos = mul(F.view_proj, float4(o.wpos, 1.0));
    return o;
}

float depth_of(float3 x) {
    float4 clip = mul(F.view_proj, float4(x, 1.0));
    return clamp(clip.z / clip.w, 0.0, 1.0);
}

[shader("fragment")]
DepthTargets field_fs(BoxOut i) {
    DepthTargets t;
    float3 o = F.eye.xyz, d = normalize(i.wpos - F.eye.xyz);
    if (V.ortho != 0) {
        d = normalize(V.ortho_dir.xyz);
        o = i.wpos - d * dot(V.hi.xyz - V.lo.xyz, float3(1.0)) * 2.0;
    }
    float2 span = slab(o, d);
    if (span.y <= span.x) discard;
    int steps = 0;
    float closest, tclose;
    float t0 = span.x;
    float3 base = D.base.rgb;
    int mode = V.mode;
    float cell0 = V.origin.w;
    if (sdf(o + t0 * d) < 0.0 && mode != 1 && mode != 2) {
        t.depth = depth_of(o + t0 * d);
        if (mode == 4) return t;
        t.normal = float4(0.0, 0.0, 1.0, 1.0);
        t.color = float4(base * 0.35, 1.0);
        return t;
    }
    float tt = crossing(o, d, t0, span.y, steps, closest, tclose);
    float cover = 1.0;
    if (tt < 0.0) {
        if (closest > 1.5 || mode == 4) discard;
        float3 xc = o + tclose * d;
        float3 Nc = normal_at(xc, max(0.5 * cell0, 0.5 * V.pixel * tclose));
        if (abs(dot(Nc, d)) > 0.45) discard;
        float tolc = V.pixel * max(tclose, 1e-3);
        if (sdf(xc - Nc * (abs(sdf(xc)) + max(tolc, 0.25 * cell0))) >= 0.0) discard;
        cover = clamp(1.5 - closest, 0.0, 1.0);
        if (cover <= 0.0) discard;
        tt = tclose;
    }
    float3 x = o + tt * d;
    t.depth = depth_of(x);
    if (mode == 4) return t;
    float3 N = normal_at(x, max(0.5 * cell0, 0.5 * V.pixel * tt));
    float3 Vv = -d;
    if (dot(N, Vv) < 0.0) N = -N;
    float3 Nv = view_normal(N);
    t.normal = float4(Nv, cover > 0.99 ? 1.0 : 0.0);
    if (mode == 1 || mode == 2) {
        float3 acc = float3(0.0);
        float acc_a = 0.0;
        float3 L0 = normalize(F.light.xyz);
        for (int layer = 0; layer < LAYERS; ++layer) {
            float l = wire_lines(x, N, d, tt);
            float shade = 0.55 + 0.45 * abs(dot(N, L0));
            float3 c = mode == 2 ? lerp(base * shade, V.line_col.rgb, l) : V.line_col.rgb;
            float a = mode == 2 ? max(V.alpha, l * V.line_col.a) : l * (layer == 0 ? 1.0 : V.line_col.a);
            a *= cover;
            acc += (1.0 - acc_a) * a * c;
            acc_a += (1.0 - acc_a) * a;
            if (acc_a > 0.98) break;
            float tn = crossing(o, d, tt + 2.0 * V.pixel * max(tt, 1e-3), span.y, steps, closest, tclose);
            if (tn < 0.0) break;
            tt = tn;
            x = o + tt * d;
            cover = 1.0;
            N = normal_at(x, max(0.5 * cell0, 0.5 * V.pixel * tt));
        }
        if (acc_a < 0.004) discard;
        t.color = float4(acc / acc_a, acc_a);
        return t;
    }
    if (mode == 3) {  // Lit: the film's key light, sky and shadow map, in linear HDR
        float3 Lk = normalize(G.key_dir.xyz);
        float3 albedo = pow(base, float3(2.2));
        float rough = G.rough, metallic = G.metallic;
        if (V.look.x >= 0.0) {  // the material's own look (MPM sand, snow, mud): its roughness and mottling
            rough = V.look.x;
            metallic = 0.0;
            float foot = V.pixel * max(tt, 1e-3);  // the pixel's size here: finer octaves fade out (no shimmer)
            float3 X = rest_at(x);  // textures in the material's rest place: they move with it
            float m = 0.0, wsum = 0.0, s = V.look.y;
            for (int o = 0; o < 3; ++o, s *= 0.25) {
                float w = smoothstep(2.0 * foot, 4.0 * foot, s) / float(1 << o);
                m += w * (vnoise(X / s) - 0.5);
                wsum += 1.0 / float(1 << o);
            }
            albedo = lerp(albedo, pow(V.look2.rgb, float3(2.2)), saturate(0.5 + m / max(wsum, 1e-3)) * V.look.z);
            rough = saturate(rough * (1.0 + 0.6 * m / max(wsum, 1e-3)));  // damp and dry, wetter and drier patches
            if (V.look3.x > 0.0) {  // snow: micro relief, ice's F0, wrap, glints
                float3 Ns = micro_normal(N, X, V.look3.y, V.look3.w, foot);
                float sh = shadow_at(x, N, Lk);
                // sky occlusion from the field: how far the surface along N falls short of open space, 1-4 cm out;
                // at least half the sky stays (light diffuses through snow: a hole in it is blue, never black)
                float occl = 0.0;
                for (int k = 1; k <= 4; ++k) {
                    float d = 0.01 * float(k);
                    occl += max(d - sdf(x + N * d), 0.0) / d * exp2(-float(k));
                }
                t.color = float4(shade_snow(albedo, rough, V.look3.x, V.look4.rgb,
                                            spark_lobe(X, foot, V.look3.z, Ns, normalize(Lk + Vv), rough, N), Ns,
                                            Vv, Lk, G.key_col.rgb, sh, clamp(1.0 - occl, 0.5, 1.0)), cover);
                return t;
            }
        }
        t.color = float4(shade_m(albedo, rough, metallic, N, Vv, Lk, G.key_col.rgb, shadow_at(x, N, Lk)), cover);
        return t;
    }
    float3 L = normalize(F.light.xyz);
    if (F.lighting != 0) {
        t.color = float4(solid_other(F.lighting, Nv, base), cover);
        return t;
    }
    t.color = float4(studio(base, N, Vv, L), cover);
    return t;
}

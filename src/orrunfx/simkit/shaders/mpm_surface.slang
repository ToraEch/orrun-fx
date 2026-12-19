// SPDX-License-Identifier: GPL-3.0-or-later
// The surface of MPM particles as a signed distance (orrunfx.mpm.surface), sampled at any points: Zhu and
// Bridson 2005 ("Animating sand as a fluid"), phi = |p - weighted mean of the particles near p| - their radius,
// with weights (1 - s^2)^3 out to radius R. Inside the material, where the particles' summed weight passes most
// of a full neighbourhood's in a kernel twice as wide (2 R: past the surface's own cells), phi is pushed down
// towards -deep: Zhu-Bridson alone reads about -r all through
// the inside, and a brick store keeps a brick wherever a corner reads near 0. Where no particle is within R,
// phi = the nearest particle's distance less r (up to ``far``): a lower bound, as a ray marcher needs.
// With ``G`` (Yu and Turk 2013, "Reconstructing surfaces of particle-based fluids using anisotropic kernels"),
// the particles are first smoothed (surf_aniso: x_bar, a step towards their neighbours' weighted mean) and each
// gets a kernel stretched along its neighbours' spread (G: p -> kernel space), so a thin sheet reads as a sheet,
// not a row of beads, and the seeding lattice's ridges are smoothed away.
import hashgrid;
import svd3;

struct SurfArgs
{
    float* x;           // particles, float3 packed
    HashGrid* grid;     // over them, cell width >= R
    float* points;      // query points, float3 packed
    float* out;         // phi per point
    int n;              // points
    float R, r, rho0;   // kernel radius, particle radius, summed weight of a full neighbourhood
    float deep;         // how far down the inside is pushed
    float far;          // how far out the nearest particle is looked for where none is within R
    float* G;           // per particle 3x3 (row major) kernel transform, or the address of x with aniso 0
    int aniso;          // 1: weights through G (x = the smoothed centres), 0: isotropic radius R
    float reach;        // neighbour search radius: R, or the longest stretched kernel
    float* xp;          // surf_rest: the particles' own places (x is the smoothed centres with aniso)
    float* x0;          // surf_rest: their places at rest (where each started)
    float* rest;        // surf_rest out: per point, float3 packed, the offset to its place at rest
};

struct AnisoArgs
{
    float* x;           // particles
    HashGrid* grid;     // over x, cell width >= R
    float* xbar;        // out: smoothed centres
    float* G;           // out: kernel transforms
    int n;
    float R;            // neighbourhood radius
    float lam;          // smoothing step towards the neighbours' mean (Yu-Turk lambda)
    float kr;           // most stretch: largest / smallest principal spread
    int neps;           // fewer neighbours than this: isotropic
    int pad;
};


float3x3 kernel_of(SurfArgs a, int j)
{
    int b = 9 * j;
    return float3x3(a.G[b], a.G[b + 1], a.G[b + 2], a.G[b + 3], a.G[b + 4], a.G[b + 5], a.G[b + 6], a.G[b + 7],
                    a.G[b + 8]);
}

float surf_phi(SurfArgs a, float3 p)
{
    HashGridQuery q = hash_grid_query(*a.grid, p, a.reach);
    float ws = 0.0;
    float3 xs = float3(0.0);
    float inv = 1.0 / a.R;
    int j;
    while (q.next(j))
    {
        float3 xj = float3(a.x[3 * j], a.x[3 * j + 1], a.x[3 * j + 2]);
        float3 d = a.aniso != 0 ? mul(kernel_of(a, j), p - xj) : (p - xj) * inv;
        float s2 = dot(d, d);
        if (s2 < 1.0)
        {
            float w = (1.0 - s2) * (1.0 - s2) * (1.0 - s2);
            ws += w;
            xs += w * xj;
        }
    }
    float phi;
    if (ws > 0.0)
    {
        phi = length(p - xs / ws) - a.r;
        if (ws > 0.5 * a.rho0)  // maybe deep inside: ask a kernel twice as wide (far less noisy than this one)
        {
            float ww = 0.0;
            float inv2 = 0.5 * inv;
            HashGridQuery w2 = hash_grid_query(*a.grid, p, 2.0 * a.R);
            while (w2.next(j))
            {
                float3 d = (p - float3(a.x[3 * j], a.x[3 * j + 1], a.x[3 * j + 2])) * inv2;
                float s2 = dot(d, d);
                if (s2 < 1.0) ww += (1.0 - s2) * (1.0 - s2) * (1.0 - s2);
            }
            // (faded in over ws 0.5 .. 0.7 rho0, so phi stays continuous where the wide kernel starts being asked)
            phi -= smoothstep(0.93, 1.0, ww / (8.0 * a.rho0)) * smoothstep(0.5, 0.7, ws / a.rho0) * a.deep;
        }
        phi = min(phi, a.reach);
    }
    else  // out of reach of every particle: the nearest one's distance (a lower bound), up to far
    {
        float best = a.far;
        HashGridQuery f = hash_grid_query(*a.grid, p, a.far);
        while (f.next(j))
        {
            float3 xj = float3(a.x[3 * j], a.x[3 * j + 1], a.x[3 * j + 2]);
            best = min(best, length(p - xj));
        }
        phi = best - a.r;  // (no particle's kernel reaches p, so the nearest is at least that far: continuous)
    }
    return phi;
}


// --- the surface as bricks, on the GPU (orrunfx.mpm.surface.ParticleSurface.store) --------------------------
// BrickStore.from_distance's sparse build, level by level from the top: cull candidates by their centre (Lipschitz
// bound), sample their 8^3 corners, quantise (unified/bricks.py: round((clip(d / (band cell), -1, 1) + 1) 127.5)),
// keep a brick when a corner is within keep cells, and make the kept bricks' 8 children the next level's candidates.
// Compaction is a prefix sum (simkit Scan); the host reads one count per pass to size the next.
struct BuildArgs
{
    SurfArgs* s;
    int* cand;          // candidate brick coords, int3 packed
    int* cand_out;      // compacted / children coords
    uint* flags;        // 1: survives this pass
    uint* offs;         // exclusive scan of flags
    uint* sdf;          // 128 uints (512 quantised corners) per candidate
    uint* sdf_out;      // compacted
    uint* dmin;         // min |d| over a candidate's corners, float bits
    uint* count;        // [0]: survivors of the last pass (bb_last)
    float ox, oy, oz;   // store origin
    float cl;           // this level's cell
    float band;         // cells of quantised range
    float reach;        // cull: |d(centre)| above this cannot have a corner within keep cells
    float keep_d;       // keep * cl
    int n;              // candidates (or top bricks)
    int bx, by, bz;     // top: first brick
    int tx, ty, tz;     // top: bricks along each axis
    int pad;
};

// one push-constant struct for the module's kernels (vkreplay): surf_eval reads a, the build kernels b, surf_aniso c
struct Push
{
    SurfArgs* a;
    BuildArgs* b;
    AnisoArgs* c;
    int off;
    int pad;
};
[[vk::push_constant]] ConstantBuffer<Push> bp;

int3 cand_at(int* c, int i) { return int3(c[3 * i], c[3 * i + 1], c[3 * i + 2]); }
void cand_put(int* c, int i, int3 v) { c[3 * i] = v.x; c[3 * i + 1] = v.y; c[3 * i + 2] = v.z; }

[shader("compute")][numthreads(64, 1, 1)]
void bb_top(uint3 t: SV_DispatchThreadID)
{
    BuildArgs b = *bp.b;
    int i = int(t.x) + bp.off;
    if (i >= b.n) return;
    cand_put(b.cand, i, int3(b.bx + i % b.tx, b.by + (i / b.tx) % b.ty, b.bz + i / (b.tx * b.ty)));
}

[shader("compute")][numthreads(64, 1, 1)]
void bb_cull(uint3 t: SV_DispatchThreadID)
{
    BuildArgs b = *bp.b;
    int i = int(t.x) + bp.off;
    if (i >= b.n) return;
    float3 c = float3(b.ox, b.oy, b.oz) + (float3(cand_at(b.cand, i)) + 0.5) * (8.0 * b.cl);
    b.flags[i] = abs(surf_phi(*b.s, c)) <= b.reach ? 1u : 0u;
}

// survivors of a cull: coords to cand_out, their corner minimum reset
[shader("compute")][numthreads(64, 1, 1)]
void bb_compact(uint3 t: SV_DispatchThreadID)
{
    BuildArgs b = *bp.b;
    int i = int(t.x) + bp.off;
    if (i >= b.n) return;
    uint o = b.offs[i];
    if (b.flags[i] == 0u) return;
    cand_put(b.cand_out, int(o), cand_at(b.cand, i));
    b.dmin[o] = 0x7f800000u;
}

// four corners per thread: z * 64 + y * 8 + x, byte k of uint w = corner 4 w + k
[shader("compute")][numthreads(64, 1, 1)]
void bb_corners(uint3 t: SV_DispatchThreadID)
{
    BuildArgs b = *bp.b;
    int j = int(t.x) + bp.off;
    if (j >= b.n * 128) return;
    int i = j >> 7;
    int w = j & 127;
    int3 base = cand_at(b.cand, i) * 8;
    float3 o = float3(b.ox, b.oy, b.oz);
    float scale = 1.0 / (b.band * b.cl);
    uint word = 0u;
    float lo = 3.0e38;
    for (int k = 0; k < 4; k++)
    {
        int c = 4 * w + k;
        int3 g = base + int3(c & 7, (c >> 3) & 7, c >> 6);
        float d = surf_phi(*b.s, o + float3(g) * b.cl);
        lo = min(lo, abs(d));
        float q = round((clamp(d * scale, -1.0, 1.0) + 1.0) * 127.5);
        word |= (uint(q) & 255u) << (8u * uint(k));
    }
    b.sdf[j] = word;
    InterlockedMin(b.dmin[i], asuint(lo));
}

[shader("compute")][numthreads(64, 1, 1)]
void bb_keep(uint3 t: SV_DispatchThreadID)
{
    BuildArgs b = *bp.b;
    int i = int(t.x) + bp.off;
    if (i >= b.n) return;
    b.flags[i] = asfloat(b.dmin[i]) <= b.keep_d ? 1u : 0u;
}

// kept bricks: coords to cand_out, corners to sdf_out (one thread per uint)
[shader("compute")][numthreads(64, 1, 1)]
void bb_gather(uint3 t: SV_DispatchThreadID)
{
    BuildArgs b = *bp.b;
    int j = int(t.x) + bp.off;
    if (j >= b.n * 128) return;
    int i = j >> 7;
    if (b.flags[i] == 0u) return;
    uint o = b.offs[i];
    b.sdf_out[o * 128 + (j & 127)] = b.sdf[j];
    if ((j & 127) == 0) cand_put(b.cand_out, int(o), cand_at(b.cand, i));
}

// survivors of a pass (after the scan)
[shader("compute")][numthreads(64, 1, 1)]
void bb_last(uint3 t: SV_DispatchThreadID)
{
    BuildArgs b = *bp.b;
    if (t.x == 0u && b.n > 0) b.count[0] = b.offs[b.n - 1] + b.flags[b.n - 1];
}

// the next level's candidates: 8 children per kept brick (distinct parents give distinct children)
[shader("compute")][numthreads(64, 1, 1)]
void bb_kids(uint3 t: SV_DispatchThreadID)
{
    BuildArgs b = *bp.b;
    int j = int(t.x) + bp.off;
    if (j >= b.n * 8) return;
    int k = j & 7;
    cand_put(b.cand_out, j, cand_at(b.cand, j >> 3) * 2 + int3(k & 1, (k >> 1) & 1, k >> 2));
}

[shader("compute")][numthreads(64, 1, 1)]
void surf_eval(uint3 t: SV_DispatchThreadID)
{
    SurfArgs a = *bp.a;
    int i = int(t.x) + bp.off;
    if (i >= a.n) return;
    a.out[i] = surf_phi(a, float3(a.points[3 * i], a.points[3 * i + 1], a.points[3 * i + 2]));
}

// The offset from a point to where its material was at rest (docs/MPM.md "Look": textures that move with the
// material): a weighted least-squares affine map from the particles' places to their places at rest (moving least
// squares, the round kernel's weights out to R; the nearest particle's offset where none is that close), so a
// turned or bent piece maps right at its surface too, which sits a particle radius out from the centres. A texture
// read at p + offset sticks to the snow as it moves, bends and breaks; one read at p slides through it.
[shader("compute")][numthreads(64, 1, 1)]
void surf_rest(uint3 t: SV_DispatchThreadID)
{
    SurfArgs a = *bp.a;
    int i = int(t.x) + bp.off;
    if (i >= a.n) return;
    float3 p = float3(a.points[3 * i], a.points[3 * i + 1], a.points[3 * i + 2]);
    // (with aniso the grid holds the smoothed centres, a spacing or less from the particles' own places, which
    // the weights use: asking out to far, 8 spacings, finds every particle within R = 2 of p either way)
    HashGridQuery q = hash_grid_query(*a.grid, p, a.far);
    float ws = 0.0, best = 1e30;
    float3 xs = float3(0.0), Xs = float3(0.0), ub = float3(0.0);
    float3x3 Cxx = float3x3(0, 0, 0, 0, 0, 0, 0, 0, 0), CXx = Cxx;
    float inv = 1.0 / a.R;
    int j;
    while (q.next(j))  // (offsets from p keep the sums small: float32)
    {
        float3 xj = float3(a.xp[3 * j], a.xp[3 * j + 1], a.xp[3 * j + 2]) - p;
        float3 Xj = float3(a.x0[3 * j], a.x0[3 * j + 1], a.x0[3 * j + 2]) - p;
        float d = length(xj);
        float s2 = d * d * inv * inv;
        if (s2 < 1.0)
        {
            float w = (1.0 - s2) * (1.0 - s2) * (1.0 - s2);
            ws += w;
            xs += w * xj;
            Xs += w * Xj;
            Cxx += w * float3x3(xj.x * xj, xj.y * xj, xj.z * xj);
            CXx += w * float3x3(Xj.x * xj, Xj.y * xj, Xj.z * xj);
        }
        if (d < best) { best = d; ub = Xj - xj; }
    }
    float3 u = ub;
    if (ws > 0.0)
    {
        float3 xm = xs / ws, Xm = Xs / ws;
        float3x3 C = Cxx / ws - float3x3(xm.x * xm, xm.y * xm, xm.z * xm);
        float3x3 D = CXx / ws - float3x3(Xm.x * xm, Xm.y * xm, Xm.z * xm);
        // A = I + Cov(X - x, x) (Cov(x, x) + e I)^-1: regularised towards no deformation, so a thin sheet's
        // flat direction (and noise in a few neighbours) maps as a plain shift
        float e = 0.01 * a.R * a.R;
        float3x3 Cr = C + float3x3(e, 0, 0, 0, e, 0, 0, 0, e);
        float det = determinant(Cr);
        float3x3 A = float3x3(1, 0, 0, 0, 1, 0, 0, 0, 1);
        if (abs(det) > 1e-30)
        {
            float3 c0 = cross(Cr[1], Cr[2]), c1 = cross(Cr[2], Cr[0]), c2 = cross(Cr[0], Cr[1]);
            A += mul(D - C, transpose(float3x3(c0, c1, c2)) / det);
        }
        u = Xm + mul(A, -xm);  // the rest place of p (p is 0 here) less p
    }
    a.rest[3 * i] = u.x;
    a.rest[3 * i + 1] = u.y;
    a.rest[3 * i + 2] = u.z;
}

// --- Yu-Turk smoothing and kernels, one thread per particle -----------------------------------------------------
[shader("compute")][numthreads(64, 1, 1)]
void surf_aniso(uint3 t: SV_DispatchThreadID)
{
    AnisoArgs a = *bp.c;
    int i = int(t.x) + bp.off;
    if (i >= a.n) return;
    float3 xi = float3(a.x[3 * i], a.x[3 * i + 1], a.x[3 * i + 2]);
    HashGridQuery q = hash_grid_query(*a.grid, xi, a.R);
    float ws = 0.0;
    float3 xw = float3(0.0);
    int cnt = 0;
    int j;
    while (q.next(j))
    {
        float3 xj = float3(a.x[3 * j], a.x[3 * j + 1], a.x[3 * j + 2]);
        float s = length(xj - xi) / a.R;
        if (s < 1.0)
        {
            float w = 1.0 - s * s * s;
            ws += w;
            xw += w * xj;
            cnt++;
        }
    }
    xw /= max(ws, 1e-30);
    float3x3 C = float3x3(0, 0, 0, 0, 0, 0, 0, 0, 0);
    HashGridQuery q2 = hash_grid_query(*a.grid, xi, a.R);
    while (q2.next(j))
    {
        float3 xj = float3(a.x[3 * j], a.x[3 * j + 1], a.x[3 * j + 2]);
        float s = length(xj - xi) / a.R;
        if (s < 1.0)
        {
            float3 e = xj - xw;
            C += (1.0 - s * s * s) * float3x3(e.x * e, e.y * e, e.z * e);
        }
    }
    C /= max(ws, 1e-30);
    float3 xb = lerp(xi, xw, a.lam);
    a.xbar[3 * i] = xb.x;
    a.xbar[3 * i + 1] = xb.y;
    a.xbar[3 * i + 2] = xb.z;
    float3x3 G = float3x3(1, 0, 0, 0, 1, 0, 0, 0, 1) / a.R;
    if (cnt >= a.neps)
    {
        Svd3 d = svd3(C);  // C symmetric: s = its eigenvalues (largest first), V = their directions
        // spreads as standard deviations (the paper's variances stretch jittered insides into lumps)
        float3 sg = sqrt(abs(d.s));
        sg = max(sg, float3(max(sg.x, 1e-15) / a.kr));
        sg /= pow(sg.x * sg.y * sg.z, 1.0 / 3.0);  // the same volume as the round kernel
        G = mul(mul(d.V, float3x3(1.0 / sg.x, 0, 0, 0, 1.0 / sg.y, 0, 0, 0, 1.0 / sg.z)), transpose(d.V)) / a.R;
    }
    for (int k = 0; k < 9; k++) a.G[9 * i + k] = G[k / 3][k % 3];
}

// SPDX-License-Identifier: GPL-3.0-or-later
// MPM Lite (sand, snow, mud, jelly) on the sims' Vulkan device: moving least squares MPM with affine particle
// transfers (Hu et al. 2018, MLS-MPM; Jiang et al. 2015, APIC), quadratic B-splines, explicit steps.
//
// Grid: sparse, in blocks of 4^3 nodes. A dense table over the domain's blocks (4 bytes per 64 nodes) holds each
// active block's slot; the blocks the particles touch are claimed again every substep, so the grid follows the
// material and costs memory only where it is. Scatter (particles to grid) adds 64-bit fixed-point integers
// (scatter.slang): any thread order gives the same bits, so runs repeat exactly with no sort and no extra pass.
//
// One substep, recorded once (orrunfx.mpm.core) and replayed:
//   mpm_reset   free last substep's blocks (indirect over them), count = 0
//   mpm_mark    each particle claims the blocks its 3^3 stencil touches; a new block clears its nodes
//   mpm_args    indirect sizes for the grid pass and the next reset
//   mpm_p2g     stress (from F) and momentum to the grid
//   mpm_grid    node velocities, gravity, colliders (ground, tank, boxes, field bricks, skin), reaction impulses
//   mpm_g2p     velocities and affine C back, move, F update, plasticity (return mapping per material)
// Materials (kind): 0 jelly (fixed corotated), 1 snow (Stomakhin et al. 2013), 2 sand (Drucker-Prager on Hencky
// strain, Klar et al. 2016, with the volume correction of Tampubolon et al. 2017), 3 mud (Herschel-Bulkley
// viscoplastic, Yue et al. 2015), 4 snow (cohesive non-associative Cam-Clay on Hencky strain: Gaume et al. 2018
// eq. 3-4, Wolper et al. 2019, with its own hardening modulus, stiffening with density, cohesion lost to dilation
// and healed under pressure; orrunfx/mpm/materials.py and docs/MPM.md "Snow").
import scatter;
import svd3;
import bvh;
import bricks;

static const uint NONE = 0xFFFFFFFFu;
static const uint CLAIM = 0xFFFFFFFEu;
static const int MAT = 16;       // floats per material
static const float CC_SHEAR_DAMAGE = 0.25;  // Cam-Clay: plastic shear strain on the friction line counts this much
                                           // of dilation towards breaking bonds
static const int BOX = 24;       // floats per box collider
static const int PART = 24;      // floats per field part
// counts[]: 0 active blocks, 1 overflow, 2 blocks used last reset, 3 -, 4 max particle speed (float key),
// 5 most a material's stiffness grew (snow hardening, float key), 6, 7 -, 8..10 grid pass groups, 12..14 reset groups
static const int C_ACTIVE = 0, C_OVERFLOW = 1, C_PREV = 2, C_SPEED = 4, C_STIFF = 5, C_GRID = 8, C_RESET = 12;

struct MpmSim
{
    float* x;           // 3 per particle
    float* v;           // 3
    float* C;           // 9 (row major)
    float* F;           // 9
    float* plast;       // 2: plastic state (snow: J_p; sand: log J volume correction; Cam-Clay: ln J_p, cohesion)
    uint* mat;          // material slot per particle
    float* mats;        // MAT per material
    uint* table;        // per domain block: its slot, NONE, or CLAIM (claimed past the capacity)
    uint* blocks;       // per slot: packed block coordinate
    uint* counts;
    int64_t* acc;       // 4 per node: mass, momentum (fixed point)
    float* gv;          // 4 per node: velocity, mass
    float* boxes;       // BOX per box collider
    float* planes;      // 4 per plane (n, d) of convex colliders, in the collider's frame
    int64_t* box_imp;   // 6 per box collider: impulse and angular impulse about its centre given to it
    Bvh* box_bvh;
    BrickArrays* bricks;
    float* parts;       // PART per field part
    Mesh* mesh;         // skin of characters (one mesh for all)
    float* mesh_vel;    // 3 per mesh vertex
    float* saved;       // SAVED per particle: the copy mpm_save makes
    float* tri_thick;   // per mesh triangle: its contact skin [m]
    int64_t* mesh_imp;  // 3 per mesh vertex: impulse given to it (vertices from feel_from on: cloth)
    int n, cap, nbx, nby, nbz, n_box, n_parts, has_mesh, feel_from, n_verts;
    int wx, wy, wz;     // the first wall node above the domain's hi on each axis (the lower walls: nodes < 3)
    int pad0;
    float ox, oy, oz, dx, inv_dx, gx, gy, gz;
    float mscale, iscale, ground_z, ground_mu, wall_mu, mesh_thick, mesh_mu, has_ground;
};

struct Push
{
    MpmSim* s;
    float dt;
    int off;            // first particle (or table entry) of this dispatch: big counts go in chunks
};
[[vk::push_constant]] ConstantBuffer<Push> pc;

float3 ld3(float* p, int i) { return float3(p[3 * i], p[3 * i + 1], p[3 * i + 2]); }
void st3(float* p, int i, float3 v) { p[3 * i] = v.x; p[3 * i + 1] = v.y; p[3 * i + 2] = v.z; }

float3x3 ld9(float* p, int i)
{
    int o = 9 * i;
    return float3x3(p[o], p[o + 1], p[o + 2], p[o + 3], p[o + 4], p[o + 5], p[o + 6], p[o + 7], p[o + 8]);
}

void st9(float* p, int i, float3x3 m)
{
    int o = 9 * i;
    for (int r = 0; r < 3; r++)
    {
        p[o + 3 * r] = m[r][0]; p[o + 3 * r + 1] = m[r][1]; p[o + 3 * r + 2] = m[r][2];
    }
}

uint pack_block(int3 b) { return uint(b.x) | (uint(b.y) << 11) | (uint(b.z) << 22); }
int3 unpack_block(uint p) { return int3(int(p & 2047u), int((p >> 11) & 2047u), int(p >> 22)); }

int table_index(MpmSim s, int3 b)
{
    if (any(b < 0) || b.x >= s.nbx || b.y >= s.nby || b.z >= s.nbz) return -1;
    return b.x + s.nbx * (b.y + s.nby * b.z);
}

float3 origin(MpmSim s) { return float3(s.ox, s.oy, s.oz); }

float3 quat_rot(float4 q, float3 v)  // q = (x, y, z, w)
{
    float3 u = q.xyz;
    return v + 2.0 * cross(u, cross(u, v) + q.w * v);
}

float3 quat_inv_rot(float4 q, float3 v) { return quat_rot(float4(-q.xyz, q.w), v); }

// quadratic B-spline weights per axis for fractional offsets fx in [0.5, 1.5)
void weights(float3 fx, out float3 w0, out float3 w1, out float3 w2)
{
    w0 = 0.5 * (1.5 - fx) * (1.5 - fx);
    w1 = 0.75 - (fx - 1.0) * (fx - 1.0);
    w2 = 0.5 * (fx - 0.5) * (fx - 0.5);
}

float wsel(float3 w0, float3 w1, float3 w2, int k, int axis)
{
    float3 w = k == 0 ? w0 : (k == 1 ? w1 : w2);
    return w[axis];
}

// --- materials -------------------------------------------------------------------------------------------------

float mat_f(MpmSim s, uint m, int k) { return s.mats[int(m) * MAT + k]; }

// Kirchhoff stress tau = P F^T of the elastic part
float3x3 kirchhoff(MpmSim s, uint m, float3x3 F, float2 pl)
{
    int kind = int(mat_f(s, m, 0));
    float mu = mat_f(s, m, 1), lam = mat_f(s, m, 2);
    float3x3 I = float3x3(1, 0, 0, 0, 1, 0, 0, 0, 1);
    if (kind == 3)  // mud: kappa/2 (J^2 - 1) I + mu dev(J^(-2/3) F F^T)
    {
        float J = determinant(F);
        float kappa = mat_f(s, m, 8);
        float3x3 b = mul(F, transpose(F)) * pow(max(abs(J), 1.0e-6), -2.0 / 3.0);
        float tr = (b[0][0] + b[1][1] + b[2][2]) / 3.0;
        return 0.5 * kappa * (J * J - 1.0) * I + mu * (b - tr * I);
    }
    Svd3 d = svd3(F);
    if (kind == 4)  // Cam-Clay snow: Hencky, stiffer as it packs
    {
        float h = cc_stiff(s, m, pl.x);
        mu *= h;
        lam *= h;
    }
    if (kind == 2 || kind == 4)  // Hencky, tau = U (2 mu eps + lambda tr(eps)) U^T
    {
        float3 e = log(max(abs(d.s), float3(1.0e-4)));
        float3 t = 2.0 * mu * e + lam * (e.x + e.y + e.z);
        return mul(d.U, mul(diag3(t), transpose(d.U)));
    }
    if (kind == 1)  // snow hardens as it is packed (J_p < 1)
    {
        float h = clamp(exp(mat_f(s, m, 10) * (1.0 - pl.x)), mat_f(s, m, 12), mat_f(s, m, 11));
        mu *= h;
        lam *= h;
    }
    float J = d.s.x * d.s.y * d.s.z;
    float3x3 R = mul(d.U, transpose(d.V));
    return 2.0 * mu * mul(F - R, transpose(F)) + lam * (J - 1.0) * J * I;
}

// Cam-Clay snow: how much stiffer than at rest at plastic state ln J_p = a (Scapozza 2004: E ~ exp(0.0149 rho);
// rho = rho0 exp(a0 - a)), within [min, max] (the max is a cost cap)
float cc_stiff(MpmSim s, uint m, float a)
{
    float k = mat_f(s, m, 12), a0 = mat_f(s, m, 13);
    return clamp(exp(min(k * (exp(a0 - a) - 1.0), 20.0)), mat_f(s, m, 7), mat_f(s, m, 14));
}

// consolidation pressure p0 at ln J_p = a (Gaume 2018 eq. 4 with the hardening modulus K_h for the bulk modulus;
// the argument capped so float32 sinh cannot overflow; a floor so p0 = 0 is never a single point)
float cc_p0(MpmSim s, uint m, float a)
{
    float kh = mat_f(s, m, 11);
    return kh * max(sinh(min(mat_f(s, m, 10) * max(-a, 0.0), 20.0)), 1.0e-4);
}

// The Cam-Clay yield function (Gaume 2018 eq. 3) at pressure p, shear q, cap p0, cohesion b
float cc_y(float p, float q, float p0, float b, float M)
{
    return (1.0 + 2.0 * b) * q * q + M * M * (p + b * p0) * (p - p0);
}

// The Cam-Clay return on principal Hencky strains e (Gaume 2018 eq. 3: y = (1 + 2b) q^2 + M^2 (p + b p0)(p - p0),
// q = sqrt(3/2) |dev tau|, p = -kappa tr(e), p0 = K_h sinh(xi max(-ln J_p, 0)) with cohesion b = beta * pl.y).
// - Pulled past the tension tip (p < -b p0): the strain goes to the tip, the extra volume to ln J_p (softens).
// - Dense side (p above the ellipse's centre, or past the cap): the snow packs. The plastic volume change
//   (ln J_p) is solved so that the trial shear sits on the surface it hardens to, the shear kept: the
//   consistency condition of a hardening return (Borja & Lee 1990), not a projection to the cap's tip, which
//   would wipe the shear each time it packs (lateral stress = vertical, so packed snow flowed aside like a
//   liquid under a boot). Past the most the surface can grow there (its centre), the shear is scaled back.
// - Loose side: the shear is scaled back at the same p (non-associative) to the surface, or to the friction line
//   q = M (p + b p0) through the tension tip where that is lower. Without the line, the ellipse's vertical
//   tangent at low pressure is a strength broken snow does not have: snow with no cohesion stood as a 20 cm
//   wall. The line is Mohr-Coulomb with cohesion M b p0 (intact powder holds a wall; broken snow, b = 0, has
//   friction only and runs to a heap). Past the ellipse ln J_p takes the change to where the ray from the
//   ellipse's centre through the trial state meets it (Wolper 2019): it dilates and softens.
// Dilation breaks bonds: cohesion pl.y loses dV / soften strain (shear on the friction line alone does not:
// counting it too shattered a packed block dropped 30 cm, where real ones hold); packing heals it over the heal
// time, whenever it is pressed and not breaking (resting debris sinters too).
float3 cc_return(MpmSim s, uint m, float3 e, inout float2 pl, float dt)
{
    float h = cc_stiff(s, m, pl.x);
    float mu = mat_f(s, m, 1) * h, lam = mat_f(s, m, 2) * h;
    float kappa = lam + 2.0 / 3.0 * mu;
    float M = mat_f(s, m, 8);
    float b = mat_f(s, m, 9) * clamp(pl.y, 0.0, 1.0);
    float p0 = cc_p0(s, m, pl.x);
    float tr = e.x + e.y + e.z;
    float3 ed = e - tr / 3.0;
    float p = -kappa * tr;
    float q = 2.449489743 * mu * length(ed);  // sqrt(3/2) * 2 mu |dev e|
    float da = 0.0, dq = 0.0;  // plastic volume change (ln J_p), plastic shear strain on the loose side
    float3 out = e;
    float pc = 0.5 * (1.0 - b) * p0;  // the ellipse's centre
    if (p < -b * p0)  // pulled past what it holds in tension
    {
        // the tip as it is after the cohesion this opening breaks: kappa trn = beta p0 (c - (tr - trn) / soften)
        float kd = mat_f(s, m, 9) * p0 / mat_f(s, m, 5);
        float trn = 0.0;  // (kappa <= kd: any opening breaks all of it)
        if (kappa > kd) trn = min(max((mat_f(s, m, 9) * p0 * clamp(pl.y, 0.0, 1.0) - kd * tr) / (kappa - kd), 0.0), b * p0 / kappa);
        da = tr - trn;
        out = float3(trn / 3.0);
    }
    else if (cc_y(p, q, p0, b, M) > 1.0e-6 * M * M * p0 * p0 || (p < pc && q > M * (p + b * p0)))
    {
        if (p > pc)  // dense side: pack
        {
            // the centre: where p - kappa da meets the centre of the surface hardened by da (da < 0)
            float lo = -p / kappa, hi = 0.0;
            for (int it = 0; it < 24; it++)
            {
                float mid = 0.5 * (lo + hi);
                if (p + kappa * mid - 0.5 * (1.0 - b) * cc_p0(s, m, pl.x + mid) > 0.0) hi = mid; else lo = mid;
            }
            float dc = hi;
            float pn = p + kappa * dc, p0n = cc_p0(s, m, pl.x + dc);
            if (cc_y(pn, q, p0n, b, M) > 0.0)  // even the centre cannot hold this shear: pack to it, scale back
            {
                da = dc;
                float qn = sqrt(max(-M * M * (pn + b * p0n) * (pn - p0n) / (1.0 + 2.0 * b), 0.0));
                ed *= qn / q;
            }
            else
            {
                lo = dc; hi = 0.0;
                for (int it = 0; it < 24; it++)
                {
                    float mid = 0.5 * (lo + hi);
                    if (cc_y(p + kappa * mid, q, cc_p0(s, m, pl.x + mid), b, M) > 0.0) hi = mid; else lo = mid;
                }
                da = lo;
            }
            out = (tr - da) / 3.0 + ed;
        }
        else if (q > 0.0)  // loose side: scale the shear back (to the ellipse, or the friction line), dilate
        {
            float qe = sqrt(max(-M * M * (p + b * p0) * (p - p0) / (1.0 + 2.0 * b), 0.0));
            float qn = min(qe, M * (p + b * p0));
            out = tr / 3.0 + ed * (qn / q);
            dq = (q - qn) / (3.0 * mu);
            if (cc_y(p, q, p0, b, M) > 0.0)
            {
                float dp = p - pc;
                float t = M * 0.5 * (1.0 + b) * p0 / sqrt((1.0 + 2.0 * b) * q * q + M * M * dp * dp);
                da = (pc + t * dp - p) / kappa;
            }
            // the stress onto the surface as it is after this step's softening, so a resting state does not
            // yield (and soften) again every substep under the same load
            float an = min(pl.x + da, mat_f(s, m, 15));
            float bn = mat_f(s, m, 9) * max(clamp(pl.y, 0.0, 1.0) - (max(da, 0.0) + CC_SHEAR_DAMAGE * dq) / mat_f(s, m, 5), 0.0);
            float p0n = cc_p0(s, m, an);
            float qen = sqrt(max(-M * M * (p + bn * p0n) * (p - p0n) / (1.0 + 2.0 * bn), 0.0));
            out = tr / 3.0 + ed * (min(min(qn, qen), max(M * (p + bn * p0n), 0.0)) / q);
        }
    }
    pl.x = min(pl.x + da, mat_f(s, m, 15));  // never looser than its loosest (broken snow keeps some cap)
    if (da > 0.0 || dq > 0.0) pl.y = max(pl.y - (max(da, 0.0) + CC_SHEAR_DAMAGE * dq) / mat_f(s, m, 5), 0.0);
    else if (p > 0.0) pl.y = min(pl.y + (1.0 - pl.y) * min(dt * mat_f(s, m, 6), 1.0), 1.0);  // sinters
    // the stiffness follows ln J_p: scale the elastic strain so the stress does not jump with it (else packing
    // snow would gain energy from nothing)
    return out * (h / cc_stiff(s, m, pl.x));
}

// Herschel-Bulkley return: the deviatoric stress norm x in (k, sn] with x + c ((x - k) / eta)^(1/n) = sn
float hb_return(float sn, float k, float c, float eta, float n)
{
    if (abs(n - 1.0) < 1.0e-4) return k + (sn - k) / (1.0 + c / eta);
    float lo = k, hi = sn;
    for (int it = 0; it < 30; it++)
    {
        float x = 0.5 * (lo + hi);
        float f = x + c * pow(max(x - k, 0.0) / eta, 1.0 / n) - sn;
        if (f > 0.0) hi = x; else lo = x;
    }
    return 0.5 * (lo + hi);
}

// plastic return mapping: the new elastic F and plastic state
void plasticity(MpmSim s, uint m, inout float3x3 F, inout float2 pl, float dt)
{
    int kind = int(mat_f(s, m, 0));
    if (kind == 0) return;
    Svd3 d = svd3(F);
    if (kind == 1)  // snow: singular values kept in [1 - theta_c, 1 + theta_s], the rest goes to J_p
    {
        float3 c = clamp(d.s, float3(1.0 - mat_f(s, m, 8)), float3(1.0 + mat_f(s, m, 9)));
        pl.x *= (d.s.x * d.s.y * d.s.z) / (c.x * c.y * c.z);
        F = usv(d.U, c, d.V);
        return;
    }
    if (kind == 4)
    {
        float3 e = cc_return(s, m, log(max(abs(d.s), float3(1.0e-4))), pl, dt);
        F = usv(d.U, exp(e), d.V);
        return;
    }
    float mu = mat_f(s, m, 1), lam = mat_f(s, m, 2);
    if (kind == 2)  // sand: Drucker-Prager cone in log-strain space
    {
        float3 e = log(max(abs(d.s), float3(1.0e-4)));
        float tr = e.x + e.y + e.z + pl.x;
        float3 eh = e - (e.x + e.y + e.z) / 3.0;
        float en = length(eh) + 1.0e-20;
        float3 h;
        if (tr >= 0.0)  // pulled apart: no stress, and the extra volume is remembered (volume correction)
        {
            h = float3(0.0);
            pl.x = tr;
        }
        else
        {
            pl.x = 0.0;
            float alpha = mat_f(s, m, 8);
            float dg = en + (3.0 * lam + 2.0 * mu) / (2.0 * mu) * tr * alpha;
            h = dg > 0.0 ? e - dg / en * eh : e;
        }
        F = usv(d.U, exp(h), d.V);
        return;
    }
    // mud: viscoplastic flow of the deviatoric part of b = F F^T, volume elastic
    float J = d.s.x * d.s.y * d.s.z;
    float3 be = d.s * d.s * pow(max(abs(J), 1.0e-6), -2.0 / 3.0);
    float ie = (be.x + be.y + be.z) / 3.0;
    float3 sd = mu * (be - ie);
    float sn = length(sd);
    float k = 1.41421356 * mat_f(s, m, 9);  // von Mises norm of a shear stress tau_y
    if (sn <= k) return;
    float x = hb_return(sn, k, 2.0 * mu * ie * dt, max(mat_f(s, m, 10), 1.0e-6), mat_f(s, m, 11));
    float3 bn = max(sd * (x / sn) / mu + ie, float3(1.0e-6));
    float3 sv = sqrt(bn);
    sv *= pow(max(abs(J), 1.0e-6) / (sv.x * sv.y * sv.z), 1.0 / 3.0);
    if (d.s.z < 0.0) sv.z = -sv.z;
    F = usv(d.U, sv, d.V);
}

// --- the substep ---------------------------------------------------------------------------------------------------

[shader("compute")][numthreads(64, 1, 1)]
void mpm_reset(uint3 t: SV_DispatchThreadID)
{
    MpmSim s = *pc.s;
    int i = int(t.x);
    if (i == 0) s.counts[C_ACTIVE] = 0u;
    if (i < int(s.counts[C_PREV]))
    {
        int ti = table_index(s, unpack_block(s.blocks[i]));
        if (ti >= 0) s.table[ti] = NONE;
    }
}

void claim(MpmSim s, int3 b)
{
    int ti = table_index(s, b);
    if (ti < 0) return;
    if (s.table[ti] != NONE) return;  // already claimed (cheap read first)
    uint old;
    InterlockedCompareExchange(s.table[ti], NONE, CLAIM, old);
    if (old != NONE) return;
    uint slot;
    InterlockedAdd(s.counts[C_ACTIVE], 1u, slot);
    if (int(slot) >= s.cap)
    {
        s.counts[C_OVERFLOW] = 1u;  // the table keeps CLAIM: the host grows the pool and redoes the frame
        return;
    }
    s.blocks[slot] = pack_block(b);
    for (int k = 0; k < 256; k++) s.acc[int(slot) * 256 + k] = 0;
    s.table[ti] = slot;
}

int3 base_node(MpmSim s, float3 x) { return int3(floor((x - origin(s)) * s.inv_dx - 0.5)); }

[shader("compute")][numthreads(64, 1, 1)]
void mpm_mark(uint3 t: SV_DispatchThreadID)
{
    MpmSim s = *pc.s;
    int i = int(t.x) + pc.off;
    if (i >= s.n) return;
    int3 base = base_node(s, ld3(s.x, i));
    int3 b0 = base >> 2, b1 = (base + 2) >> 2;
    for (int z = b0.z; z <= b1.z; z++)
        for (int y = b0.y; y <= b1.y; y++)
            for (int x = b0.x; x <= b1.x; x++)
                claim(s, int3(x, y, z));
}

[shader("compute")][numthreads(1, 1, 1)]
void mpm_args(uint3 t: SV_DispatchThreadID)
{
    MpmSim s = *pc.s;
    uint c = min(s.counts[C_ACTIVE], uint(s.cap));
    s.counts[C_PREV] = c;
    s.counts[C_GRID] = c; s.counts[C_GRID + 1] = 1u; s.counts[C_GRID + 2] = 1u;
    s.counts[C_RESET] = max(1u, (c + 63u) / 64u); s.counts[C_RESET + 1] = 1u; s.counts[C_RESET + 2] = 1u;
}

// slot of node (base + o): -1 where its block is not active
int node_slot(MpmSim s, int3 node)
{
    int ti = table_index(s, node >> 2);
    if (ti < 0) return -1;
    uint slot = s.table[ti];
    if (slot >= uint(s.cap)) return -1;
    int3 l = node & 3;
    return int(slot) * 64 + l.x + 4 * l.y + 16 * l.z;
}

[shader("compute")][numthreads(64, 1, 1)]
void mpm_p2g(uint3 t: SV_DispatchThreadID)
{
    MpmSim s = *pc.s;
    int i = int(t.x) + pc.off;
    if (i >= s.n) return;
    float dt = pc.dt;
    uint m = s.mat[i];
    float mass = mat_f(s, m, 3), vol = mat_f(s, m, 4);
    float3 x = ld3(s.x, i), v = ld3(s.v, i);
    float3x3 F = ld9(s.F, i), C = ld9(s.C, i);
    float2 pl = float2(s.plast[2 * i], s.plast[2 * i + 1]);
    float3x3 tau = kirchhoff(s, m, F, pl);
    float3x3 affine = (-dt * vol * 4.0 * s.inv_dx * s.inv_dx) * tau + mass * C;
    float3 g = (x - origin(s)) * s.inv_dx;
    int3 base = int3(floor(g - 0.5));
    float3 fx = g - float3(base);
    float3 w0, w1, w2;
    weights(fx, w0, w1, w2);
    float3 mv = mass * v;
    for (int c = 0; c < 27; c++)
    {
        int3 o = int3(c % 3, (c / 3) % 3, c / 9);
        int ni = node_slot(s, base + o);
        if (ni >= 0)
        {
            float w = wsel(w0, w1, w2, o.x, 0) * wsel(w0, w1, w2, o.y, 1) * wsel(w0, w1, w2, o.z, 2);
            float3 dpos = (float3(o) - fx) * s.dx;
            float3 p = w * (mv + mul(affine, dpos));
            Atomic<int64_t>* a = (Atomic<int64_t>*)(s.acc + 4 * ni);
            atomic_add_fixed(a, w * mass, s.mscale);
            atomic_add_fixed(a + 1, p.x, s.mscale);
            atomic_add_fixed(a + 2, p.y, s.mscale);
            atomic_add_fixed(a + 3, p.z, s.mscale);
        }
    }
}

// a velocity against a moving surface with normal n (outward) and Coulomb friction mu (mu < 0: sticky)
float3 collide(float3 v, float3 vc, float3 n, float mu)
{
    float3 vr = v - vc;
    float vn = dot(vr, n);
    if (vn >= 0.0) return v;
    float3 vt = vr - vn * n;
    float lt = length(vt);
    if (mu < 0.0 || lt <= -mu * vn) vt = float3(0.0);
    else vt *= 1.0 + mu * vn / lt;
    return vt + vc;
}

// signed distance and outward normal (collider frame) of box k at local point p
float4 box_sdf(MpmSim s, int k, float3 p)
{
    int o = k * BOX;
    int np = int(s.boxes[o + 18]);
    if (np > 0)
    {
        int first = int(s.boxes[o + 17]);
        float best = -1.0e30;
        float3 n = float3(0, 0, 1);
        for (int j = 0; j < np; j++)
        {
            float4 pl = float4(s.planes[4 * (first + j)], s.planes[4 * (first + j) + 1], s.planes[4 * (first + j) + 2],
                               s.planes[4 * (first + j) + 3]);
            float d = dot(pl.xyz, p) - pl.w;
            if (d > best) { best = d; n = pl.xyz; }
        }
        return float4(best, n);
    }
    float3 h = float3(s.boxes[o + 7], s.boxes[o + 8], s.boxes[o + 9]);
    float3 q = abs(p) - h;
    float outside = length(max(q, float3(0.0)));
    float inside = min(max(q.x, max(q.y, q.z)), 0.0);
    float3 n;
    if (outside > 0.0) n = sign(p) * max(q, float3(0.0)) / outside;
    else if (q.x >= q.y && q.x >= q.z) n = float3(sign(p.x), 0, 0);
    else if (q.y >= q.z) n = float3(0, sign(p.y), 0);
    else n = float3(0, 0, sign(p.z));
    return float4(outside + inside, n);
}

[shader("compute")][numthreads(64, 1, 1)]
void mpm_grid(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    MpmSim s = *pc.s;
    int bi = int(gid.x);
    int li = int(lt.x);
    int ni = bi * 64 + li;
    float dt = pc.dt;
    int64_t a0 = s.acc[4 * ni];
    if (a0 <= 0)
    {
        s.gv[4 * ni] = 0.0; s.gv[4 * ni + 1] = 0.0; s.gv[4 * ni + 2] = 0.0; s.gv[4 * ni + 3] = 0.0;
        return;
    }
    double dm = double(a0);
    float3 v = float3(float(double(s.acc[4 * ni + 1]) / dm), float(double(s.acc[4 * ni + 2]) / dm),
                      float(double(s.acc[4 * ni + 3]) / dm));
    float m = float(dm / double(s.mscale));
    v += dt * float3(s.gx, s.gy, s.gz);
    int3 node = unpack_block(s.blocks[bi]) * 4 + int3(li & 3, (li >> 2) & 3, li >> 4);
    float3 p = origin(s) + float3(node) * s.dx;
    // the domain's sides: nothing leaves through them
    int3 nn = int3(s.nbx, s.nby, s.nbz) * 4;
    for (int ax = 0; ax < 3; ax++)
    {
        float3 e = float3(0.0);
        e[ax] = 1.0;
        if (node[ax] < 3) v = collide(v, float3(0.0), e, s.wall_mu);
        if (node[ax] >= (ax == 0 ? s.wx : ax == 1 ? s.wy : s.wz)) v = collide(v, float3(0.0), -e, s.wall_mu);
    }
    if (s.has_ground > 0.5 && p.z < s.ground_z + 0.5 * s.dx) v = collide(v, float3(0.0), float3(0, 0, 1), s.ground_mu);
    // boxes (rigid bodies, animated boxes, tank walls): the node's lost momentum goes to the body
    if (s.n_box > 0)
    {
        BvhQuery q = bvh_query_aabb(*s.box_bvh, p, p);
        int k;
        while (q.next(k))
        {
            int o = k * BOX;
            float3 c = float3(s.boxes[o], s.boxes[o + 1], s.boxes[o + 2]);
            float4 qr = float4(s.boxes[o + 3], s.boxes[o + 4], s.boxes[o + 5], s.boxes[o + 6]);
            float4 sd = box_sdf(s, k, quat_inv_rot(qr, p - c));
            if (sd.x < 0.0)
            {
                float3 r = p - c;
                float3 vc = float3(s.boxes[o + 10], s.boxes[o + 11], s.boxes[o + 12])
                            + cross(float3(s.boxes[o + 13], s.boxes[o + 14], s.boxes[o + 15]), r);
                float3 v1 = collide(v, vc, quat_rot(qr, sd.yzw), s.boxes[o + 16]);
                float3 imp = m * (v - v1);
                v = v1;
                if (s.boxes[o + 19] > 0.5)  // a body that feels it
                {
                    float3 ang = cross(r, imp);
                    Atomic<int64_t>* a = (Atomic<int64_t>*)(s.box_imp + 6 * k);
                    atomic_add_fixed(a, imp.x, s.iscale);
                    atomic_add_fixed(a + 1, imp.y, s.iscale);
                    atomic_add_fixed(a + 2, imp.z, s.iscale);
                    atomic_add_fixed(a + 3, ang.x, s.iscale);
                    atomic_add_fixed(a + 4, ang.y, s.iscale);
                    atomic_add_fixed(a + 5, ang.z, s.iscale);
                }
            }
        }
    }
    // field parts (bricks), one way: PART floats = position 3, rotation 4 (x, y, z, w), velocity 3, angular
    // velocity 3, store, contact skin, friction, the part's box in its frame (lo 3, hi 3), 2 spare
    for (int j = 0; j < s.n_parts; j++)
    {
        int o = j * PART;
        float3 c = float3(s.parts[o], s.parts[o + 1], s.parts[o + 2]);
        float4 qr = float4(s.parts[o + 3], s.parts[o + 4], s.parts[o + 5], s.parts[o + 6]);
        float3 lp = quat_inv_rot(qr, p - c);
        float3 lo = float3(s.parts[o + 16], s.parts[o + 17], s.parts[o + 18]);
        float3 hi = float3(s.parts[o + 19], s.parts[o + 20], s.parts[o + 21]);
        if (all(lp >= lo) && all(lp <= hi))
        {
            float4 dg = brick_query(*s.bricks, int(s.parts[o + 13]), lp);
            if (dg.x < s.parts[o + 14] && dot(dg.yzw, dg.yzw) > 1.0e-12)
            {
                float3 vc = float3(s.parts[o + 7], s.parts[o + 8], s.parts[o + 9])
                            + cross(float3(s.parts[o + 10], s.parts[o + 11], s.parts[o + 12]), p - c);
                v = collide(v, vc, quat_rot(qr, normalize(dg.yzw)), s.parts[o + 15]);
            }
        }
    }
    // meshes: characters' skin (one way), then cloth (its vertices from feel_from on take the impulses)
    if (s.has_mesh > 0)
    {
        MeshPointHit h = mesh_query_point_sign_normal(*s.mesh, p, 2.0 * s.dx + s.mesh_thick);
        if (h.hit)
        {
            Mesh me = *s.mesh;
            int i0 = me.indices[3 * h.face], i1 = me.indices[3 * h.face + 1], i2 = me.indices[3 * h.face + 2];
            float w2 = 1.0 - h.u - h.v;
            float3 cp = h.u * ld3(me.points, i0) + h.v * ld3(me.points, i1) + w2 * ld3(me.points, i2);
            float3 d = p - cp;
            float dl = length(d);
            float dist = dl * h.sign;
            if (dist < s.tri_thick[h.face])
            {
                float3 nrm = dl > 1.0e-9 ? d / dl * h.sign : float3(0, 0, 1);
                float3 vc = h.u * ld3(s.mesh_vel, i0) + h.v * ld3(s.mesh_vel, i1) + w2 * ld3(s.mesh_vel, i2);
                float3 v1 = collide(v, vc, nrm, s.mesh_mu);
                float3 imp = m * (v - v1);
                v = v1;
                if (i0 >= s.feel_from && dot(imp, imp) > 0.0)
                {
                    int ids[3] = { i0, i1, i2 };
                    float ws[3] = { h.u, h.v, w2 };
                    for (int c = 0; c < 3; c++)
                    {
                        Atomic<int64_t>* a = (Atomic<int64_t>*)(s.mesh_imp + 3 * ids[c]);
                        atomic_add_fixed(a, ws[c] * imp.x, s.iscale);
                        atomic_add_fixed(a + 1, ws[c] * imp.y, s.iscale);
                        atomic_add_fixed(a + 2, ws[c] * imp.z, s.iscale);
                    }
                }
            }
        }
    }
    s.gv[4 * ni] = v.x; s.gv[4 * ni + 1] = v.y; s.gv[4 * ni + 2] = v.z; s.gv[4 * ni + 3] = m;
}

[shader("compute")][numthreads(64, 1, 1)]
void mpm_g2p(uint3 t: SV_DispatchThreadID)
{
    MpmSim s = *pc.s;
    int i = int(t.x) + pc.off;
    if (i >= s.n) return;
    float dt = pc.dt;
    float3 x = ld3(s.x, i);
    float3 g = (x - origin(s)) * s.inv_dx;
    int3 base = int3(floor(g - 0.5));
    float3 fx = g - float3(base);
    float3 w0, w1, w2;
    weights(fx, w0, w1, w2);
    float3 v = float3(0.0);
    float3x3 B = float3x3(0, 0, 0, 0, 0, 0, 0, 0, 0);
    for (int c = 0; c < 27; c++)
    {
        int3 o = int3(c % 3, (c / 3) % 3, c / 9);
        int ni = node_slot(s, base + o);
        if (ni >= 0)
        {
            float w = wsel(w0, w1, w2, o.x, 0) * wsel(w0, w1, w2, o.y, 1) * wsel(w0, w1, w2, o.z, 2);
            float3 gv = float3(s.gv[4 * ni], s.gv[4 * ni + 1], s.gv[4 * ni + 2]);
            float3 dpos = (float3(o) - fx) * s.dx;
            v += w * gv;
            B += w * float3x3(gv.x * dpos, gv.y * dpos, gv.z * dpos);  // outer(gv, dpos)
        }
    }
    float3x3 C = (4.0 * s.inv_dx * s.inv_dx) * B;
    x += dt * v;
    // never past the grid's last nodes (the domain's sides stop material well before)
    float3 lo = origin(s) + 1.0 * s.dx, hi = origin(s) + (float3(s.nbx, s.nby, s.nbz) * 4.0 - 2.0) * s.dx;
    for (int ax = 0; ax < 3; ax++)
    {
        if (x[ax] < lo[ax]) { x[ax] = lo[ax]; v[ax] = max(v[ax], 0.0); }
        if (x[ax] > hi[ax]) { x[ax] = hi[ax]; v[ax] = min(v[ax], 0.0); }
    }
    uint m = s.mat[i];
    float3x3 F = ld9(s.F, i);
    F = mul(float3x3(1, 0, 0, 0, 1, 0, 0, 0, 1) + dt * C, F);
    float2 pl = float2(s.plast[2 * i], s.plast[2 * i + 1]);
    plasticity(s, m, F, pl, dt);
    st3(s.x, i, x);
    st3(s.v, i, v);
    st9(s.C, i, C);
    st9(s.F, i, F);
    s.plast[2 * i] = pl.x;
    s.plast[2 * i + 1] = pl.y;
    atomic_max_f((Atomic<uint>*)(s.counts + C_SPEED), length(v));
    int kind = int(mat_f(s, m, 0));
    if (kind == 1)
        atomic_max_f((Atomic<uint>*)(s.counts + C_STIFF),
                     clamp(exp(mat_f(s, m, 10) * (1.0 - pl.x)), mat_f(s, m, 12), mat_f(s, m, 11)));
    else if (kind == 4)
        atomic_max_f((Atomic<uint>*)(s.counts + C_STIFF), cc_stiff(s, m, pl.x));
}

// --- once per call: a copy of the particles (a call that overflows the block pool is redone from it), the
// reaction impulses and the overflow flag zeroed

static const int SAVED = 26;  // floats per particle in the copy: x 3, v 3, C 9, F 9, plastic state 2

[shader("compute")][numthreads(64, 1, 1)]
void mpm_save(uint3 t: SV_DispatchThreadID)
{
    MpmSim s = *pc.s;
    int i = int(t.x) + pc.off;
    if (i < 6 * s.n_box) s.box_imp[i] = 0;
    if (s.has_mesh > 0 && i >= s.feel_from && i < s.n_verts) { s.mesh_imp[3 * i] = 0; s.mesh_imp[3 * i + 1] = 0; s.mesh_imp[3 * i + 2] = 0; }
    if (i == 0) { s.counts[C_OVERFLOW] = 0u; s.counts[C_SPEED] = 0u; s.counts[C_STIFF] = 0u; }
    if (i >= s.n) return;
    float* b = s.saved + SAVED * i;
    for (int k = 0; k < 3; k++) { b[k] = s.x[3 * i + k]; b[3 + k] = s.v[3 * i + k]; }
    for (int k = 0; k < 9; k++) { b[6 + k] = s.C[9 * i + k]; b[15 + k] = s.F[9 * i + k]; }
    b[24] = s.plast[2 * i]; b[25] = s.plast[2 * i + 1];
}

[shader("compute")][numthreads(64, 1, 1)]
void mpm_load(uint3 t: SV_DispatchThreadID)
{
    MpmSim s = *pc.s;
    int i = int(t.x) + pc.off;
    if (i >= s.n) return;
    float* b = s.saved + SAVED * i;
    for (int k = 0; k < 3; k++) { s.x[3 * i + k] = b[k]; s.v[3 * i + k] = b[3 + k]; }
    for (int k = 0; k < 9; k++) { s.C[9 * i + k] = b[6 + k]; s.F[9 * i + k] = b[15 + k]; }
    s.plast[2 * i] = b[24]; s.plast[2 * i + 1] = b[25];
}

// the dense block table back to empty (at build, and after an overflow left claims in it)
[shader("compute")][numthreads(64, 1, 1)]
void mpm_clear_table(uint3 t: SV_DispatchThreadID)
{
    MpmSim s = *pc.s;
    int i = int(t.x) + pc.off;
    if (i < s.nbx * s.nby * s.nbz) s.table[i] = NONE;
    if (i == 0)
    {
        s.counts[C_PREV] = 0u;
        s.counts[C_RESET] = 1u; s.counts[C_RESET + 1] = 1u; s.counts[C_RESET + 2] = 1u;
    }
}

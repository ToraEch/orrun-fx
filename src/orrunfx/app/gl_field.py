# SPDX-License-Identifier: GPL-3.0-or-later
"""The field view: every field object drawn from its brick store on the GPU, never from a mesh.

A field node's result is baked into a U1 brick store (``orrunfx.unified.bricks``: 8^3 bricks of 8-bit distances,
coarser levels above, sharp-edge planes in level-0 cells) and the store is packed into three textures:

- ``atlas``: every brick of every level as a 9 x 9 x 9 slot of 8-bit distances, the 9th corner on each axis taken
  from the neighbour brick or the coarser level (``BrickStore.apron``), so the hardware's trilinear filter reads a
  cell exactly as the store's CPU read does;
- ``index``: per level, the box of brick coords it spans, each texel the brick's slot or -1 (levels stacked in z);
- ``edges``: per level-0 slot its range of sharp-edge records, and the records (2 or 3 planes, max or min), which
  replace trilinear inside those cells as the store's own read does.

One fragment shader marches every pixel of the store's box: the finest level that has a brick at the point gives
the distance (coarser levels read the band's clamped distance, a safe step), a crossing is found by its sign change
and bisected, the normal comes from a four-sample tetrahedron, and the true depth is written, so the traced surface
sits in the same depth buffer as every mesh, grid line and handle. The same march draws Solid (and Heatmap, Color,
Debug), Wire (brick-grid lines, sharp creases and outlines on every layer the ray crosses), X-ray (every layer, see
through) and Lit (the film's lights, sky and shadow map, and the shadow map itself). Picking marches the same
bricks on the CPU. The mesher (``fields.mesh``) runs only for export (Field to Mesh, Blender, USD).

A first quick bake (``QUICK_CELLS`` across, no edge planes, ~0.1 s) is shown at once and while a handle drags; the
full bake (``VIEW_CELLS`` across with sharp edges) replaces it when it lands (docs/FIELD_MODELING.md "Field view").
"""

from __future__ import annotations

import numpy as np

QUICK_CELLS = 96  # (field_nodes.PREVIEW_RESOLUTION) cells across the longest side: the first bake after an edit and every handle-drag frame
VIEW_CELLS = 256  # the full bake, with sharp-edge planes
STEPS = 256  # march steps per ray
LAYERS = 4  # surfaces Wire and X-ray show along one ray
MAX_LEVELS = 8
MAX_INDEX = 1 << 25  # texels of the level index (4 bytes each)
MAX_SLOTS = 1 << 21  # bricks in one atlas (729 bytes each)
MAX_EDGE_TEX = 4096  # width of the edge textures
GRID_LINES = 16  # Wire's brick-grid lines across the object
TEXTURE_SETS = 6  # stores whose textures stay on the GPU at once (the displayed field, templates, the last bakes)


# ---------------------------------------------------------------- baking and packing (CPU)

def bake(field, cells: int, edges: bool):
    """The field as a brick store, ``cells`` level-0 cells along its longest side; sharp-edge planes with
    ``edges``. Made once per field and size, shared with the Spreadsheet's view (field_nodes.view_bricks)."""
    from ..core.field_nodes import view_bricks

    return view_bricks(field, cells, edges)


def _slot_grid(n: int) -> tuple[int, int, int]:
    a = max(1, int(np.ceil(n ** (1.0 / 3.0) - 1e-9)))
    return a, a, max(1, int(np.ceil(n / (a * a))))


def pack(store) -> dict:
    """The textures and uniforms the shader reads (see the module docstring). Raises TooBig when the store is too
    big to trace (the caller bakes coarser), NoSurface when it has no level-0 bricks."""
    from ..unified.bricks import BRICK, CREASE_SLACK, EDGE_PLANES, EDGE_RANGE, crease_through, oct_decode

    L = store.levels[:MAX_LEVELS]
    if not L or not len(L[0]):
        raise NoSurface("the field has no surface")
    n = [len(lv) for lv in L]
    total = int(sum(n))
    if total > MAX_SLOTS:
        raise TooBig(f"{total} bricks is more than the view traces ({MAX_SLOTS})")
    los, dims, zoff, z = [], [], [], 0
    for lv in L:
        c = lv.coord.astype(np.int64)
        lo, hi = c.min(0), c.max(0)
        los.append(lo)
        dims.append(hi - lo + 1)
        zoff.append(z)
        z += int(dims[-1][2])
    dims_a = np.asarray(dims)
    ix, iy = int(dims_a[:, 0].max()), int(dims_a[:, 1].max())
    if ix * iy * z > MAX_INDEX:
        raise TooBig("the field's bricks spread over too big a box to index")
    index = np.full((z, iy, ix), -1, np.int32)  # z, y, x (texture order)
    a = _slot_grid(total)
    atlas = np.zeros((a[2] * 9, a[1] * 9, a[0] * 9), np.uint8)
    slot = 0
    for li, lv in enumerate(L):
        c = lv.coord.astype(np.int64) - los[li]
        s = np.arange(slot, slot + len(lv))
        index[c[:, 2] + zoff[li], c[:, 1], c[:, 0]] = s
        apron = store.apron(li)  # (n, 9, 9, 9) [z, y, x]
        sx, sy, sz = s % a[0], (s // a[0]) % a[1], s // (a[0] * a[1])
        k = np.arange(9)
        atlas[(sz * 9)[:, None, None, None] + k[None, :, None, None],
              (sy * 9)[:, None, None, None] + k[None, None, :, None],
              (sx * 9)[:, None, None, None] + k[None, None, None, :]] = apron
        slot += len(lv)
    # sharp edges (level 0): per slot (first record, count); records as 4 RGBA texels (3 planes + header)
    L0 = L[0]
    ec = np.asarray(L0.edge_cell, np.int64)
    ranges = np.zeros((n[0], 2), np.int32)
    recs = np.zeros((0, 4, 4), np.float32)
    if len(ec):
        row = ec // (BRICK ** 3)
        first = np.searchsorted(row, np.arange(n[0]))
        last = np.searchsorted(row, np.arange(n[0]), side="right")
        ranges[:, 0], ranges[:, 1] = first, last - first
        pl = np.asarray(L0.edge_planes)
        recs = np.zeros((len(ec), 4, 4), np.float32)
        for k in range(EDGE_PLANES):
            recs[:, k, :3] = oct_decode(pl[:, 1 + 3 * k:3 + 3 * k])
            recs[:, k, 3] = (pl[:, 3 + 3 * k].astype(np.float32) - 128) / 127 * np.float32(EDGE_RANGE * store.cell)
        recs[:, 3, 0] = ec % (BRICK ** 3)  # the cell in its brick (z*64 + y*8 + x)
        recs[:, 3, 1] = pl[:, 0] & 3  # planes used
        recs[:, 3, 2] = (pl[:, 0] >> 2) & 1  # 1: min (concave), 0: max (convex)
        recs[:, 3, 3] = crease_through(pl, CREASE_SLACK)  # 0: a face cell beside a crease (no line for Wire)
    rest = None  # MPM: level-0 rest offsets (orrunfx.mpm.surface.REST_CHANNEL), 4^3 texels per slot
    ch = store.voxel_channels.get("rest_offset")
    if ch is not None and ch.side == 4 and "rest_offset" in L0.voxels:
        v = ch.decode(np.asarray(L0.voxels["rest_offset"])).reshape(n[0], 4, 4, 4, 3)  # [brick, z, y, x]
        rest = np.zeros((a[2] * 4, a[1] * 4, a[0] * 4, 4), np.float32)
        s0 = np.arange(n[0])
        sx, sy, sz = s0 % a[0], (s0 // a[0]) % a[1], s0 // (a[0] * a[1])
        k4 = np.arange(4)
        rest[(sz * 4)[:, None, None, None] + k4[None, :, None, None],
             (sy * 4)[:, None, None, None] + k4[None, None, :, None],
             (sx * 4)[:, None, None, None] + k4[None, None, None, :], :3] = v
    return {"index": index, "atlas": atlas, "slots": a, "rest": rest, "lo": [tuple(int(v) for v in x) for x in los],
            "dims": [tuple(int(v) for v in x) for x in dims], "zoff": zoff, "levels": len(L),
            "origin": tuple(float(v) for v in store.origin), "cell": float(store.cell), "band": float(store.band),
            "lip": float(max(store.lipschitz, 1.0)), "ranges": _rows(ranges.astype(np.float32), 2),
            "records": _rows(recs.reshape(-1, 4), 4), "edges": int(len(ec))}


def _rows(a: np.ndarray, width: int) -> np.ndarray:
    """A (m, width) array as a 2D texture of MAX_EDGE_TEX texels per row: (rows, MAX_EDGE_TEX, width)."""
    m = max(1, len(a))
    rows = -(-m // MAX_EDGE_TEX)
    out = np.zeros((rows * MAX_EDGE_TEX, width), np.float32)
    out[:len(a)] = a
    return out.reshape(rows, MAX_EDGE_TEX, width)


def read_packed(packed: dict, p: np.ndarray) -> np.ndarray:
    """The shader's ``sdf`` on the CPU, from the packed textures alone (the tests' check that the upload reads like
    the store): finest level with a brick, trilinear in its 9^3 slot, level-0 sharp-edge cells from their planes."""
    p = np.asarray(p, np.float64).reshape(-1, 3)
    out = np.full(len(p), packed["band"] * packed["cell"] * (1 << (packed["levels"] - 1)))
    done = np.zeros(len(p), bool)
    atlas = packed["atlas"].astype(np.float64) / 255.0
    a = packed["slots"]
    recs = packed["records"].reshape(-1, 4)
    rng = packed["ranges"].reshape(-1, 2)
    for li in range(packed["levels"]):
        c = packed["cell"] * (1 << li)
        g = (p - np.asarray(packed["origin"])) / c
        lo, dims = np.asarray(packed["lo"][li]), np.asarray(packed["dims"][li])
        if li == packed["levels"] - 1:
            g = np.clip(g, lo * 8, (lo + dims) * 8 - 1e-3)
        b = np.floor(g / 8).astype(np.int64)
        ib = b - lo
        inside = (ib >= 0).all(1) & (ib < dims).all(1) & ~done
        idx = np.nonzero(inside)[0]
        if not len(idx):
            continue
        slot = packed["index"][ib[idx, 2] + packed["zoff"][li], ib[idx, 1], ib[idx, 0]]
        idx, slot = idx[slot >= 0], slot[slot >= 0]
        loc = np.clip(g[idx] - b[idx] * 8, 0, 8)
        s = np.stack([slot % a[0], (slot // a[0]) % a[1], slot // (a[0] * a[1])], 1) * 9
        i0 = np.minimum(np.floor(loc).astype(np.int64), 7)
        f = loc - i0
        acc = np.zeros(len(idx))
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    w = ((f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1])
                         * (f[:, 2] if dz else 1 - f[:, 2]))
                    acc += w * atlas[s[:, 2] + i0[:, 2] + dz, s[:, 1] + i0[:, 1] + dy, s[:, 0] + i0[:, 0] + dx]
        d = (acc * 2 - 1) * packed["band"] * c
        if li == 0 and packed["edges"]:
            want = i0[:, 2] * 64 + i0[:, 1] * 8 + i0[:, 0]
            for k in range(len(idx)):
                first, n = int(rng[slot[k], 0]), int(rng[slot[k], 1])
                hit = [j for j in range(first, first + n) if int(recs[4 * j + 3, 0]) == want[k]]
                if not hit:
                    continue
                j = hit[0]
                cnt, use_min = int(recs[4 * j + 3, 1]), recs[4 * j + 3, 2] > 0.5
                rel = p[idx[k]] - (np.asarray(packed["origin"]) + (b[idx[k]] * 8 + i0[k] + 0.5) * c)
                dk = [float(recs[4 * j + q, :3] @ rel - recs[4 * j + q, 3]) for q in range(cnt)]
                d[k] = min(dk) if use_min else max(dk)
        out[idx] = d
        done[idx] = True
    return out


class LiveField:
    """What the viewport traces for a field node: the brick store, its packed textures and bounds, and the field
    itself (shape names for picking, the modeling tools' exact reads)."""

    __slots__ = ("field", "fine", "hi", "lip", "lo", "node", "packed", "store")

    def __init__(self, node: str, field, store, packed: dict, fine: bool):
        self.node, self.field, self.store, self.packed, self.fine = node, field, store, packed, fine
        self.lip = packed["lip"]
        lo, hi = store.bounds()
        pad = 2.0 * store.cell
        self.lo = tuple(float(v) for v in np.asarray(lo) - pad)
        self.hi = tuple(float(v) for v in np.asarray(hi) + pad)


class TooBig(ValueError):
    """The store has more bricks, or spreads over a bigger box, than one trace holds (bake coarser)."""


class NoSurface(ValueError):
    """The field has no surface to draw (everything cut away, or an empty recipe)."""


def live_field(node: str, field, fine: bool = True) -> LiveField | None:
    """A LiveField for a FieldModel: the full bake with ``fine``, else the quick one. A store too big to trace
    bakes coarser until it fits. None for no field, or one with no surface (nothing to draw)."""
    if field is None:
        return None
    cells = VIEW_CELLS if fine else QUICK_CELLS
    while True:
        store = bake(field, cells, fine)
        try:
            packed = field.cached(("bricks_gl", int(cells), bool(fine)), lambda s=store: pack(s))
        except NoSurface:
            return None
        except TooBig:
            if cells <= 16:
                raise
            cells //= 2
            continue
        live = LiveField(node, field, store, packed, fine)
        if fine:
            field.cached(("live_fine",), lambda: live)
        return live


def shown_live(field, node: str) -> LiveField | None:
    """The full bake of ``field`` if one was made already (a refresh keeps it instead of the quick one), for
    ``node``: two nodes can yield the same field object, and the bake names the node a modeling drag edits."""
    live = getattr(field, "_cache", {}).get(("live_fine",))
    if live is None or live.node == node:
        return live
    return LiveField(node, live.field, live.store, live.packed, live.fine)


def ray_hit(live: LiveField, o, d) -> float | None:
    """Distance along the unit ray (o, d) to where it first crosses the traced bricks (the CPU twin of the
    shader's march: samples every half cell, then bisects the first sign change), or None."""
    o = np.asarray(o, np.float64)
    d = np.asarray(d, np.float64)
    lo, hi = np.asarray(live.lo), np.asarray(live.hi)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / np.where(d == 0, 1e-300, d)
    a, b = (lo - o) * inv, (hi - o) * inv
    tn, tf = max(np.minimum(a, b).max(), 0.0), np.maximum(a, b).min()
    if tf <= tn:
        return None
    step = 0.5 * live.store.cell
    ts = np.arange(tn, tf + step, step)
    for s in range(0, len(ts), 4096):
        t = ts[max(s - 1, 0):s + 4096]
        f = live.store.distance(o + t[:, None] * d)
        if f[0] < 0 and s == 0:
            return float(t[0])  # starts inside
        cross = np.nonzero((f[:-1] >= 0) & (f[1:] < 0))[0]
        if len(cross):
            ta, tb = t[cross[0]], t[cross[0] + 1]
            for _ in range(40):
                m = 0.5 * (ta + tb)
                if live.store.distance((o + m * d)[None])[0] >= 0:
                    ta = m
                else:
                    tb = m
            return float(0.5 * (ta + tb))
    return None


def pick(live: LiveField, o, d, scene_hit: float | None = None) -> tuple[str | None, float | None]:
    """The field node that made the surface where the ray first meets the traced bricks, and the distance;
    (None, None) on a miss or when a scene object (``scene_hit``) is nearer."""
    o = np.asarray(o, np.float64)
    d = np.asarray(d, np.float64)
    d = d / np.linalg.norm(d)
    dist = ray_hit(live, o, d)
    if dist is None:
        return None, None
    if scene_hit is not None and scene_hit < dist:
        return None, None
    r = live.field.recipe()
    _, owner = r.evaluate((o + dist * d)[None])
    ids = r.shape_ids()
    i = int(owner[0])
    return (ids[i] if 0 <= i < len(ids) else None), dist


def surface_point(live: LiveField, o, d) -> np.ndarray | None:
    """Where the ray meets the traced bricks (a skin to groom on, a face to draw on), or None."""
    o = np.asarray(o, np.float64)
    d = np.asarray(d, np.float64)
    d = d / np.linalg.norm(d)
    t = ray_hit(live, o, d)
    return None if t is None else o + t * d


# ---------------------------------------------------------------- the shader

VS = """#version 330 core
layout(location = 0) in vec3 pos;
uniform mat4 viewProj; uniform vec3 lo; uniform vec3 hi;
out vec3 wpos;
void main() {
    wpos = mix(lo, hi, pos * 0.5 + 0.5);  // the unit cube [-1, 1] stretched over the bricks' box
    gl_Position = viewProj * vec4(wpos, 1.0);
}"""

FS_HEAD = """#version 330 core
in vec3 wpos; layout(location = 0) out vec4 color; layout(location = 1) out vec4 gnormal;
uniform isampler3D brickIndex; uniform sampler3D atlas; uniform sampler2D edgeRanges; uniform sampler2D edgeRecs;
uniform int nlev; uniform ivec3 levLo[MAX_LEVELS]; uniform ivec3 levDim[MAX_LEVELS]; uniform int levZ[MAX_LEVELS];
uniform ivec3 slots; uniform vec3 origin; uniform float cell0; uniform float band; uniform int hasEdges;
uniform float lip; uniform float pixel; uniform int mode;  // 0 solid, 1 wire, 2 x-ray, 3 lit, 4 shadow depth
uniform mat4 viewProj; uniform vec3 eye; uniform vec3 light; uniform vec3 base; uniform vec3 lo; uniform vec3 hi;
uniform vec3 lineCol; uniform float alpha; uniform float edgeAlpha; uniform int ortho; uniform vec3 orthoDir;
uniform float gridStep;
"""

FS_BODY = """
const int ES = 4096;
vec4 rec(int i, int k) { int j = 4 * i + k; return texelFetch(edgeRecs, ivec2(j % ES, j / ES), 0); }

// distance from the sharp-edge record covering level-0 cell (slot, cell), or 1e30 when the cell has none.
// ``gap`` gets the distance to the nearest line where two of its planes meet (a crease, for Wire; not in a face
// cell beside a crease, whose record only sharpens the distance)
float edgeDist(int slot, ivec3 c, vec3 rel, out float gap) {
    gap = 1e30;
    if (hasEdges == 0) return 1e30;
    vec4 r = texelFetch(edgeRanges, ivec2(slot % ES, slot / ES), 0);
    int a = int(r.x), n = int(r.y);
    if (n == 0) return 1e30;
    int want = c.z * 64 + c.y * 8 + c.x, b = a + n;
    while (a < b) {  // records are sorted by cell: binary search this brick's range
        int m = (a + b) / 2;
        if (int(rec(m, 3).x) < want) a = m + 1; else b = m;
    }
    if (a >= int(r.x) + n) return 1e30;
    vec4 h = rec(a, 3);
    if (int(h.x) != want) return 1e30;
    int cnt = int(h.y); bool useMin = h.z > 0.5;
    float d = 0.0, dk[3]; vec3 nk[3];
    for (int k = 0; k < 3; ++k) {
        vec4 p = rec(a, k);
        nk[k] = p.xyz; dk[k] = dot(p.xyz, rel) - p.w;
        if (k == 0) d = dk[0];
        else if (k < cnt) d = useMin ? min(d, dk[k]) : max(d, dk[k]);
    }
    for (int i = 0; i < 3; ++i)
        for (int j = i + 1; j < 3; ++j)
            if (j < cnt && h.w > 0.5) gap = min(gap, abs(dk[i] - dk[j]) / max(length(nk[i] - nk[j]), 1e-3));
    return d;
}

// the store's distance at p: the finest level with a brick there (trilinear in its 9^3 slot), level 0's sharp-edge
// cells from their planes; past every brick the band's edge of the top level (outside)
// ``exact``: blend the 8 corners in float (the hardware filter's 8-bit weights terrace normals in close-ups); the
// march keeps the hardware filter, the hit's bisection and its normal use the float blend
float sdfAt(vec3 p, out float gap, bool exact) {
    gap = 1e30;
    for (int l = 0; l < nlev; ++l) {
        float c = cell0 * float(1 << l);
        vec3 g = (p - origin) / c;
        if (l == nlev - 1)  // the dense top: corners past its box read clamped into it
            g = clamp(g, vec3(levLo[l] * 8), vec3((levLo[l] + levDim[l]) * 8) - 1e-3);
        ivec3 b = ivec3(floor(g / 8.0));
        ivec3 ib = b - levLo[l];
        if (any(lessThan(ib, ivec3(0))) || any(greaterThanEqual(ib, levDim[l]))) continue;
        int slot = texelFetch(brickIndex, ib + ivec3(0, 0, levZ[l]), 0).r;
        if (slot < 0) continue;
        vec3 local = clamp(g - vec3(b) * 8.0, 0.0, 8.0);
        ivec3 s = ivec3(slot % slots.x, (slot / slots.x) % slots.y, slot / (slots.x * slots.y));
        float q;
        if (exact) {
            ivec3 i0 = min(ivec3(floor(local)), ivec3(7)) + s * 9;
            vec3 f = local - vec3(i0 - s * 9);
            vec4 z0 = vec4(texelFetch(atlas, i0, 0).r, texelFetch(atlas, i0 + ivec3(1, 0, 0), 0).r,
                           texelFetch(atlas, i0 + ivec3(0, 1, 0), 0).r, texelFetch(atlas, i0 + ivec3(1, 1, 0), 0).r);
            vec4 z1 = vec4(texelFetch(atlas, i0 + ivec3(0, 0, 1), 0).r, texelFetch(atlas, i0 + ivec3(1, 0, 1), 0).r,
                           texelFetch(atlas, i0 + ivec3(0, 1, 1), 0).r, texelFetch(atlas, i0 + ivec3(1, 1, 1), 0).r);
            vec4 z = mix(z0, z1, f.z);
            vec2 y = mix(z.xz, z.yw, f.x);
            q = mix(y.x, y.y, f.y);
        } else {
            q = texture(atlas, (vec3(s) * 9.0 + local + 0.5) / vec3(textureSize(atlas, 0))).r;
        }
        float d = (q * 2.0 - 1.0) * band * c;
        if (l == 0 && hasEdges != 0) {
            ivec3 ci = clamp(ivec3(floor(local)), ivec3(0), ivec3(7));
            float e = edgeDist(slot, ci, p - (origin + (vec3(b * 8 + ci) + 0.5) * c), gap);
            if (e < 1e29) d = e;
        }
        return d;
    }
    return band * cell0 * float(1 << (nlev - 1));
}
float sdf(vec3 p, out float gap) { return sdfAt(p, gap, false); }
float sdf(vec3 p) { float g; return sdfAt(p, g, false); }
float sdfExact(vec3 p) { float g; return sdfAt(p, g, true); }

vec3 normalAt(vec3 x, float e) {
    return normalize(vec3(1, -1, -1) * sdfExact(x + e * vec3(1, -1, -1))
                   + vec3(-1, -1, 1) * sdfExact(x + e * vec3(-1, -1, 1))
                   + vec3(-1, 1, -1) * sdfExact(x + e * vec3(-1, 1, -1))
                   + vec3(1, 1, 1) * sdfExact(x + e * vec3(1, 1, 1)));
}

vec2 slab(vec3 o, vec3 d) {
    vec3 inv = 1.0 / d, a = (lo - o) * inv, b = (hi - o) * inv;
    vec3 n = min(a, b), f = max(a, b);
    return vec2(max(max(n.x, n.y), max(n.z, 0.0)), min(f.x, min(f.y, f.z)));
}

// the next crossing of the surface along the ray from t (either way: into or out of the solid), bisected; -1 none.
// ``closest`` / ``tclose``: the nearest pass in pixels (a near miss is a partly covered silhouette pixel)
float crossing(vec3 o, vec3 d, float t, float far, inout int steps, out float closest, out float tclose) {
    closest = 1e9; tclose = t;
    float fp = sdf(o + t * d);
    while (steps < STEPS) {
        steps += 1;
        float tol = pixel * max(ortho != 0 ? 1.0 : t, 1e-3);
        float af = abs(fp);
        if (af / tol < closest) { closest = af / tol; tclose = t; }
        float tn = t + max(0.9 * af / lip, 0.5 * tol);
        if (tn > far) return -1.0;
        float f = sdf(o + tn * d);
        if ((f < 0.0) != (fp < 0.0)) {
            float a = t, b = tn;
            for (int k = 0; k < 14; ++k) {
                float m = 0.5 * (a + b), fm = sdfExact(o + m * d);
                if ((fm < 0.0) == (fp < 0.0)) a = m; else b = m;
            }
            return 0.5 * (a + b);
        }
        t = tn; fp = f;
    }
    return -1.0;
}

// Wire's line strength at a surface point: brick-grid lines (where the surface crosses the walls of the level whose
// bricks are about GRID_LINES across the object, so the quick and the full bake look alike), sharp creases
// (two edge planes meeting) and outlines (the surface turning away from the eye)
float lines(vec3 x, vec3 N, vec3 d, float t) {
    float w = pixel * max(ortho != 0 ? 1.0 : t, 1e-3);
    float gap; sdf(x, gap);
    float l = 1.0 - smoothstep(0.6 * w, 1.4 * w, gap);
    float sil = 1.0 - smoothstep(0.12, 0.28, abs(dot(N, d)));
    l = max(l, sil);
    float sp = gridStep;
    vec3 g = (x - origin) / sp;
    for (int a = 0; a < 3; ++a) {
        if (abs(N[a]) > 0.92) continue;  // a face lying in a grid plane has no line across it
        float dist = abs(fract(g[a] + 0.5) - 0.5) * sp / max(sqrt(1.0 - N[a] * N[a]), 0.2);
        l = max(l, 0.55 * (1.0 - smoothstep(0.5 * w, 1.1 * w, dist)));
    }
    return l;
}

void writeDepth(vec3 x) {
    vec4 clip = viewProj * vec4(x, 1.0);
    gl_FragDepth = clamp(0.5 * clip.z / clip.w + 0.5, 0.0, 1.0);
}

void main() {
    vec3 o = eye, d = normalize(wpos - eye);
    if (ortho != 0) { d = normalize(orthoDir); o = wpos - d * dot(hi - lo, vec3(1.0)) * 2.0; }
    vec2 span = slab(o, d);
    if (span.y <= span.x) discard;
    int steps = 0;
    float closest, tclose;
    float t0 = span.x;
    if (sdf(o + t0 * d) < 0.0 && mode != 1 && mode != 2) {  // starts inside the solid (camera within it)
        vec3 x = o + t0 * d; writeDepth(x);
        if (mode == 4) return;
        gnormal = vec4(0.0, 0.0, 1.0, 1.0);
        color = vec4(base * 0.35, 1.0);
        return;
    }
    float t = crossing(o, d, t0, span.y, steps, closest, tclose);
    float cover = 1.0, e0 = 0.0;
    if (t < 0.0) {  // a near miss: shade the closest pass, partly covered, but only at a silhouette (a ray grazing
        // the surface), never over an opening seen face on
        if (closest > 1.5 || mode == 4) discard;
        vec3 xc = o + tclose * d;
        vec3 Nc = normalAt(xc, max(0.5 * cell0, 0.5 * pixel * tclose));
        if (abs(dot(Nc, d)) > 0.45) discard;
        // a real silhouette has solid just past the closest pass; a distance that only dips towards zero (a cut
        // whose cutter barely clears the face leaves such a valley across the opening) has none: no skin over it
        float tolc = pixel * max(ortho != 0 ? 1.0 : tclose, 1e-3);
        if (sdf(xc - Nc * (abs(sdf(xc)) + max(tolc, 0.25 * cell0))) >= 0.0) discard;
        cover = clamp(1.5 - closest, 0.0, 1.0);
        if (cover <= 0.0) discard;
        t = tclose;
    }
    vec3 x = o + t * d;
    writeDepth(x);
    if (mode == 4) return;
    vec3 N = normalAt(x, max(0.5 * cell0, 0.5 * pixel * t));
    vec3 V = -d;
    if (dot(N, V) < 0.0) N = -N;
    vec3 Nv = normalize(viewRot * N);
    gnormal = vec4(Nv, cover > 0.99 ? 1.0 : 0.0);  // a partly covered silhouette pixel: no cavity or outline
#ifdef LIT
    vec3 L = normalize(light);
    vec3 albedo = pow(base, vec3(2.2));
    color = vec4(shadeM(albedo, rough, metallic, N, V, L, lightCol, shadowAt(x, N, L)), cover);
#else
    if (mode == 1 || mode == 2) {  // Wire, X-ray: every layer the ray crosses, front to back
        vec3 acc = vec3(0.0); float accA = 0.0;
        for (int layer = 0; layer < LAYERS; ++layer) {
            float l = lines(x, N, d, t);
            float shade = 0.55 + 0.45 * abs(dot(N, normalize(light)));
            vec3 c = mode == 2 ? mix(base * shade, lineCol, l) : lineCol;
            float a = mode == 2 ? max(alpha, l * edgeAlpha) : l * (layer == 0 ? 1.0 : edgeAlpha);
            a *= cover;
            acc += (1.0 - accA) * a * c; accA += (1.0 - accA) * a;
            if (accA > 0.98) break;
            float tn = crossing(o, d, t + 2.0 * pixel * max(t, 1e-3), span.y, steps, closest, tclose);
            if (tn < 0.0) break;
            t = tn; x = o + t * d; cover = 1.0;
            N = normalAt(x, max(0.5 * cell0, 0.5 * pixel * t));
        }
        if (accA < 0.004) discard;
        color = vec4(acc / accA, accA);
        return;
    }
    vec3 L = normalize(light);
    if (lighting != 0) { color = vec4(solid_other(Nv, base), cover); return; }
    float diff = max(dot(N, L), 0.0), hemi = 0.5 + 0.5 * N.z;
    vec3 H = normalize(L + V);
    float spec = pow(max(dot(N, H), 0.0), 48.0) * 0.35;
    float rim = pow(1.0 - max(dot(N, V), 0.0), 3.0) * 0.25;
    color = vec4(base * (0.18 + 0.32 * hemi + 0.65 * diff) + spec + rim * vec3(0.6, 0.7, 1.0), cover);
#endif
}"""


def _consts(src: str) -> str:
    return src.replace("MAX_LEVELS", str(MAX_LEVELS)).replace("STEPS", str(STEPS)).replace("LAYERS", str(LAYERS))


def fragment_source(solid_common: str) -> str:
    """The Solid / Wire / X-ray program (the Solid view's lighting uniforms from ``solid_common``)."""
    return _consts(FS_HEAD) + solid_common + _consts(FS_BODY)


def lit_fragment_source() -> str:
    """The Lit program: the film's key light, sky and shadow map (gl_film), and the shadow-map depth pass."""
    from .gl_film import _PBR, _SHADOW, _SKY

    head = _consts(FS_HEAD).replace("#version 330 core\n", "#version 330 core\n#define LIT\n")
    return (head + "uniform vec3 lightCol; uniform float rough; uniform float metallic; uniform mat3 viewRot;\n"
            + _SKY + _SHADOW + _PBR + _consts(FS_BODY))


def grid_step(live: LiveField) -> float:
    """Wire's grid spacing: the brick side of the finest level with at most GRID_LINES bricks across the box."""
    ext = float(np.max(np.asarray(live.hi) - np.asarray(live.lo)))
    side = 8.0 * live.store.cell
    while ext / side > 1.5 * GRID_LINES:
        side *= 2.0
    return side


class FieldPass:
    """GL resources for the field view: the two programs and the textures of the store now uploaded."""

    def __init__(self, compile_fn, solid_common: str):
        from OpenGL import GL

        self.GL = GL
        self.prog = compile_fn(VS, fragment_source(solid_common))
        self.lit = compile_fn(VS, lit_fragment_source())
        # texture sets (index 3D int, atlas 3D R8, edge ranges, edge records) per store drawn lately, newest last:
        # the displayed field and the templates each keep theirs, so a frame binds instead of re-uploading
        self._sets: list[tuple[dict, tuple]] = []

    def upload(self, packed: dict) -> tuple:
        """The texture set holding ``packed`` (uploaded the first time), bound to units 4-7."""
        GL = self.GL
        hit = next((i for i, (pk, _) in enumerate(self._sets) if pk is packed), None)
        if hit is not None:
            tex = self._sets[hit][1]
            self._sets.append(self._sets.pop(hit))
        else:
            if len(self._sets) >= TEXTURE_SETS:  # the least recently drawn store gives its textures back
                GL.glDeleteTextures(4, list(self._sets.pop(0)[1]))
            tex = tuple(int(t) for t in GL.glGenTextures(4))
            self._fill(packed, tex)
            self._sets.append((packed, tex))
        for unit, (target, t) in enumerate(zip((GL.GL_TEXTURE_3D, GL.GL_TEXTURE_3D, GL.GL_TEXTURE_2D,
                                                 GL.GL_TEXTURE_2D), tex, strict=True)):
            GL.glActiveTexture(GL.GL_TEXTURE4 + unit)
            GL.glBindTexture(target, t)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        return tex

    def _fill(self, packed: dict, tex: tuple) -> None:
        GL = self.GL
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
        idx = np.ascontiguousarray(packed["index"], np.int32)
        GL.glActiveTexture(GL.GL_TEXTURE4)
        GL.glBindTexture(GL.GL_TEXTURE_3D, tex[0])
        GL.glTexImage3D(GL.GL_TEXTURE_3D, 0, GL.GL_R32I, idx.shape[2], idx.shape[1], idx.shape[0], 0,
                        GL.GL_RED_INTEGER, GL.GL_INT, idx)
        self._nearest(GL.GL_TEXTURE_3D)
        at = np.ascontiguousarray(packed["atlas"], np.uint8)
        GL.glActiveTexture(GL.GL_TEXTURE5)
        GL.glBindTexture(GL.GL_TEXTURE_3D, tex[1])
        GL.glTexImage3D(GL.GL_TEXTURE_3D, 0, GL.GL_R8, at.shape[2], at.shape[1], at.shape[0], 0, GL.GL_RED,
                        GL.GL_UNSIGNED_BYTE, at)
        for k in (GL.GL_TEXTURE_MIN_FILTER, GL.GL_TEXTURE_MAG_FILTER):
            GL.glTexParameteri(GL.GL_TEXTURE_3D, k, GL.GL_LINEAR)  # trilinear inside a slot: the store's read
        for k in (GL.GL_TEXTURE_WRAP_S, GL.GL_TEXTURE_WRAP_T, GL.GL_TEXTURE_WRAP_R):
            GL.glTexParameteri(GL.GL_TEXTURE_3D, k, GL.GL_CLAMP_TO_EDGE)
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 4)
        for unit, t, key, fmt, internal in ((GL.GL_TEXTURE6, tex[2], "ranges", GL.GL_RG, GL.GL_RG32F),
                                            (GL.GL_TEXTURE7, tex[3], "records", GL.GL_RGBA, GL.GL_RGBA32F)):
            a = np.ascontiguousarray(packed[key], np.float32)
            GL.glActiveTexture(unit)
            GL.glBindTexture(GL.GL_TEXTURE_2D, t)
            GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, internal, a.shape[1], a.shape[0], 0, fmt, GL.GL_FLOAT, a)
            self._nearest(GL.GL_TEXTURE_2D)
        GL.glActiveTexture(GL.GL_TEXTURE0)

    def _nearest(self, target) -> None:
        GL = self.GL
        for k in (GL.GL_TEXTURE_MIN_FILTER, GL.GL_TEXTURE_MAG_FILTER):
            GL.glTexParameteri(target, k, GL.GL_NEAREST)

    def bind(self, live, p, vp, eye, light, base, pixel: float, uniform) -> None:
        """Upload ``live``'s store (once) and set the uniforms every program reads."""
        GL = self.GL
        pk = live.packed
        self.upload(pk)
        GL.glUseProgram(p)
        GL.glUniformMatrix4fv(uniform(p, "viewProj"), 1, GL.GL_TRUE, np.asarray(vp, np.float32))
        GL.glUniform3f(uniform(p, "lo"), *live.lo)
        GL.glUniform3f(uniform(p, "hi"), *live.hi)
        GL.glUniform3f(uniform(p, "eye"), *eye)
        GL.glUniform3f(uniform(p, "light"), *(light if light is not None else (0.4, -0.6, 1.0)))
        GL.glUniform3f(uniform(p, "base"), *base)
        GL.glUniform1f(uniform(p, "lip"), pk["lip"])
        GL.glUniform1f(uniform(p, "pixel"), pixel)
        GL.glUniform1i(uniform(p, "nlev"), pk["levels"])
        for i in range(pk["levels"]):
            GL.glUniform3i(uniform(p, f"levLo[{i}]"), *pk["lo"][i])
            GL.glUniform3i(uniform(p, f"levDim[{i}]"), *pk["dims"][i])
            GL.glUniform1i(uniform(p, f"levZ[{i}]"), pk["zoff"][i])
        GL.glUniform3i(uniform(p, "slots"), *pk["slots"])
        GL.glUniform3f(uniform(p, "origin"), *pk["origin"])
        GL.glUniform1f(uniform(p, "cell0"), pk["cell"])
        GL.glUniform1f(uniform(p, "band"), pk["band"])
        GL.glUniform1i(uniform(p, "hasEdges"), 1 if pk["edges"] else 0)
        GL.glUniform1i(uniform(p, "ortho"), 0)
        GL.glUniform1f(uniform(p, "gridStep"), grid_step(live))
        for name, unit in (("brickIndex", 4), ("atlas", 5), ("edgeRanges", 6), ("edgeRecs", 7)):
            GL.glUniform1i(uniform(p, name), unit)

    def draw(self, live, vp, eye, light, base, pixel: float, vao_cube: int, uniform, mode: int = 0,
             line=(1.0, 1.0, 1.0), alpha: float = 1.0, edge_alpha: float = 0.35, prog=None) -> None:
        """Trace ``live`` (a LiveField) over its box with ``mode`` (0 Solid, 1 Wire, 2 X-ray, 3 Lit, 4 shadow depth).
        ``uniform(prog, name)`` finds a location; the Solid lighting uniforms are set by the caller like for the
        mesh shader, the Lit ones by the film (``prog``: the Lit program, already bound by ``film_uniforms``)."""
        GL = self.GL
        p = prog if prog is not None else self.prog
        self.bind(live, p, vp, eye, light, base, pixel, uniform)
        GL.glUniform1i(uniform(p, "mode"), mode)
        GL.glUniform3f(uniform(p, "lineCol"), *line)
        GL.glUniform1f(uniform(p, "alpha"), alpha)
        GL.glUniform1f(uniform(p, "edgeAlpha"), edge_alpha)
        self.cube(vao_cube)

    def cube(self, vao_cube: int) -> None:
        GL = self.GL
        GL.glEnable(GL.GL_CULL_FACE)
        GL.glCullFace(GL.GL_FRONT)  # the box's far faces: rays start at the eye or the near face, whichever is later
        GL.glEnable(GL.GL_SAMPLE_ALPHA_TO_COVERAGE)  # soft silhouettes in multisampled targets
        GL.glBindVertexArray(vao_cube)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 36)
        GL.glDisable(GL.GL_SAMPLE_ALPHA_TO_COVERAGE)
        GL.glDisable(GL.GL_CULL_FACE)

    def draw_lit(self, live, film, eye, base, pixel: float, vao_cube: int, uniform, rough: float = 0.45,
                 metallic: float = 0.0, shadow: bool = False) -> None:
        """Lit: the traced field shaded like the film's meshes (``film``: gl_film.Film after begin_scene), or with
        ``shadow`` its depth into the film's shadow map (after begin_shadow)."""
        GL = self.GL
        p = self.lit
        if shadow:
            self.bind(live, p, film.light_vp, eye, None, base, 2.0 / film.shadow_n, uniform)
            GL.glUniform1i(uniform(p, "mode"), 4)
            GL.glUniform1i(uniform(p, "ortho"), 1)
            L = np.asarray(film.key_dir(), float)
            GL.glUniform3f(uniform(p, "orthoDir"), *(-L / np.linalg.norm(L)))
            GL.glUniform1f(uniform(p, "pixel"), 2.0 * float(np.max(np.asarray(live.hi) - np.asarray(live.lo)))
                           / film.shadow_n)
            GL.glDisable(GL.GL_CULL_FACE)
            GL.glBindVertexArray(vao_cube)
            GL.glDrawArrays(GL.GL_TRIANGLES, 0, 36)
            return
        self.bind(live, p, film.vp, eye, film.key_dir(), base, pixel, uniform)
        GL.glUniform1i(uniform(p, "mode"), 3)
        film.v3(p, "lightCol", film.key_col())
        GL.glUniform1f(uniform(p, "rough"), rough)
        GL.glUniform1f(uniform(p, "metallic"), metallic)
        rot = np.ascontiguousarray(np.asarray(film.view, np.float32)[:3, :3])
        GL.glUniformMatrix3fv(uniform(p, "viewRot"), 1, GL.GL_TRUE, rot)
        film.sky_uniforms(p)
        film.shadow_uniforms(p)
        self.cube(vao_cube)

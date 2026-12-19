# SPDX-License-Identifier: GPL-3.0-or-later
"""Scan-to-skin: a scan's colour map becomes biophysical skin maps (melanin, blood, epidermis thickness, hair cover,
roughness) on a Field model, so a scanned skin can be tanned, flushed or aged instead of being a painted texture.

The fit is the head check's (``experimental/orrun-render/tools/slang/head_check.py``, branch skin-detail-scan):
each texel is unmixed into skin + dark hair in linear light, the skin part is fitted to the layered skin model in
Lab (full lightness weight), the epidermis stays near its default except in lip-sized patches, and blood and
thickness are pulled toward their 2 mm local means. See docs/plans/scan-skin-import.md.
"""

from __future__ import annotations

import hashlib
import inspect
import os
import re
from dataclasses import replace
from pathlib import Path

HAIR_SRGB = (30.0, 25.0, 25.0)  # dark hair (brows, beard) as seen in a scan's colour map
HAIR_COST = 2.0  # dE a unit of hair coverage must save before a texel counts as part hair
HAIR_HOOD = 0.1  # mean hair cover a 1.5 mm patch needs before its samples count as hair
HAIR_MIN_COV = 0.25  # least hair cover a sample keeps
HAIR_LEAST_CM2 = 1.0  # smallest connected hair patch (a brow is ~3 cm^2)
HAIR_FIT_DE = 2.5  # the skin left under hair must fit the skin model this well
SMOOTH_MM = 2.0  # blood and epidermis thickness are pulled toward their means over this size
BLOOD_W = 4.0  # dE per e-fold of blood away from its local mean
EPI_W = 6.0  # dE per e-fold of epidermis thickness away from the default (lips need a thin one; skin rarely does)
COARSE = os.environ.get("ORRUNFX_SCAN_SKIN_GRID") == "coarse"  # tests only: a smaller skin grid (22 x 30 steps)
ROUGH_BASE = 0.47  # skin roughness away from the T-zone (the head check's choice, trend after Weyrich et al. 2006)


def _hood(pts, v, size: float):
    """Mean of ``v`` over the ``size`` cube cell each point falls in."""
    import numpy as np

    _u, c = np.unique(np.floor(pts / size).astype(np.int64), axis=0, return_inverse=True)
    c = c.ravel()
    return (np.bincount(c, weights=v) / np.bincount(c))[c]


def _main_patches(pts, mask, size: float = 2e-3, keep: float = 0.3, most_cm2: float = 16.0, least_cm2: float = 0.0):
    """``mask`` kept only in its biggest connected patches (``size`` cells where most samples are masked, joined
    across a one-cell gap; patches with at least ``keep`` of the biggest one's cells and at most ``most_cm2`` of
    surface: both lips together are ~8 cm^2, a patch over a whole cheek or face is not lips)."""
    import numpy as np
    from scipy import ndimage

    if not mask.any():
        return mask
    ijk = np.floor(pts / size).astype(np.int64)
    lo = ijk.min(0)
    ijk -= lo
    grid = np.zeros(ijk.max(0) + 1, np.float32)
    cnt = np.zeros_like(grid)
    np.add.at(grid, tuple(ijk.T), mask.astype(np.float32))
    np.add.at(cnt, tuple(ijk.T), 1.0)
    on = grid >= 0.5 * np.maximum(cnt, 1.0)
    st = np.ones((3, 3, 3), bool)
    lab, n = ndimage.label(ndimage.binary_dilation(on, st), st)
    lab[~on] = 0
    if n == 0:
        return np.zeros_like(mask)
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    sizes[0] = 0
    most = most_cm2 * 1e-4 / size**2  # a surface crosses ~1 cell per size^2 of area
    ok = (sizes <= most) & (sizes >= least_cm2 * 1e-4 / size**2)
    ok[0] = False
    if not ok.any():
        return np.zeros_like(mask)
    big = ok & (sizes >= keep * sizes[ok].max())  # ty: ignore[invalid-argument-type]
    return mask & big[lab[tuple(ijk.T)]]


def _hair_patches(pts, cov, size: float = 2e-3):
    """Samples with hair cover that lie in real hair patches (see skin_fit)."""
    import numpy as np
    from scipy import ndimage

    mask = cov > 0.0
    if not mask.any():
        return mask
    ijk = np.floor(pts[mask] / size).astype(np.int64)
    ijk -= ijk.min(0)
    on = np.zeros(ijk.max(0) + 1, bool)
    on[tuple(ijk.T)] = True
    st = np.ones((3, 3, 3), bool)
    lab, n = ndimage.label(ndimage.binary_dilation(on, st), st)
    lab = lab[tuple(ijk.T)]
    cells = np.bincount(lab[np.unique(np.ravel_multi_index(ijk.T, on.shape), return_index=True)[1]], minlength=n + 1)
    dense = np.bincount(lab, weights=(cov[mask] >= HAIR_MIN_COV).astype(np.float64), minlength=n + 1)
    total = np.maximum(np.bincount(lab, minlength=n + 1), 1)
    ok = (cells >= HAIR_LEAST_CM2 * 1e-4 / size**2) & (dense >= 0.1 * total)
    out = np.zeros_like(mask)
    out[mask] = ok[lab]
    return out



def skin_grid(n_melanin: int = 30, n_blood: int = 40):
    """Skin values (n, 6) and their fit features (n, 4): Lab plus EPI_W * ln(epidermis / default), so thickness
    away from the default costs like colour error. Melanin, eumelanin share, blood (up to lip levels), oxygenation,
    epidermis thickness (lips 0.01-0.03 mm) and dermis scatter."""
    import numpy as np
    from splatchar.family import skin_optics as SO

    d = SO.Skin()
    axes = (
        np.geomspace(0.005, 0.35, n_melanin),
        np.linspace(0.0, 1.0, 6),
        np.geomspace(0.002, 0.6, n_blood),
        np.array([0.6, 0.75, 0.9, 1.0]),
        np.array([0.012, 0.025, d.epidermis_mm, 0.1]),
        np.array([0.7, 1.0, 1.4, 1.9]),
    )
    P = np.stack([g.ravel() for g in np.meshgrid(*axes, indexing="ij")], 1)
    lab = np.concatenate([SO.lab(P[i : i + 4000]) for i in range(0, len(P), 4000)])
    return P, np.c_[lab, EPI_W * np.log(P[:, 4] / d.epidermis_mm)]


_GRID = None


def cached_grid():
    """:func:`skin_grid` once a process, and kept on disk (the grid takes ~70 s) under a hash of its code and the
    skin model's data (``ORRUNFX_SCAN_SKIN_CACHE`` or ``~/.cache/orrunfx``)."""
    global _GRID
    import numpy as np
    from splatchar.family import skin_optics as SO

    if _GRID is not None:
        return _GRID
    if COARSE:  # tests: the same model, fewer melanin and blood steps, nothing on disk
        _GRID = skin_grid(22, 30)
        return _GRID
    h = hashlib.sha256((inspect.getsource(skin_grid) + repr(EPI_W) + inspect.getsource(SO)).encode()).hexdigest()[:12]
    d = Path(os.environ.get("ORRUNFX_SCAN_SKIN_CACHE") or Path.home() / ".cache" / "orrunfx")
    f = d / f"skin_grid-{h}.npz"
    if f.is_file():
        try:
            z = np.load(f)
            _GRID = (z["P"], z["feat"])
            return _GRID
        except (OSError, ValueError):
            pass
    _GRID = skin_grid()
    try:
        d.mkdir(parents=True, exist_ok=True)
        np.savez(str(f) + ".tmp.npz", P=_GRID[0], feat=_GRID[1])
        os.replace(str(f) + ".tmp.npz", f)
    except OSError:
        pass
    return _GRID


def srgb_to_lab(rgb255):
    import numpy as np
    from splatchar.family import skin_optics as SO

    lin = _lin(rgb255)
    M709 = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    return SO.xyz_to_lab(lin @ M709.T)  # D65 white maps to the model's white (Y = 1)


def _lin(rgb255):
    import numpy as np

    c = np.clip(np.asarray(rgb255, np.float64)[:, :3] / 255.0, 0, 1)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def skin_fit(rgb255, log=print, grid=None, pts=None):
    """Per-sample skin values (m, 6) and hair coverage (m,) for scan colours (sRGB 0..255). Each colour is split
    into skin and dark hair, ``c = (1 - a) skin + a hair`` in linear light (brows, beard shadow and stubble lie
    outside the skin model's colours, and forcing them into skin turns them muddy olive): for each coverage ``a``
    the rest is fitted to the layered skin model in Lab (full lightness weight: pores, freckles and stubble are
    lightness detail), and the ``a`` with the least ``dE + HAIR_COST * a`` wins. All six skin values are fitted;
    the epidermis is kept near its default by EPI_W, so only lips (outside the colours of default-thickness skin)
    get a thin one."""
    import numpy as np
    from scipy.spatial import cKDTree  # ty: ignore[missing-module-member]
    from splatchar.family import skin_optics as SO

    P, feat = grid if grid is not None else cached_grid()
    tree = cKDTree(feat)
    T = _lin(rgb255)
    H = _lin(np.array([HAIR_SRGB]))[0]
    M709 = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    best = np.full(len(T), np.inf)
    cov = np.zeros(len(T))
    pick = np.zeros(len(T), np.int64)
    d0 = np.zeros(len(T))  # the no-hair fit's distances (set by the first coverage)
    for a in np.linspace(0.0, 0.8, 9):
        S = (T - a * H) / (1.0 - a)
        ok = (S >= 0.0).all(1)
        q = np.c_[SO.xyz_to_lab(np.clip(S, 0.0, 1.0) @ M709.T), np.zeros(len(S))]
        dist, k = tree.query(q, workers=-1)
        if a == 0.0:
            d0 = dist
        # hair only where the rest is then good skin: a spot no coverage explains (eyelid red, specks) stays skin
        ok &= (a == 0.0) | (dist < HAIR_FIT_DE)
        cost = np.where(ok, dist + HAIR_COST * a, np.inf)
        b = cost < best
        best[b], cov[b], pick[b] = cost[b], a, k[b]
    res = best - HAIR_COST * cov
    n_bad = 0
    if pts is not None:
        # texels neither skin nor skin + hair fit (dense brow centres, specks): the skin there is the nearest well
        # fitted skin, and what is darker than that skin is hair (coverage from linear luminance)
        pp = np.asarray(pts, np.float64)
        bad = res > HAIR_FIT_DE + 0.5
        good = np.nonzero(~bad)[0]
        if bad.any() and len(good):
            bi = np.nonzero(bad)[0]
            _d, j = cKDTree(pp[good]).query(pp[bi], workers=-1)
            nb = pick[good[j]]
            sk = T[good[j]]  # the neighbour's own scan colour stands for the skin under the hair
            y_skin, y, y_h = sk @ M709[1], T[bi] @ M709[1], H @ M709[1]
            a = np.clip((y_skin - y) / np.maximum(y_skin - y_h, 1e-6), 0.0, 0.8)
            # only hair-dark spots whose colour that skin + hair explains (a brow texel is ~0.2 of its skin's
            # luminance); eye shadow, dark circles and red lips are darker but not hair-coloured: they stay skin
            mix = (1.0 - a)[:, None] * sk + a[:, None] * H
            lab = lambda c: SO.xyz_to_lab(np.clip(c, 0.0, 1.0) @ M709.T)
            de = np.linalg.norm(lab(mix) - lab(T[bi]), axis=1)
            dark = (y < 0.5 * y_skin) & (de < HAIR_FIT_DE * 3.0)
            bi, nb, a = bi[dark], nb[dark], a[dark]
            n_bad = len(bi)
            pick[bi] = nb
            cov[bi] = a
            res[bi] = 0.0
        # lone hair texels (dark pores, shading on darker skin) are skin: hair needs a hairy 1.5 mm patch
        lone = (cov > 0.0) & (_hood(pp, cov, 1.5e-3) < HAIR_HOOD)
        cov[lone] = 0.0
        # hair only in connected patches of HAIR_LEAST_CM2 or more where at least a tenth of the samples have
        # HAIR_MIN_COV: a few dark specks on a shaved scalp are marks in the scan, and faint cover is the cheapest way
        # to nudge an out-of-gamut colour (Lee's scalp: 5 cm^2 patches all at 0.2; brows and beard reach 0.4-0.8)
        specks = (cov > 0.0) & ~_hair_patches(pp, cov)
        cov[specks] = 0.0
        lone |= specks
        # a thin epidermis only in the lips: the biggest patch (or two) where most samples want one; red cheek and
        # nose spots that also pick it render as blotches, so they refit at the default thickness
        thin = P[pick, 4] < 0.03
        lip = _main_patches(pp, thin)
        refit = thin & ~lip
        lone |= refit
        if lone.any():
            d_ = SO.Skin()
            sub = np.nonzero(P[:, 4] == d_.epidermis_mm)[0]
            S = (T[lone] - cov[lone, None] * H) / (1.0 - cov[lone, None])
            q = SO.xyz_to_lab(np.clip(S, 0.0, 1.0) @ M709.T)
            _d, k = cKDTree(feat[sub, :3]).query(q, workers=-1)
            pick[lone] = sub[k]
        # blood and epidermis change over millimetres in real skin, but a colour the model can't quite make has
        # near-equal fits far apart in blood/thickness, and neighbours jump between them (red blotches): refit
        # every sample with its blood and thickness pulled toward their 2 mm local means; melanin stays free
        lb, le = np.log(P[pick, 2]), np.log(P[pick, 4] / SO.Skin().epidermis_mm)
        ofs = np.full(3, SMOOTH_MM * 5e-4)
        lb_s = 0.5 * (_hood(pp, lb, SMOOTH_MM * 1e-3) + _hood(pp + ofs, lb, SMOOTH_MM * 1e-3))
        le_s = 0.5 * (_hood(pp, le, SMOOTH_MM * 1e-3) + _hood(pp + ofs, le, SMOOTH_MM * 1e-3))
        S = (T - cov[:, None] * H) / (1.0 - cov[:, None])
        q = np.c_[SO.xyz_to_lab(np.clip(S, 0.0, 1.0) @ M709.T), EPI_W * le_s, BLOOD_W * lb_s]
        f5 = np.c_[feat[:, :4], BLOOD_W * np.log(P[:, 2])]
        pick = pick.copy()
        if lip.any():
            _d, pick[lip] = cKDTree(f5).query(q[lip], workers=-1)
        sub = np.nonzero(P[:, 4] == SO.Skin().epidermis_mm)[0]
        _d, k = cKDTree(f5[sub]).query(q[~lip], workers=-1)
        pick[~lip] = sub[k]
        res = np.linalg.norm(feat[pick, :3] - q[:, :3], axis=1)
    hair = cov > 0.05
    log(
        f"skin fit: scan Lab mean {srgb_to_lab(rgb255).mean(0).round(1)}; skin only dE mean {d0.mean():.2f} p95 "
        f"{np.percentile(d0, 95):.2f}; skin + hair dE mean {res.mean():.2f} p95 {np.percentile(res, 95):.2f}, "
        f"non-hair dE mean {res[~hair].mean():.2f}; hair on {hair.mean():.1%} of samples; melanin median "
        f"{np.median(P[pick, 0]):.3f}, blood median {np.median(P[pick, 2]):.4f}, thin epidermis (< 0.03 mm) on "
        f"{(P[pick, 4] < 0.03).mean():.1%}; {n_bad:,} dark unfitted samples took their neighbours' skin + hair"
    )
    return P[pick], cov


def _weld(points):
    import numpy as np

    key = np.round(np.asarray(points, np.float64) / 1e-7).astype(np.int64)
    _u, first, wid = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return np.asarray(points, np.float64)[first], wid.ravel()


def loop_subdivide(points, tris, uv):
    """One Loop subdivision step of a UV-mapped triangle mesh. Positions are smoothed on the welded surface (a scan
    exported with UV seams has split vertices there, which must move together); each original vertex keeps its UV
    and each new edge vertex takes its edge's UV midpoint, so seams stay seams. Boundary edges and vertices follow
    the boundary rules (crease curve), edges with more than two faces stay straight."""
    import numpy as np

    T = np.asarray(tris, np.int64)
    W, wid = _weld(points)
    m = len(T)
    E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])  # corner edges, face-major per block
    opp = np.concatenate([T[:, 2], T[:, 0], T[:, 1]])
    eo, inv_e = np.unique(np.sort(E, 1), axis=0, return_inverse=True)
    inv_e = inv_e.ravel()
    ew, inv_w = np.unique(np.sort(wid[eo], 1), axis=0, return_inverse=True)
    inv_w = inv_w.ravel()
    q = len(ew)
    we = inv_w[inv_e]  # welded edge of each corner edge
    cnt = np.bincount(we, minlength=q)
    osum = np.zeros((q, 3))
    np.add.at(osum, we, W[wid[opp]])
    mid = 0.5 * (W[ew[:, 0]] + W[ew[:, 1]])
    EP = np.where((cnt == 2)[:, None], 0.75 * mid + 0.125 * osum, mid)
    nv = len(W)
    val = np.bincount(ew.ravel(), minlength=nv).astype(np.float64)
    nsum = np.zeros((nv, 3))
    np.add.at(nsum, ew[:, 0], W[ew[:, 1]])
    np.add.at(nsum, ew[:, 1], W[ew[:, 0]])
    bd = ew[cnt == 1]
    bcnt = np.bincount(bd.ravel(), minlength=nv)
    bsum = np.zeros((nv, 3))
    np.add.at(bsum, bd[:, 0], W[bd[:, 1]])
    np.add.at(bsum, bd[:, 1], W[bd[:, 0]])
    beta = np.where(val > 3, 3.0 / (8.0 * np.maximum(val, 1)), 3.0 / 16.0)
    Wn = (1.0 - val * beta)[:, None] * W + beta[:, None] * nsum
    Wn = np.where((bcnt == 2)[:, None], 0.75 * W + 0.125 * bsum, Wn)
    Wn = np.where(((bcnt > 0) & (bcnt != 2))[:, None], W, Wn)  # corners and non-manifold spots stay put
    n = len(points)
    P = np.concatenate([Wn[wid], EP[inv_w]])
    U = np.concatenate([np.asarray(uv, np.float64), 0.5 * (uv[eo[:, 0]] + uv[eo[:, 1]])])
    e = n + inv_e.reshape(3, m)  # e[0]: edge (v0, v1), e[1]: (v1, v2), e[2]: (v2, v0)
    a, b, c = T[:, 0], T[:, 1], T[:, 2]
    F = np.concatenate([np.c_[a, e[0], e[2]], np.c_[e[0], b, e[1]], np.c_[e[2], e[1], c], np.c_[e[0], e[1], e[2]]])
    return P, F, U


def vertex_normals(points, tris):
    """Area-weighted vertex normals over the welded surface (the same normal on both sides of a UV seam)."""
    import numpy as np

    W, wid = _weld(points)
    T = wid[np.asarray(tris, np.int64)]
    fn = np.cross(W[T[:, 1]] - W[T[:, 0]], W[T[:, 2]] - W[T[:, 0]])
    acc = np.zeros_like(W)
    for k in range(3):
        np.add.at(acc, T[:, k], fn)
    acc /= np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-30)
    return acc[wid]


def smooth_part(pt, levels: int):
    """A scan part with ``levels`` Loop steps and smooth vertex normals (the OBJ imports carry no normals, and the
    tangent-space normal map read against flat face normals shows every facet)."""
    from dataclasses import replace

    import numpy as np

    P, T, U = np.asarray(pt.points, np.float64), np.asarray(pt.tris, np.int64), np.asarray(pt.uv, np.float64)
    for _ in range(levels):
        P, T, U = loop_subdivide(P, T, U)
    return replace(pt, points=P, tris=T, uv=U, normals=vertex_normals(P, T), tangents=None)


def mean_edge(pt) -> float:
    import numpy as np

    P, T = np.asarray(pt.points, np.float64), np.asarray(pt.tris, np.int64)
    return float(np.linalg.norm(P[T[:, [1, 2, 0]]] - P[T], axis=2).mean())


def roughness_values(pts, P, cov, nose, normal_rgb, face: bool = True):
    """Specular roughness per skin sample (0..1): the oily T-zone (nose, middle forehead) smoother than cheeks and
    chin, lips (thin epidermis) smoothest, hair-covered spots rougher, and pore relief from the normal map (tilted
    texels: pores, wrinkles) a little rougher. Regional trend after Weyrich et al. 2006 (SIGGRAPH, "Analysis of
    human faces using a measurement-based skin reflectance model": forehead and nose glossier than cheeks and chin);
    the values are the head check's choice, not measured."""
    import numpy as np

    if face and nose is not None:
        d = pts - nose  # Z up, face toward -Y
        nose_w = np.exp(-((np.linalg.norm(d, axis=1) / 0.02) ** 2))
        fore = np.exp(-((d[:, 0] / 0.03) ** 2) - (((d[:, 2] - 0.07) / 0.03) ** 2)) * (d[:, 1] < 0.06)
        tz = np.clip(nose_w + fore, 0.0, 1.0)
    else:  # a scan that is not a face: no T-zone
        tz = np.zeros(len(pts))
    nrm = np.asarray(normal_rgb, np.float64)[:, :2] / 127.5 - 1.0
    tilt = np.clip(np.linalg.norm(nrm, axis=1) / 0.35, 0.0, 1.0)
    rough = ROUGH_BASE - 0.1 * tz + 0.06 * tilt
    lips = P[:, 4] < 0.03
    rough = np.where(lips, 0.3, rough)
    return np.clip(rough + 0.25 * np.clip(cov / 0.5, 0.0, 1.0), 0.2, 0.8)



# -- reading scans ------------------------------------------------------------------------------------------------
def read_obj(path: str | Path):
    """An OBJ's positions, UVs and (v, vt) triangle corners (vt -1 where the file has none), with the material
    (``usemtl``) of each triangle's group."""
    import numpy as np

    V, VT, F, M = [], [], [], []
    mtl = ""
    mats: list[str] = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            k = line[:2]
            if k == "v ":
                V.append(line.split()[1:4])
            elif k == "vt":
                VT.append(line.split()[1:3])
            elif line.startswith("usemtl"):
                mtl = line.split(None, 1)[1].strip()
                if mtl not in mats:
                    mats.append(mtl)
            elif k == "f ":
                c = []
                for w in line.split()[1:]:
                    a = w.split("/")
                    c.append((int(a[0]) - 1, int(a[1]) - 1 if len(a) > 1 and a[1] else -1))
                tri = [(c[0], c[i], c[i + 1]) for i in range(1, len(c) - 1)]
                F.extend(tri)
                M.extend([mats.index(mtl) if mtl in mats else -1] * len(tri))
    return (np.asarray(V, np.float64), np.asarray(VT, np.float64).reshape(-1, 2),
            np.asarray(F, np.int64).reshape(-1, 3, 2), np.asarray(M, np.int64), mats)


def read_mtl(path: Path) -> dict[str, dict[str, str]]:
    """Each material's ``map_Kd`` (colour) and ``norm`` / ``map_Bump`` / ``bump`` (normal map) file names."""
    out: dict[str, dict[str, str]] = {}
    cur = None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        w = line.strip().split(None, 1)
        if len(w) < 2:
            continue
        if w[0] == "newmtl":
            cur = out.setdefault(w[1].strip(), {})
        elif cur is not None:
            key = {"map_Kd": "colour", "norm": "normal", "map_Bump": "normal", "map_bump": "normal",
                   "bump": "normal"}.get(w[0])
            if key and key not in cur:
                cur[key] = re.sub(r"^(-\S+\s+\S+\s+)+", "", w[1]).strip().split()[-1]  # drop -bm style options
    return out


def load_obj_maps(path: str | Path):
    """A textured OBJ (with its .mtl) as ``materials.load_maps`` gives a glTF: {"colour": [Part], "normal":
    [Part], "orm": [Part]}, one part per material with a colour map. OBJ's V runs bottom-up, glTF's top-down:
    flipped here (the convention; ``uv_check`` tells when a file breaks it)."""
    import numpy as np
    from ..unified import colour as C

    path = Path(path)
    V, VT, F, M, mats = read_obj(path)
    mtl_names = [ln.split(None, 1)[1].strip() for ln in path.read_text(encoding="utf-8", errors="replace").splitlines()
                 if ln.startswith("mtllib")]
    table: dict[str, dict[str, str]] = {}
    for n in mtl_names:
        if (path.parent / n).is_file():
            table.update(read_mtl(path.parent / n))
    out: dict[str, list] = {"colour": [], "orm": [], "normal": []}
    for mi, name in enumerate(mats):
        m = table.get(name, {})
        if "colour" not in m or not (path.parent / m["colour"]).is_file():
            continue
        sel = F[M == mi].reshape(-1, 2)
        if not len(sel) or (sel[:, 1] < 0).any():
            continue
        key, inv = np.unique(sel, axis=0, return_inverse=True)
        uv = VT[key[:, 1]].copy()
        uv[:, 1] = 1.0 - uv[:, 1]
        P, T = V[key[:, 0]], inv.reshape(-1, 3)
        col = C.read_image(path.parent / m["colour"])
        nrm = (C.read_image(path.parent / m["normal"]) if m.get("normal") and (path.parent / m["normal"]).is_file()
               else np.full((4, 4, 3), (128, 128, 255), np.uint8))
        orm = np.full((4, 4, 3), (255, 255, 0), np.uint8)
        for k, tex in (("colour", col), ("orm", orm), ("normal", nrm)):
            out[k].append(C.Part(P, T, uv, tex, name))
    if not out["colour"]:
        raise ValueError(f"{path.name}: no triangles with a colour map (map_Kd) and UVs")
    return out


def load_scan(path: str | Path):
    """Maps of a scan file: .obj (+ .mtl) or .gltf/.glb."""
    path = Path(path)
    if path.suffix.lower() == ".obj":
        return load_obj_maps(path)
    from ..unified import materials as UM

    return UM.load_maps(path)


def uv_check(part, sample: int = 20000, seed: int = 0) -> dict:
    """Is the part's V flipped? A scan's UV seams split one surface point into two vertices with different UVs;
    both must read the same colour. Compared for the UVs as given and with V mirrored: the one with the smaller
    mean difference is the right one. ``flip`` is True when mirrored V agrees better; ``margin`` the ratio of the
    two differences (1 = no evidence: no seams, or a map the mirror does not change)."""
    import numpy as np

    W, wid = _weld(part.points)
    T = np.asarray(part.tris, np.int64).reshape(-1)
    uv = np.asarray(part.uv, np.float64)
    # corners (triangle vertices) grouped by welded point: points with several distinct UVs sit on a seam
    n_uv = {}
    pairs = []
    seen: dict[int, int] = {}
    for c in np.unique(T):
        w = int(wid[c])
        if w in seen:
            pairs.append((seen[w], int(c)))
        else:
            seen[w] = int(c)
    pairs = np.asarray(pairs, np.int64).reshape(-1, 2)
    del n_uv
    if len(pairs):
        d = np.abs(uv[pairs[:, 0]] - uv[pairs[:, 1]]).max(1)
        pairs = pairs[d > 1e-4]
    if len(pairs) < 20:
        return {"flip": False, "margin": 1.0, "seams": int(len(pairs))}
    rng = np.random.default_rng(seed)
    if len(pairs) > sample:
        pairs = pairs[rng.choice(len(pairs), sample, replace=False)]
    tex = np.asarray(part.texture)
    h, w, _ = tex.shape

    def read(u, v):
        x = np.clip(np.round((u % 1.0) * (w - 1)).astype(int), 0, w - 1)
        y = np.clip(np.round(np.clip(v, 0, 1) * (h - 1)).astype(int), 0, h - 1)
        return tex[y, x, :3].astype(np.float64)

    def diff(flip):
        a, b = uv[pairs[:, 0]].copy(), uv[pairs[:, 1]].copy()
        if flip:
            a[:, 1], b[:, 1] = 1.0 - a[:, 1], 1.0 - b[:, 1]
        return float(np.abs(read(a[:, 0], a[:, 1]) - read(b[:, 0], b[:, 1])).mean())

    d0, d1 = diff(False), diff(True)
    return {"flip": d1 < d0, "margin": float(max(d0, d1) / max(min(d0, d1), 1e-6)), "seams": int(len(pairs)),
            "diff_as_given": d0, "diff_flipped": d1}


def flip_v(maps: dict, flip: bool = True) -> dict:
    """The maps with every part's V mirrored."""
    import numpy as np

    if not flip:
        return maps
    out = {}
    for k, parts in maps.items():
        out[k] = []
        for pt in parts:
            uv = np.asarray(pt.uv, np.float64).copy()
            uv[:, 1] = 1.0 - uv[:, 1]
            out[k].append(replace(pt, uv=uv))
    return out


# -- the import -----------------------------------------------------------------------------------------------------
Y_UP_TO_Z_UP = ((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0))  # glTF and OBJ scans: Y up; face toward +Z -> -Y
CACHE_V = 1  # bump when the import's output changes
UV_FLIP_MARGIN = 3.0  # auto mirrors V only when the mirror makes the seams agree this many times better (Lee: 1.7, a wrong call)


def code_hash() -> str:
    """A short hash of the fit's code and constants: part of an import's cache key."""
    names = ("skin_grid", "skin_fit", "_main_patches", "_hair_patches", "_hood", "roughness_values", "smooth_part",
             "loop_subdivide", "vertex_normals", "_weld", "mean_edge", "srgb_to_lab", "_lin", "import_scan",
             "skin_colour")
    src = "".join(inspect.getsource(globals()[n]) for n in names)
    src += repr((HAIR_SRGB, HAIR_COST, HAIR_FIT_DE, HAIR_HOOD, HAIR_LEAST_CM2, HAIR_MIN_COV, EPI_W, SMOOTH_MM, BLOOD_W,
                 ROUGH_BASE, CACHE_V, COARSE, UV_FLIP_MARGIN))
    return hashlib.sha256(src.encode()).hexdigest()[:10]


def skin_colour(P):
    """sRGB 0..255 (n, 3) of skin values (n, 6): the layered model's colour."""
    import numpy as np
    from splatchar.family import skin_optics as SO

    P = np.asarray(P, np.float64)
    out = np.empty((len(P), 3))
    for i in range(0, len(P), 20000):
        out[i : i + 20000] = SO.lab_to_srgb(SO.lab(P[i : i + 20000]))
    return np.clip(out * (255.0 if out.max() <= 1.5 else 1.0), 0, 255)  # ty: ignore[invalid-argument-type]


def import_scan(maps: dict, cell_mm: float = 0.2, face: bool = True, flip: str = "auto", subdiv: int | None = None,
                scale: float = 1.0, log=print):
    """A scan's maps (:func:`load_scan`) as one brick store of biophysical skin: tiles ``normal`` (bc5), ``colour``
    (bc7, the scan's own colour for the real-time view), ``skin_epi`` + ``skin_derm`` (f16 physical melanin, eumelanin,
    epidermis, blood, oxygenation, scatter) and ``roughmetal`` (bc5), Z up, metres (``scale`` turns the file's units
    into metres). ``flip``: "auto" (:func:`uv_check` decides), "on" or "off". ``subdiv``: Loop steps for coarse
    scans (default one while the mean edge is over 2.5 mm). The store carries ``hair_cov`` = (root points, cover,
    skin area a sample) for hair growth, and ``scan_info`` (what was found)."""
    import numpy as np
    from ..character import stores as S
    from ..unified import bricks as B
    from ..unified import materials as UM
    from ..unified.colour_quality import raster
    from splatchar.family import skin_optics as SO

    R = np.asarray(Y_UP_TO_Z_UP) * float(scale)
    turned: dict[str, list] = {}
    for k, parts in maps.items():
        turned[k] = [replace(pt, points=np.asarray(pt.points, np.float64) @ R.T,
                             normals=None if pt.normals is None else np.asarray(pt.normals, np.float64) @
                             np.asarray(Y_UP_TO_Z_UP).T, tangents=None) for pt in parts]
    info: dict = {"flip": flip}
    uvc = uv_check(maps["colour"][0])
    info["uv_check"] = uvc
    do_flip = {"on": True, "off": False}.get(flip, bool(uvc["flip"]) if uvc["margin"] >= UV_FLIP_MARGIN else False)
    info["flipped_v"] = do_flip
    log(f"scan UVs: {uvc['seams']} seam pairs, as given {uvc.get('diff_as_given', 0):.1f} vs mirrored "
        f"{uvc.get('diff_flipped', 0):.1f} grey levels apart (x{uvc['margin']:.1f}); V {'mirrored' if do_flip else 'kept'}")
    turned = flip_v(turned, do_flip)
    edge = mean_edge(turned["colour"][0])
    levels = subdiv if subdiv is not None else (1 if edge > 2.5e-3 else 0)
    turned = {k: [smooth_part(pt, levels) for pt in parts] for k, parts in turned.items()}
    log(f"scan mesh: mean edge {edge * 1e3:.2f} mm, {levels} Loop step(s), {len(turned['colour'][0].tris):,} triangles")
    t = UM.C.texel_size(turned["colour"])
    r = 8
    step = cell_mm * 1e-3 * B.BRICK / (t * r)
    cell = step * t * r / B.BRICK
    st = UM.part_store(turned["colour"][0], cell, name="scan")
    origin = st.origin
    log(f"scan store: cell {cell * 1e3:.3f} mm, {len(st.levels[0]):,} bricks")
    for name, codec, enc in (("normal", "bc5", "normal-axis"), ("colour", "bc7", "srgb")):
        src = turned[name][0]
        P, D, V, T, W = raster([src], step * t / 2, origin, where=True)
        if name == "normal":
            V = UM.facing_normals(src, T, W, V, D.astype(np.int64) % 6, enc)
        st.bake_tiles(B.TileChannel(name, codec, r, enc, (128.0, 128.0, 255.0) if name == "normal" else
                                    (128.0, 128.0, 128.0)), P.astype(np.float64) + origin, D.astype(np.int64) % 6, V)
    P, D, V = raster([turned["colour"][0]], step * t / 2, origin)
    fit, cov = skin_fit(V, log, pts=P)
    sk = SO.Skin()
    chs = S.skin_channels(sk, "f16", r)
    pts = P.astype(np.float64) + origin
    f = D.astype(np.int64) % 6
    st.bake_tiles(chs["skin_epi"], pts, f, fit[:, [0, 1, 4]])
    st.bake_tiles(chs["skin_derm"], pts, f, fit[:, [2, 3, 5]])
    from dataclasses import replace as _rp

    _p2, _d2, NV = raster([_rp(turned["colour"][0], texture=turned["normal"][0].texture)], step * t / 2, origin)
    nose = pts[np.argmin(pts[:, 1])] if face else None
    rough = roughness_values(pts, fit, cov, nose, NV, face=face)
    st.bake_tiles(B.TileChannel("roughmetal", "bc5", r, "linear", (ROUGH_BASE * 255, 0.0, 0.0)), pts, f,
                  np.c_[rough * 255.0, np.zeros(len(rough))])
    keep = (cov >= 0.12) & (_hood(pts, cov, 1.5e-3) >= HAIR_HOOD)
    cp = turned["colour"][0]
    tv = np.asarray(cp.points)[np.asarray(cp.tris)]
    area = 0.5 * np.linalg.norm(np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0]), axis=1).sum()
    st.hair_cov = (pts[keep], cov[keep], float(area / len(cov)))
    info.update(hair_share=float(keep.mean()), thin_share=float((fit[:, 4] < 0.03).mean()),
                melanin_median=float(np.median(fit[:, 0])), blood_median=float(np.median(fit[:, 2])))
    info.update(face=bool(face), eye_c=None if nose is None else [float(v) for v in nose + np.array([0.0, 0.025, 0.035])])
    st.scan_info = info
    st.scan_mesh = (np.asarray(cp.points), np.asarray(cp.tris))  # the smoothed surface the store was baked from
    return st


HAIR_FILE = "hair_cov.npz"
INFO_FILE = "scan_info.json"


def save_scan(st, folder: Path) -> None:
    """``st`` (from :func:`import_scan`) saved as a brick store folder plus its hair roots and what the import found."""
    import json

    import numpy as np
    from ..unified import bricks as B

    B.save(st, folder)
    hc = getattr(st, "hair_cov", None)
    if hc is not None:
        np.savez(folder / HAIR_FILE, p=hc[0], c=hc[1], mean=hc[2])
    (folder / INFO_FILE).write_text(json.dumps(getattr(st, "scan_info", {})))


def open_scan(folder: Path):
    """A saved scan store with its hair roots and info attached."""
    import json

    import numpy as np
    from ..unified import bricks as B

    st = B.open_store(folder)
    if (folder / HAIR_FILE).is_file():
        z = np.load(folder / HAIR_FILE)
        st.hair_cov = (z["p"], z["c"], float(z["mean"]))  # ty: ignore[missing-attribute]
    if (folder / INFO_FILE).is_file():
        st.scan_info = json.loads((folder / INFO_FILE).read_text())  # ty: ignore[missing-attribute]
    return st


def is_scan_skin(st) -> bool:
    return "skin_epi" in getattr(st, "tile_channels", {}) and "skin_derm" in st.tile_channels


# -- editing the skin -----------------------------------------------------------------------------------------------
NEUTRAL = {"tan": 0.0, "flush": 0.0, "age": 0.0, "gloss": 0.0, "hair": 1.0}


def adjust_values(P, rough, brick_noise, tan=0.0, flush=0.0, age=0.0, gloss=0.0):
    """Skin values P (n, 6: melanin, eumelanin, epidermis_mm... in the store's tile order is handled by the caller;
    here columns are melanin, eumelanin, blood, oxygenation, epidermis_mm, scatter) and roughness (n,) after tan
    (-1..1: melanin up and a little more eumelanin and epidermis, or less), flush (-1..1: blood and oxygenation),
    age (0..1: thinner epidermis, less blood, patchy melanin, rougher) and gloss (-1..1: smoother skin up).
    ``brick_noise`` (n,): standard normal numbers, one per brick, for the age patches."""
    import numpy as np

    P = np.array(P, np.float64)
    r = np.array(rough, np.float64)
    if tan:
        P[:, 0] *= np.exp(1.2 * tan)
        P[:, 1] = np.clip(P[:, 1] + 0.3 * tan * (1.0 - P[:, 1]) if tan > 0 else P[:, 1] + 0.3 * tan * P[:, 1], 0.0, 1.0)
        P[:, 4] *= 1.0 + 0.25 * tan
    if flush:
        P[:, 2] *= np.exp(0.9 * flush)
        P[:, 3] = np.clip(P[:, 3] + 0.15 * flush, 0.5, 1.0)
    if age:
        thin = P[:, 4] > 0.03  # lips already have a thin epidermis
        P[thin, 4] *= 1.0 - 0.35 * age
        P[:, 2] *= 1.0 - 0.3 * age
        P[:, 0] *= np.exp(0.15 * age * np.clip(brick_noise, -2.0, 2.0))  # gentle patches: 0.3 speckled a neck too hard
        r += 0.1 * age
    if gloss:
        r *= np.exp(-0.6 * gloss)
    P[:, 0] = np.clip(P[:, 0], 0.003, 0.5)
    P[:, 2] = np.clip(P[:, 2], 0.001, 0.8)
    P[:, 4] = np.clip(P[:, 4], 0.008, 0.2)
    return P, np.clip(r, 0.08, 0.95)


def adjust_skin(st, tan=0.0, flush=0.0, age=0.0, gloss=0.0, hair=1.0, seed: int = 0):
    """A copy of scan store ``st`` with its skin tiles changed (see :func:`adjust_values`; ``hair`` scales the hair
    cover, 0 shaves). The input store is not touched. The ``colour`` tile (the scan's own colour, used where a viewer
    has no skin walk) is left as scanned: turning melanin and blood into colour for every texel costs the skin model's
    spectra (a head has millions: the first real run spent an hour there), and the skin tiles are what render."""
    import numpy as np
    from ..paint.surface import _copy_store

    if not is_scan_skin(st):
        raise ValueError("the field has no scanned skin (use Scan Skin Import)")
    out = _copy_store(st)
    if (tan, flush, age, gloss) == (0.0, 0.0, 0.0, 0.0):  # tiles unchanged: only the hair scale (cheap)
        return _with_hair(out, st, hair, tan, flush, age, gloss)
    ch_e, ch_d, ch_r = (out.tile_channels[k] for k in ("skin_epi", "skin_derm", "roughmetal"))
    bi, f, te = out.tile_texels("skin_epi")
    _bi, _f, td = out.tile_texels("skin_derm")
    _bi, _f, tr = out.tile_texels("roughmetal")
    n, k2 = te.shape[0], te.shape[1]
    P = np.stack([te[..., 0], te[..., 1], td[..., 0], td[..., 1], te[..., 2], td[..., 2]], -1).reshape(-1, 6)
    rough = (tr[..., 0].reshape(-1)) / 255.0
    rng = np.random.default_rng(seed)
    per_brick = rng.standard_normal(int(bi.max()) + 1 if len(bi) else 1)
    noise = np.repeat(per_brick[bi], k2)
    P2, r2 = adjust_values(P, rough, noise, tan, flush, age, gloss)
    new_e = np.stack([P2[:, 0], P2[:, 1], P2[:, 4]], -1).reshape(n, k2, 3).astype(np.float32)
    new_d = np.stack([P2[:, 2], P2[:, 3], P2[:, 5]], -1).reshape(n, k2, 3).astype(np.float32)
    new_r = tr.copy()
    new_r[..., 0] = (r2 * 255.0).reshape(n, k2)
    out.put_texels(ch_e, bi, f, new_e)
    out.put_texels(ch_d, bi, f, new_d)
    out.put_texels(ch_r, bi, f, new_r)
    return _with_hair(out, st, hair, tan, flush, age, gloss)


def _with_hair(out, st, hair, tan, flush, age, gloss):
    import numpy as np

    hc = getattr(st, "hair_cov", None)
    if hc is not None:
        c = np.clip(hc[1] * float(hair), 0.0, 1.0)
        keep = c >= 0.12
        out.hair_cov = (hc[0][keep], c[keep], hc[2])
    out.scan_info = dict(getattr(st, "scan_info", {}), adjusted={"tan": tan, "flush": flush, "age": age,
                                                              "gloss": gloss, "hair": hair})
    return out


def hair_plan(hair_cov, eye_c=None, brows: bool = False, seed: int = 0) -> list[dict]:
    """Where hair grows, from a store's ``hair_cov`` (root points, cover, skin area a sample): stubble everywhere
    (0.6-1.6 mm, lifted and lying downwards) and, with ``brows`` and ``eye_c`` (between the eyes), brows in the band
    above the eyes (5-9 mm, lying outwards). Roots are drawn in proportion to cover, as many as make the hairs' own
    area cover that share of the skin, at most 60000 a kind. Each entry: name, roots (n, 3), flow (3,) or (n, 3),
    length, radius_root, radius_tip, lift_deg. The renderer grows them (``orrunrender.strands.vellus(roots=...)``)."""
    import numpy as np

    if hair_cov is None or len(hair_cov[0]) == 0:
        return []
    p, c, a_s = hair_cov
    rng = np.random.default_rng(seed)
    zone = np.zeros(len(p), bool)
    if brows and eye_c is not None:
        d = p - np.asarray(eye_c)
        zone = (d[:, 2] > -0.004) & (d[:, 2] < 0.03) & (np.abs(d[:, 0]) < 0.065) & (d[:, 1] < 0.02)
    kinds = [("stubble", ~zone, (0.6e-3, 1.6e-3), 50e-6, 30e-6, 35.0, np.array([0.0, 0.0, -1.0]))]
    if zone.any():
        kinds.append(("brows", zone, (5e-3, 9e-3), 35e-6, 15e-6, 12.0, None))  # ty: ignore[invalid-argument-type]
    out = []
    for name, sel, length, r0, r1, lift, flow in kinds:
        idx = np.nonzero(sel)[0]
        if len(idx) == 0:
            continue
        hair_area = float(c[idx].sum() * a_s)
        n = int(min(hair_area / (np.mean(length) * (r0 + r1)), 1.5e6 * len(idx) * a_s, 60000))
        if n < 10:
            continue
        pick = rng.choice(idx, n, p=c[idx] / c[idx].sum())
        roots = p[pick] + rng.normal(scale=0.5 * np.sqrt(a_s), size=(n, 3))
        fl = flow if flow is not None else np.c_[np.sign(p[pick, 0] - np.asarray(eye_c)[0]), np.zeros(n),
                                                  np.full(n, 0.3)]
        out.append({"name": name, "roots": roots, "flow": fl, "length": length, "radius_root": r0, "radius_tip": r1,
                    "lift_deg": lift, "seed": seed + len(out)})
    return out

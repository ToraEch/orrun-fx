# SPDX-License-Identifier: GPL-3.0-or-later
"""Fit relightable material onto skin splats from images.

Inputs are captures: images of the character with known cameras, each with known
lighting (a flat-lit or light-stage capture, a synthetic render) or unknown
lighting (casual photos, AI-made views). The splat geometry is fixed: the skin
is already bound. What is fitted per splat:

- albedo (linear ACEScg), always;
- roughness and specular, when some captures have directional lights, because
  only highlights reveal them;
- a shading normal, by photometric stereo, when a splat is seen under at least
  four different directional lights;
- the lighting of every capture whose lighting is unknown, as SH.

Colour is separated from lighting by construction: the renderer is
``image = W (albedo * D + S)`` with D and S from the known or estimated lighting
and the skin normals, so whatever the lighting explains does not end up in the
albedo. With every capture's lighting unknown there is a global ambiguity
(brighter skin in dimmer light, or a tinted light on grey skin). It is fixed by
``albedo_reference``, the expected mean albedo (a grey card or a skin swatch
measured in the capture), and by assuming the light's average colour is neutral.

Splats no camera sees get their albedo from their neighbours (a smoothness term
over splats that share body points) and a weak pull to ``albedo_prior``.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..splats import SplatSet
from .camera import Camera
from .color import ACESCG_LUMA, COLORSPACES, luminance, read_image
from .lighting import COSINE_LOBE, SH_BAND, Lighting, sh_basis
from .raster import SplatRaster
from .render import SplatView, rasterize_view, shading_basis, splat_view, view_dirs
from .shading import F0_SCALE, env_brdf

SKIN_PRIOR = np.array([0.42, 0.30, 0.24])  # mid skin tone, linear ACEScg; only a weak prior
ROUGH_GRID = np.linspace(0.15, 0.85, 8)
SPEC_GRID = np.linspace(0.1, 1.0, 6)


@dataclass
class Capture:
    image: np.ndarray  # (H, W, 3) linear ACEScg
    camera: Camera
    lighting: Lighting | None = None  # None = unknown, estimated as SH
    mask: np.ndarray | None = None  # (H, W) weight 0..1; None = every pixel
    background: np.ndarray = field(default_factory=lambda: np.zeros(3))
    posed_points: np.ndarray | None = None  # body points or sheet particles in this capture's pose; None = rest
    name: str = ""
    posed_normals: np.ndarray | None = None  # sheet particles' field normals in that pose (sheet binding)


@dataclass
class FitOptions:
    iterations: int = 4
    smooth: float = 0.05  # albedo smoothness, relative to the data term
    prior_weight: float = 1e-3
    albedo_prior: np.ndarray = field(default_factory=lambda: SKIN_PRIOR.copy())
    albedo_reference: np.ndarray | None = None  # fixes the gauge when no lighting is known
    fit_material: bool = True  # roughness and specular, if any capture has suns
    fit_normals: bool = True  # photometric stereo, if enough sun directions
    max_normal_tilt_deg: float = 35.0
    cg_iterations: int = 200
    sun_candidates: int = 96  # directions tried for one sun in unknown lighting; 0 = SH only
    shared_lighting: bool = True  # captures with unknown lighting share one environment


@dataclass
class _View:
    cap: Capture
    sv: SplatView
    r: SplatRaster
    target: np.ndarray  # (P, 3) image minus background, flattened
    weight: np.ndarray  # (P,) pixel weights
    lighting: Lighting


# ---------------------------------------------------------------- linear algebra helpers
def _point_laplacian(groups: np.ndarray, n_points: int):
    """L x = sum over the splat's K nodes (body points or sheet particles) of
    (x_i - mean of x over splats on that node)."""
    tris = np.asarray(groups, np.int64)
    K = tris.shape[1]
    flat = tris.ravel()
    count = np.maximum(np.bincount(flat, minlength=n_points), 1)

    def L(x):
        x2 = x if x.ndim == 2 else x[:, None]
        means = np.stack(
            [np.bincount(flat, np.repeat(x2[:, c], K), minlength=n_points) for c in range(x2.shape[1])], -1
        )
        means /= count[:, None]
        out = K * x2 - means[tris].sum(1)
        return out if x.ndim == 2 else out[:, 0]

    return L


def _cg(A, b, x0, iters: int, tol: float = 1e-8):
    x = x0.copy()
    r = b - A(x)
    p = r.copy()
    rs = (r * r).sum()
    b2 = max((b * b).sum(), 1e-30)
    for _ in range(iters):
        Ap = A(p)
        alpha = rs / max((p * Ap).sum(), 1e-30)
        x += alpha * p
        r -= alpha * Ap
        rs_new = (r * r).sum()
        if rs_new < tol * tol * b2:
            break
        p = r + (rs_new / rs) * p
        rs = rs_new
    return x


# ---------------------------------------------------------------- stages
def _solve_albedo(views, s, rough, spec, opts, L, albedo0):
    N = len(s)
    DS = [shading_basis(v.cap.camera, v.sv, rough, spec, v.lighting) for v in views]
    out = np.empty((N, 3))
    # data-term scale per splat, to make the regulariser weights scale-free
    diag = np.zeros(N)
    for v, (D, _S) in zip(views, DS, strict=True):
        cover = v.r.apply_t(v.weight * v.r.apply(np.ones(N)))
        diag += (D**2).mean(1) * cover
    lam = opts.smooth * max(np.median(diag[diag > 0]) if (diag > 0).any() else 1.0, 1e-12)
    mu = opts.prior_weight * lam / max(opts.smooth, 1e-12)
    for c in range(3):

        def A(x, c=c):
            y = lam * L(x) + mu * x
            for v, (D, _S) in zip(views, DS, strict=True):
                y += D[:, c] * v.r.apply_t(v.weight * v.r.apply(D[:, c] * x))
            return y

        b = mu * np.full(N, opts.albedo_prior[c])
        for v, (D, S) in zip(views, DS, strict=True):
            resid = v.target[:, c] - v.r.apply(S[:, c])
            b += D[:, c] * v.r.apply_t(v.weight * resid)
        out[:, c] = _cg(A, b, albedo0[:, c], opts.cg_iterations)
    return np.clip(out, 0.0, 1.0), diag


def _fibonacci_sphere(n: int) -> np.ndarray:
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    r = np.sqrt(1 - z * z)
    th = np.pi * (1 + 5**0.5) * i
    return np.stack([r * np.cos(th), r * np.sin(th), z], -1)


def _estimate_lighting(
    vs: list[_View], albedo: np.ndarray, rough=0.45, spec=0.5, ridge_scale: float = 0.1, sun_candidates: int = 0
) -> Lighting:
    """One SH environment, and optionally one sun, that best explain the given views.

    Weighted linear least squares on the SH (diffuse and environment specular are
    both linear in it). For the sun, each candidate direction on a sphere is tried
    with its own linear solve and the best is kept if it explains clearly more.
    Several views from different sides pin the environment down; a single view
    cannot tell brighter light from light coming from the camera side, so a small
    ridge pulls toward soft, even light."""
    cols_all: list[list[np.ndarray]] = [[], [], []]  # per channel, per view: (P, 9)
    sun_info = []
    tgt = [[], [], []]
    wts = []
    for v in vs:
        vd = view_dirs(v.cap.camera, v.sv.means)
        n = np.where((np.einsum("ni,ni->n", v.sv.normals, vd) < 0)[:, None], -v.sv.normals, v.sv.normals)
        Y = sh_basis(n) * COSINE_LOBE[SH_BAND] / np.pi  # (N, 9)
        # environment specular is linear in the SH too (see shading.shading_terms)
        nv = np.clip(np.einsum("ni,ni->n", n, vd), 1e-4, 1.0)
        refl = 2 * nv[:, None] * n - vd
        rr = np.broadcast_to(np.asarray(rough, np.float64), nv.shape)
        sp = np.broadcast_to(np.asarray(spec, np.float64), nv.shape)
        scale, bias = env_brdf(rr, nv)
        fs = F0_SCALE * sp * scale + bias
        Ys = sh_basis(refl) * np.exp(-(SH_BAND**2) * 2.0 * rr[:, None] ** 2) * fs[:, None]
        keep = v.weight > 0
        for c in range(3):
            cols_all[c].append(np.stack([v.r.apply(albedo[:, c] * Y[:, k] + Ys[:, k]) for k in range(9)], -1)[keep])
            tgt[c].append(v.target[keep, c])
        wts.append(v.weight[keep])
        sun_info.append((v, n, vd, rr, sp, keep))
    C = [np.concatenate(cols_all[c]) for c in range(3)]
    T = [np.concatenate(tgt[c]) for c in range(3)]
    Wt = np.concatenate(wts)
    ridge = np.array([0, 1, 1, 1, 4, 4, 4, 4, 4]) * 0.02 * ridge_scale

    def solve(extra=None):
        sh = np.zeros((9, 3))
        sun = np.zeros(3)
        err = 0.0
        for c in range(3):
            A = C[c] if extra is None else np.concatenate([C[c], extra[c][:, None]], 1)
            AtA = A.T @ (A * Wt[:, None])
            reg = np.r_[ridge, 0.0][: A.shape[1]] * max(AtA[0, 0], 1e-12)
            x = np.linalg.solve(AtA + np.diag(reg) + 1e-12 * np.eye(A.shape[1]), A.T @ (T[c] * Wt))
            if extra is not None and x[-1] < 0:
                return None, None, np.inf
            sh[:, c] = x[:9]
            if extra is not None:
                sun[c] = x[9]
            err += float((((A @ x) - T[c]) ** 2 * Wt).sum())
        return sh, sun, err

    sh, _, err0 = solve()
    best = (sh, None, err0)
    if sun_candidates:
        from .shading import ggx_specular

        for d in _fibonacci_sphere(sun_candidates):
            extra = [[], [], []]
            for v, n, vd, rr, sp, keep in sun_info:
                diff = np.maximum(n @ d, 0) / np.pi
                spc = ggx_specular(n, vd, d, rr, F0_SCALE * sp)
                for c in range(3):
                    extra[c].append(v.r.apply(albedo[:, c] * diff + spc)[keep])
            sh_d, sun_d, err = solve([np.concatenate(e) for e in extra])
            if err < best[2]:
                best = (sh_d, (d, sun_d), err)
        if best[1] is not None and best[2] > 0.85 * err0:  # a sun must explain clearly more
            best = (sh, None, err0)
    from .lighting import Sun

    suns = [] if best[1] is None else [Sun(best[1][0], best[1][1])]
    return Lighting(best[0], suns, "estimated")


def _splat_targets(views, N, min_facing: float = 0.3):
    """Per view, the coverage-weighted mean pixel colour under each splat, and the coverage.
    Splats seen edge-on or from behind (open edges, the inside of a fold) get no coverage."""
    out = []
    for v in views:
        facing = np.einsum("ni,ni->n", v.sv.tri_frames[:, :, 2], view_dirs(v.cap.camera, v.sv.means))
        cov = v.r.apply_t(v.weight) * (facing > min_facing)
        t = v.r.apply_t(v.weight[:, None] * v.target) / np.maximum(cov, 1e-12)[:, None]
        out.append((t, cov))
    return out


def _fit_material(views, s, albedo, rough, spec, L, min_cover: float = 0.5):
    """Roughness and specular per splat by grid search against the full image residual.

    Every combination is tried on all splats at once; each pixel's squared residual
    is shared back to the splats that drew it (W^T), and each splat keeps the
    combination with the smallest share. Albedo stays fixed (flat-lit captures pin
    it); the outer loop alternates the two."""
    vs = [v for v in views if v.lighting.suns]
    if not vs:
        return rough, spec, 0
    N = len(s)
    cover = sum(v.r.apply_t(v.weight) for v in vs)
    best = np.full(N, np.inf)
    br, bs = rough.copy(), spec.copy()
    for r in ROUGH_GRID:
        for sp in SPEC_GRID:
            err = np.zeros(N)
            for v in vs:
                D, S = shading_basis(v.cap.camera, v.sv, r, sp, v.lighting)
                res = ((v.r.apply(albedo * D + S) - v.target) ** 2).sum(1) * v.weight
                err += v.r.apply_t(res)
            err /= np.maximum(cover, 1e-12)
            better = err < best
            best = np.where(better, err, best)
            br = np.where(better, r, br)
            bs = np.where(better, sp, bs)
    seen = cover > min_cover
    br, bs = np.where(seen, br, rough), np.where(seen, bs, spec)
    # material varies slowly over skin: smooth over neighbouring splats
    for _ in range(3):
        br = br - 0.15 * L(br)
        bs = bs - 0.15 * L(bs)
    return np.clip(br, 0.05, 1), np.clip(bs, 0, 1), int(seen.sum())


def _fit_normals(views, s, albedo, rough, spec, max_tilt_deg):
    """Photometric stereo per splat in its triangle frame: y_c - rho * amb_c = b . g_c / pi,
    with rho the fitted albedo luminance; the normal is b / |b|."""
    lit = [v for v in views if v.lighting.suns]
    N = len(s)
    if len(lit) < 4:
        return None, 0
    rho = luminance(albedo)
    rows, ys, ws = [], [], []
    tg = _splat_targets(lit, N)
    for v, (t, cov) in zip(lit, tg, strict=True):
        _D, S = shading_basis(v.cap.camera, v.sv, rough, spec, v.lighting)
        y = luminance(np.clip(t - S, 0, None))
        g = np.zeros((N, 3))
        geo = v.sv.tri_frames[:, :, 2]
        ok = np.ones(N, bool)
        for sun in v.lighting.suns:
            ndl = geo @ sun.direction
            ok &= (ndl > 0.25) | (ndl < -0.6)  # no splat near a shadow terminator
            g += np.outer(ndl > 0, luminance(sun.irradiance) * sun.direction)
        lum_sh = v.lighting.sh @ ACESCG_LUMA
        g += (2 * np.pi / 3) * 0.488603 * np.array([lum_sh[3], lum_sh[1], lum_sh[2]])
        amb = 0.282095 * lum_sh[0]  # DC irradiance / pi
        g_local = np.einsum("nji,nj->ni", v.sv.tri_frames, g) / np.pi  # into each triangle's frame
        rows.append(g_local)
        ys.append(y - rho * amb)
        ws.append(cov * ok)
    Rw = np.stack(rows, 1)  # (N, C, 3)
    Y = np.stack(ys, 1)
    W = np.stack(ws, 1)
    AtA = np.einsum("nc,nci,ncj->nij", W, Rw, Rw) + 1e-9 * np.eye(3)
    Atb = np.einsum("nc,nci,nc->ni", W, Rw, Y)
    usable = (W > 1e-3).sum(1) >= 4
    # condition: the light directions a splat saw must span 3D
    usable &= np.linalg.cond(AtA) < 1e3
    b = np.linalg.solve(AtA, Atb[..., None])[..., 0]
    nb = np.linalg.norm(b, axis=1)
    usable &= nb > 1e-6
    # the base is the splat's shading normal before fitting (geometry detail kept at binding, or z)
    base = np.tile([0.0, 0, 1], (N, 1)) if s.normal is None else np.asarray(s.normal, np.float64)
    base = base / np.linalg.norm(base, axis=1, keepdims=True)
    n = np.where(usable[:, None], b / np.maximum(nb, 1e-12)[:, None], base)
    # limit the tilt from the base normal (detail, not geometry)
    cosmax = np.cos(np.radians(max_tilt_deg))
    c = np.einsum("ni,ni->n", n, base)
    tilt_ok = c >= cosmax
    side = n - c[:, None] * base
    side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-12)
    capped = cosmax * base + np.sqrt(1 - cosmax**2) * side
    n = np.where(tilt_ok[:, None], n, capped)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    return np.where(usable[:, None], n, base), int(usable.sum())


# ---------------------------------------------------------------- main entry
def binding_view(rest_points: np.ndarray, posed_points: np.ndarray | None, s: SplatSet) -> SplatView:
    """Triangle-binding geometry for fitting (no wrinkles)."""
    return splat_view(rest_points, posed_points, s, wrinkles=False, fade_compression=posed_points is not None)


def fit_appearance(
    rest_points: np.ndarray,
    s,
    captures: list[Capture],
    opts: FitOptions | None = None,
    view_fn=None,
    sheet=None,
) -> tuple[object, dict]:
    """Fit albedo (and roughness, specular, normals where the captures allow) onto
    splats. Returns (new splats of the same kind, report).

    The fit only needs each splat's posed placement, shape and local frame per capture
    (a ``SplatView``), not how splats are bound. ``rest_points`` are the nodes the splats
    hang from (body points, or sheet particles for sheet-bound splats, which also need
    ``sheet``). ``view_fn(posed_points, posed_normals, splats)`` can replace the default
    geometry; fitted normals are stored in the binding's local frame."""
    from .bindings import make_view_fn, neighbour_groups

    opts = opts or FitOptions()
    view_fn = view_fn or make_view_fn(rest_points, sheet)
    N = len(s)
    rough = np.full(N, 0.45) if s.roughness is None else np.asarray(s.roughness, np.float64).copy()
    spec = np.full(N, 0.5) if s.specular is None else np.asarray(s.specular, np.float64).copy()
    work = dataclasses.replace(s, normal=None if s.normal is None else np.asarray(s.normal).copy())
    L = _point_laplacian(neighbour_groups(s), len(rest_points))
    known = [c.lighting is not None for c in captures]
    views: list[_View] = []
    for c in captures:
        sv = view_fn(c.posed_points, c.posed_normals, work)
        r = rasterize_view(c.camera, sv)
        img = c.image.reshape(-1, 3)
        target = img - (1 - r.apply(np.ones(N)))[:, None] * np.asarray(c.background, np.float64)
        w = np.ones(len(img)) if c.mask is None else np.asarray(c.mask, np.float64).ravel()
        # unknown lighting starts flat, scaled so the prior albedo matches the image
        lt = c.lighting
        if lt is None:
            covered = r.apply(np.ones(N)) > 0.5
            k = img[covered].mean(0) / opts.albedo_prior if covered.any() else np.ones(3)
            from .lighting import flat

            lt = flat(1.0).scaled(k)
        views.append(_View(c, sv, r, target, w, lt))
    albedo = np.tile(opts.albedo_prior, (N, 1)).astype(np.float64)
    report: dict = {"captures": len(captures), "unknown_lighting": int(sum(not k for k in known)), "splats": N}
    n_mat = n_nrm = 0
    for it in range(opts.iterations):
        albedo, diag = _solve_albedo(views, work, rough, spec, opts, L, albedo)
        if not all(known):
            unknown = [v for v, k in zip(views, known, strict=True) if not k]
            if opts.shared_lighting:
                lt = _estimate_lighting(unknown, albedo, rough, spec, sun_candidates=opts.sun_candidates)
                for v in unknown:
                    v.lighting = lt
            else:
                for v in unknown:
                    v.lighting = _estimate_lighting([v], albedo, rough, spec, sun_candidates=opts.sun_candidates)
            if not any(known):
                albedo, views = _fix_gauge(albedo, views, diag, opts)
        if opts.fit_material and it < opts.iterations - 1:
            rough, spec, n_mat = _fit_material(views, work, albedo, rough, spec, L)
            if opts.fit_normals:
                nrm, n_nrm = _fit_normals(views, work, albedo, rough, spec, opts.max_normal_tilt_deg)
                if nrm is not None:
                    work.normal = nrm
                    for v in views:  # shading normals changed: recompute view data
                        v.sv = view_fn(v.cap.posed_points, v.cap.posed_normals, work)
    albedo, diag = _solve_albedo(views, work, rough, spec, opts, L, albedo)
    if not any(known):
        albedo, views = _fix_gauge(albedo, views, diag, opts)
    work.albedo, work.roughness, work.specular = albedo, rough, spec
    # report: re-render error and how much of the skin was seen
    psnr = []
    for v in views:
        D, S = shading_basis(v.cap.camera, v.sv, rough, spec, v.lighting)
        pred = v.r.apply(albedo * D + S)
        err = ((pred - v.target) ** 2 * v.weight[:, None]).sum() / max(3 * v.weight.sum(), 1)
        psnr.append(float(-10 * np.log10(max(err, 1e-12))))
    seen = diag > 1e-3 * max(np.median(diag[diag > 0]) if (diag > 0).any() else 1, 1e-12)
    report.update(
        {
            "psnr_db": [round(p, 2) for p in psnr],
            "splats_seen": int(seen.sum()),
            "splats_filled_from_neighbours": int((~seen).sum()),
            "material_fitted": int(n_mat),
            "normals_fitted": int(n_nrm),
            "estimated_lighting": [v.lighting.to_json() for v, k in zip(views, known, strict=True) if not k],
            "shading_leak": shading_leak(
                rest_points, work, [v.lighting for v in views], seen, view_fn(None, None, work)
            ),
        }
    )
    return work, report


def _fix_gauge(albedo, views, diag, opts):
    """With no known lighting: neutral average light colour and a set mean albedo."""
    seen = diag > 0
    if not seen.any():
        return albedo, views
    dc = np.mean([v.lighting.sh[0] for v in views], 0)
    tint = dc / max(dc @ ACESCG_LUMA, 1e-12)  # light colour, luminance 1
    albedo = albedo * tint
    ref = opts.albedo_reference if opts.albedo_reference is not None else opts.albedo_prior
    k = luminance(np.asarray(ref)) / max(luminance(albedo[seen]).mean(), 1e-12)
    if opts.albedo_reference is not None:  # a measured reference fixes the colour too
        k = np.asarray(ref) / np.maximum(albedo[seen].mean(0), 1e-12)
    albedo = np.clip(albedo * k, 0, 1)
    for v in views:
        v.lighting = v.lighting.scaled(1 / (tint * k))
    return albedo, views


def shading_leak(
    rest_points, s: SplatSet, lightings: list[Lighting], seen=None, view: SplatView | None = None
) -> float:
    """How much lighting is baked into the albedo: the largest |correlation| between albedo
    luminance and n . l for the dominant direction of each capture's light. Near 0 is
    clean; above about 0.3 the albedo still follows the light."""
    sv = view or splat_view(rest_points, None, s, wrinkles=False, fade_compression=False)
    lum = luminance(s.albedo)
    if seen is not None:
        lum, nrm = lum[seen], sv.normals[seen]
    else:
        nrm = sv.normals
    if len(lum) < 3 or lum.std() < 1e-9:
        return 0.0
    out = 0.0
    for lt in lightings:
        ndl = nrm @ lt.dominant_direction()
        if ndl.std() < 1e-9:
            continue
        out = max(out, abs(float(np.corrcoef(lum, ndl)[0, 1])))
    return round(out, 4)


# ---------------------------------------------------------------- capture folders
def load_captures(folder: str | Path, character=None) -> list[Capture]:
    """Read ``captures.json`` from a folder::

        {"colorspace": "srgb", "background": [0, 0, 0],
         "captures": [{"image": "front.png", "camera": {...}, "lighting": "flat" | {...} | null,
                       "mask": "front_mask.png" | null, "pose": {"lowerarm01.L": [0, -90, 0]} | null}]}

    Lighting null means unknown (estimated). A pose needs the character to pose its skin:
    field-riding (sheet) skin goes through the flesh solver, once per distinct pose."""
    from .bindings import posed_nodes

    folder = Path(folder)
    data = json.loads((folder / "captures.json").read_text(encoding="utf-8"))
    cs = data.get("colorspace")
    if cs is not None and cs not in COLORSPACES:
        raise ValueError(f"unknown colour space {cs!r}")
    out = []
    poses: dict[str, tuple] = {}
    for i, c in enumerate(data["captures"]):
        img = read_image(folder / c["image"], c.get("colorspace", cs))
        mask = None
        if c.get("mask"):
            from PIL import Image

            mask = np.asarray(Image.open(folder / c["mask"]).convert("L"), np.float64) / 255.0
        lt = None if c.get("lighting") is None else Lighting.from_spec(c["lighting"], folder)
        posed = posed_n = None
        if c.get("pose"):
            if character is None:
                raise ValueError("a capture has a pose: pass the character to pose its body")
            key = json.dumps(c["pose"], sort_keys=True)
            if key not in poses:
                poses[key] = posed_nodes(character, c["pose"])
            posed, posed_n = poses[key]
        out.append(
            Capture(
                img,
                Camera.from_json(c["camera"]),
                lt,
                mask,
                np.asarray(c.get("background", data.get("background", [0, 0, 0])), np.float64),
                posed,
                c.get("name", Path(c["image"]).stem or str(i)),
                posed_n,
            )
        )
    return out

"""Spectral colour (R2): CIE tables, RGB-to-spectrum uplift, emitter spectra, XYZ to RGB / ACEScg.

- Tables: CIE 1931 2-degree colour matching functions and the D65 illuminant, 360-830 nm in 1 nm steps
  (``data/cie.npz``, written by ``tools/export_cie_tables.py`` from Mitsuba 3's tables).
- Uplift: every RGB reflectance becomes a smooth spectrum ``s(t) = 0.5 + x / (2 sqrt(1 + x^2))`` with
  ``x = c0 t^2 + c1 t + c2`` and ``t = (lambda - 360) / 470``: the sigmoid-polynomial model of Jakob and
  Hanika (2019), also used by Mitsuba 3 and pbrt-v4. We fit the three coefficients per colour with
  Gauss-Newton so that the spectrum, lit by D65, gives back exactly that linear sRGB colour.
- Emitters: an RGB emission ``e`` becomes ``k * s(lambda) * D65(lambda) / N`` with ``k = 2 max(e)`` and
  ``s`` the uplift of ``e / k`` (Mitsuba's rule, so white light is D65 and the colours round-trip).
  ``N`` normalises D65 to luminance 1. A blackbody of temperature T (tungsten is CIE illuminant A,
  2856 K) is normalised the same way to luminance ``strength``.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

LAMBDA_MIN = 360.0
LAMBDA_MAX = 830.0
LAMBDA_RANGE = LAMBDA_MAX - LAMBDA_MIN

# linear Rec.709 / sRGB primaries, D65 white
XYZ_TO_SRGB = np.array([[3.2404542, -1.5371385, -0.4985314],
                        [-0.9692660, 1.8760108, 0.0415560],
                        [0.0556434, -0.2040259, 1.0572252]])
SRGB_TO_XYZ = np.linalg.inv(XYZ_TO_SRGB)
ACESCG_CHROMATICITIES = (0.713, 0.293, 0.165, 0.830, 0.128, 0.044, 0.32168, 0.33767)  # R, G, B, white (x, y)


def _xyz_to_rgb_matrix(chroma) -> np.ndarray:
    xr, yr, xg, yg, xb, yb, xw, yw = chroma
    p = np.array([[xr / yr, xg / yg, xb / yb], [1.0, 1.0, 1.0],
                  [(1 - xr - yr) / yr, (1 - xg - yg) / yg, (1 - xb - yb) / yb]])
    white = np.array([xw / yw, 1.0, (1 - xw - yw) / yw])
    return np.linalg.inv(p * np.linalg.solve(p, white))


def _bradford(src_xy, dst_xy) -> np.ndarray:
    b = np.array([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]])
    ws = np.array([src_xy[0] / src_xy[1], 1.0, (1 - src_xy[0] - src_xy[1]) / src_xy[1]])
    wd = np.array([dst_xy[0] / dst_xy[1], 1.0, (1 - dst_xy[0] - dst_xy[1]) / dst_xy[1]])
    return np.linalg.inv(b) @ np.diag((b @ wd) / (b @ ws)) @ b


# ACEScg (AP1 primaries, ACES white ~D60): XYZ (D65 white) -> Bradford to D60 -> AP1
XYZ_D65_TO_ACESCG = _xyz_to_rgb_matrix(ACESCG_CHROMATICITIES) @ _bradford((0.3127, 0.3290), (0.32168, 0.33767))
@lru_cache(maxsize=1)
def tables() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = np.load(Path(__file__).with_name("data") / "cie.npz")
    return d["wavelengths"], d["xyz"], d["d65"]


@lru_cache(maxsize=1)
def d65_norm() -> float:
    """1 / integral of D65 * ybar (1 nm steps): scales D65 to luminance 1."""
    _, xyz, d65 = tables()
    return float(1.0 / np.sum(d65 * xyz[:, 1]))


def sigmoid_poly(c: np.ndarray, lam: np.ndarray) -> np.ndarray:
    """Evaluate the uplift model. c: (..., 3); lam: wavelengths in nm (broadcast)."""
    t = (np.asarray(lam) - LAMBDA_MIN) / LAMBDA_RANGE
    x = (c[..., 0:1] * t + c[..., 1:2]) * t + c[..., 2:3]
    with np.errstate(over="ignore", invalid="ignore"):
        y = 0.5 + x / (2.0 * np.sqrt(1.0 + x * x))
    # c2 = +/- 1e6 marks exact white / black (the render kernels use the same rule)
    return np.where(c[..., 2:3] > 1e5, 1.0, np.where(c[..., 2:3] < -1e5, 0.0, y))


def reflectance_to_srgb(spec: np.ndarray) -> np.ndarray:
    """Linear sRGB of reflectance spectra (..., 471) lit by D65."""
    _, xyz, d65 = tables()
    w = xyz * d65[:, None] * d65_norm()
    return (spec @ w) @ XYZ_TO_SRGB.T


def uplift(rgb) -> np.ndarray:
    """Sigmoid-polynomial coefficients (n, 3) for linear sRGB reflectances (n, 3) in [0, 1].
    Pure black and pure white map to exact 0 and 1 spectra (c2 = -/+ 1e6)."""
    rgb = np.atleast_2d(np.asarray(rgb, dtype=np.float64))
    rgb = np.clip(rgb, 0.0, 1.0)
    lam, xyz, d65 = tables()
    t = (lam - LAMBDA_MIN) / LAMBDA_RANGE
    w = (xyz * d65[:, None] * d65_norm()) @ XYZ_TO_SRGB.T  # (471, 3): spectrum -> sRGB
    target = np.clip(rgb, 1e-6, 1 - 1e-6)
    basis = np.stack([t * t, t, np.ones_like(t)], axis=0)  # (3, 471)
    c = np.zeros((len(rgb), 3))
    # start from the grey of the right brightness: s = mean(target)
    m = target.mean(axis=1)
    c[:, 2] = (m - 0.5) * 2 / np.sqrt(np.maximum(1 - (2 * m - 1) ** 2, 1e-9))
    for _ in range(60):
        x = c @ basis  # (n, 471)
        root = np.sqrt(1.0 + x * x)
        s = 0.5 + x / (2.0 * root)
        ds = 1.0 / (2.0 * root**3)  # d s / d x
        r = s @ w - target  # (n, 3)
        jac = np.einsum("nl,kl,lj->njk", ds, basis, w)  # (n, 3 rgb, 3 coeffs)
        jtj = np.einsum("nji,njk->nik", jac, jac) + 1e-9 * np.eye(3)
        jtr = np.einsum("nji,nj->ni", jac, r)
        step = np.linalg.solve(jtj, jtr[..., None])[..., 0]
        # damped step: never let one jump grow the polynomial wildly
        scale = np.minimum(1.0, 50.0 / np.maximum(np.abs(step).max(axis=1), 1e-12))
        c -= step * scale[:, None]
        if np.max(np.abs(r)) < 1e-7:
            break
    black = np.all(rgb <= 0.0, axis=1)
    white = np.all(rgb >= 1.0, axis=1)
    c[black] = (0.0, 0.0, -1e6)
    c[white] = (0.0, 0.0, 1e6)
    return c


def emitter_spectrum_params(rgb) -> tuple[np.ndarray, np.ndarray]:
    """For RGB emissions (n, 3): uplift coefficients of rgb / k and the scale k = 2 max(rgb)."""
    rgb = np.atleast_2d(np.asarray(rgb, dtype=np.float64))
    k = 2.0 * rgb.max(axis=1)
    safe = np.where(k > 0, k, 1.0)
    return uplift(rgb / safe[:, None]), k


def planck(lam_nm, temperature: float) -> np.ndarray:
    lam = np.asarray(lam_nm, dtype=np.float64) * 1e-9
    h, c, kb = 6.62607015e-34, 2.99792458e8, 1.380649e-23
    return 2 * h * c * c / lam**5 / np.expm1(h * c / (lam * kb * temperature))


def blackbody_norm(temperature: float) -> float:
    """1 / integral of planck * ybar: scales a blackbody to luminance 1."""
    lam, xyz, _ = tables()
    return float(1.0 / np.sum(planck(lam, temperature) * xyz[:, 1]))


def xyz_to(img_xyz: np.ndarray, space: str = "srgb") -> np.ndarray:
    m = {"srgb": XYZ_TO_SRGB, "acescg": XYZ_D65_TO_ACESCG, "xyz": np.eye(3)}[space]
    return (img_xyz @ m.T).astype(np.float32)


def spectrum_to_srgb(lam: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Linear sRGB of an emission spectrum sampled on the 1 nm table grid (for tests and checks)."""
    _, xyz, _ = tables()
    return (np.asarray(values) @ xyz) @ XYZ_TO_SRGB.T


def blackbody_srgb(temperature: float, luminance: float) -> np.ndarray:
    """Linear sRGB of a blackbody normalised to the given luminance (its RGB-render stand-in)."""
    lam, xyz, _ = tables()
    spec = luminance * planck(lam, temperature) * blackbody_norm(temperature)
    return (spec @ xyz) @ XYZ_TO_SRGB.T


def emission_rgb(material) -> np.ndarray:
    """The RGB emission a material shows in RGB renders and in Cycles."""
    if material.blackbody_k > 0 and max(material.emission) > 0:
        return blackbody_srgb(material.blackbody_k, max(material.emission))
    return np.asarray(material.emission, dtype=np.float64)

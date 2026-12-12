# SPDX-License-Identifier: GPL-3.0-or-later
"""Close-up image metrics for judging skin renders against each other and a reference.

All take display images (H, W, 3) in 0..1 (after the view transform, which is what a
viewer judges) and a boolean mask of the skin region to score.

- ``speckle``: standard deviation of luminance minus a 2-pixel Gaussian blur of it: the
  fine, pixel-scale noise that reads as glitter or speckle. Real skin at the same framing
  has some (pores), so compare with the reference, not with zero.
- ``chroma_noise``: the same for chroma (CIE a*, b*): colour blotches; skin has little.
- ``clipped``: fraction of pixels with a channel at or above 0.98: blown-out, wet highlights.
- ``psnr`` and ``ssim`` against a reference image (SSIM on luminance, 1.5-pixel Gaussian
  window, Wang et al. 2004).

``light_metrics`` reads the light split instead (linear specular and diffuse radiance, from
the film renderer's buffers or Cycles' glossy and diffuse passes), to name the go/no-go's
"wet" and "glassy" with numbers:

- ``wet``: fine-scale (2-pixel high-pass) standard deviation of the specular luminance over
  the mean total luminance: glints and streaky highlights that read as a wet film;
- ``spec_share``: specular over total light on the skin: glassy skin is mostly sheen;
- ``highlight_peak``: 99.5th percentile of specular over mean diffuse: hot spots.

Path-traced passes are not denoised, so both buffers get a 1-pixel blur first; Cycles noise
still adds a little to its ``wet`` at low sample counts.

All are compared with the reference, not with zero: real skin has some of each.
"""

from __future__ import annotations

import numpy as np


def _blur(x: np.ndarray, sigma: float) -> np.ndarray:
    from scipy.ndimage import gaussian_filter

    if x.ndim == 3:
        return np.stack([gaussian_filter(x[..., c], sigma) for c in range(x.shape[-1])], -1)
    return gaussian_filter(x, sigma)


def luma(img: np.ndarray) -> np.ndarray:
    return np.asarray(img, np.float64)[..., :3] @ np.array([0.2126, 0.7152, 0.0722])


def srgb_to_lab(img: np.ndarray) -> np.ndarray:
    from .color import srgb_to_linear

    lin = srgb_to_linear(np.clip(img, 0, 1))
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = lin @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    L = 116 * f[..., 1] - 16
    return np.stack([L, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def _masked_hp_std(x: np.ndarray, mask: np.ndarray, sigma: float = 2.0) -> float:
    m = mask.astype(np.float64)
    if x.ndim == 3:
        return float(np.mean([_masked_hp_std(x[..., c], mask, sigma) for c in range(x.shape[-1])]))
    # normalised blur inside the mask so silhouettes do not count as detail
    bx = _blur(x * m, sigma) / np.maximum(_blur(m, sigma), 1e-6)
    inner = mask & (_blur(m, sigma) > 0.99)
    if inner.sum() < 10:
        return float("nan")
    return float((x - bx)[inner].std())


def speckle(img: np.ndarray, mask: np.ndarray) -> float:
    return _masked_hp_std(luma(img), mask)


def chroma_noise(img: np.ndarray, mask: np.ndarray) -> float:
    return _masked_hp_std(srgb_to_lab(img)[..., 1:], mask)


def clipped(img: np.ndarray, mask: np.ndarray) -> float:
    return float((np.asarray(img)[mask].max(-1) >= 0.98).mean()) if mask.any() else float("nan")


def psnr(img: np.ndarray, ref: np.ndarray, mask: np.ndarray) -> float:
    e = ((np.asarray(img, np.float64) - ref)[mask] ** 2).mean()
    return float(10 * np.log10(1.0 / max(e, 1e-12)))


def ssim(img: np.ndarray, ref: np.ndarray, mask: np.ndarray, sigma: float = 1.5) -> float:
    x, y = luma(img), luma(ref)
    mx, my = _blur(x, sigma), _blur(y, sigma)
    vx = _blur(x * x, sigma) - mx * mx
    vy = _blur(y * y, sigma) - my * my
    cxy = _blur(x * y, sigma) - mx * my
    c1, c2 = 0.01**2, 0.03**2
    s = ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))
    return float(s[mask].mean())


def light_metrics(specular: np.ndarray, diffuse: np.ndarray, mask: np.ndarray, prefilter: float = 1.0) -> dict:
    """Light-split metrics. ``prefilter`` (pixels) blurs both buffers first, because a path
    tracer's passes are not denoised: it treats every renderer alike."""
    sp, df = luma(specular), luma(diffuse)
    if prefilter:
        sp, df = _blur(sp, prefilter), _blur(df, prefilter)
    if mask.sum() < 10:
        return {}
    tot = float((sp + df)[mask].mean())
    return {
        "wet": round(_masked_hp_std(sp, mask) / max(tot, 1e-9), 4),
        "spec_share": round(float(sp[mask].mean()) / max(tot, 1e-9), 4),
        "highlight_peak": round(float(np.percentile(sp[mask], 99.5)) / max(float(df[mask].mean()), 1e-9), 3),
    }


def side_by_side(path, panels: list[tuple[str, np.ndarray]], crop=None) -> None:
    """One image of labelled display-space panels (H, W, 3 in 0..1)."""
    from PIL import Image, ImageDraw

    ims = []
    for label, img in panels:
        im = Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8))
        if crop is not None:
            im = im.crop(crop)
        ImageDraw.Draw(im).text((12, 10), label, fill=(235, 235, 235))
        ims.append(im)
    w, h = ims[0].size
    out = Image.new("RGB", (w * len(ims), h))
    for i, im in enumerate(ims):
        out.paste(im, (i * w, 0))
    out.save(path)


def compare(img: np.ndarray, mask: np.ndarray, ref: np.ndarray | None = None) -> dict:
    out = {
        "speckle": round(speckle(img, mask), 4),
        "chroma_noise": round(chroma_noise(img, mask), 3),
        "clipped": round(clipped(img, mask), 4),
    }
    if ref is not None:
        out["psnr_db"] = round(psnr(img, ref, mask), 2)
        out["ssim"] = round(ssim(img, ref, mask), 4)
    return out

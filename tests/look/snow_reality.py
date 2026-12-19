"""Measure snow close-ups against real photos: fixed crops, same metrics, pass/fail gates.

Usage: python tests/look/snow_reality.py powder.jpg packed.jpg [--ref-dir DIR]
The photos (Poly Haven snow_01/02, CC0) give the reference numbers; GATES are calibrated on them
and frozen (docs/plans/snow-reality-gate.md).
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
from scipy import ndimage as ndi

SIGMA = 4.0  # px at the 1100x780 comparison size
# Sunlit snow only (the shaded face and the block edge would count as contrast and blue): boxes in the 1584x899
# near lit shots, resized to 1100x780 like the photo crops. Frozen with the gates.
SHOT_CROPS = {"powder": (620, 300, 1120, 800), "packed": (720, 120, 1150, 800)}
REF_CROPS = {"snow_02": (500, 500, 1100, 926), "snow_01": (600, 600, 1200, 1026)}

# metric: (low, high). Reference stats: hp 0.022, glint 0.00-0.07 %, dark 0-0.04 %, B/R 0.98-1.01.
GATES = {
    "hp": (0.0, 0.033),  # high-pass RMS / mean: speckle contrast (ref 0.022)
    "glint": (0.0, 0.10),  # % of pixels over 4 sigma of the high-pass
    "dark": (0.0, 0.50),  # % of pixels under 0.6 of the local mean (pits)
    "br": (0.97, 1.04),  # blue/red of the sunlit crop
    "pocket": (0.0, 1.0),  # % of pixels under 0.8 of the 24 px local mean: pits/pockets (ref 0.01-0.5, round 1-2 powder 4.8)
    "mean": (0.55, 0.85),  # display brightness of sunlit snow
}


def stats(img, sigma: float = SIGMA) -> dict[str, float]:
    a = np.asarray(img, float) / 255  # H x W x 3 uint8 (PIL image or array)
    lum = a.mean(2)
    mean = float(lum.mean())
    hp = lum - ndi.gaussian_filter(lum, sigma)
    sd = float(hp.std()) or 1e-9
    return {
        "mean": mean,
        "br": float(a[..., 2].mean() / max(a[..., 0].mean(), 1e-9)),
        "hp": sd / max(mean, 1e-9),
        "glint": float((hp / sd > 4).mean() * 100),
        "dark": float((lum < 0.6 * ndi.gaussian_filter(lum, sigma * 4)).mean() * 100),
        "pocket": float((lum < 0.8 * ndi.gaussian_filter(lum, 24)).mean() * 100),
    }


def failures(s: dict[str, float]) -> list[str]:
    return [f"{k}={s[k]:.4g} outside {lo}-{hi}" for k, (lo, hi) in GATES.items() if not lo <= s[k] <= hi]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("shots", nargs="+")
    p.add_argument("--ref-dir")
    args = p.parse_args(argv)
    from PIL import Image
    bad = 0
    if args.ref_dir:
        for n, box in REF_CROPS.items():
            r = Image.open(f"{args.ref_dir}/{n}.jpg").convert("RGB").crop(box).resize((1100, 780), Image.LANCZOS)
            print(n, {k: round(v, 4) for k, v in stats(r).items()}, "(reference)")
    for path in args.shots:
        key = "packed" if "packed" in path else "powder"
        s = stats(Image.open(path).convert("RGB").crop(SHOT_CROPS[key]).resize((1100, 780), Image.LANCZOS))
        f = failures(s)
        bad += bool(f)
        print(path, {k: round(v, 4) for k, v in s.items()}, "PASS" if not f else "FAIL: " + "; ".join(f))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

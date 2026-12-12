"""Write src/orrunrender/data/cie.npz: CIE 1931 2-degree colour matching functions and the CIE D65
illuminant, 360-830 nm in 1 nm steps, as tabulated in Mitsuba 3 (BSD-3; the CIE tables themselves are
published standards). Run once: python -I tools/export_cie_tables.py (needs `pip install mitsuba`)."""

from pathlib import Path

import mitsuba as mi
import numpy as np

mi.set_variant("scalar_spectral")
lam = np.arange(360, 831, dtype=np.float64)
xyz = np.array([mi.cie1931_xyz(float(x)) for x in lam], dtype=np.float64)
d65 = np.array([float(mi.cie_d65(float(x))) for x in lam], dtype=np.float64)
out = Path(__file__).resolve().parents[1] / "src" / "orrunrender" / "data" / "cie.npz"
np.savez_compressed(out, wavelengths=lam, xyz=xyz, d65=d65)
print(out, xyz.shape, d65[:3], float(mi.MI_CIE_Y_NORMALIZATION), float(mi.MI_CIE_D65_NORMALIZATION))

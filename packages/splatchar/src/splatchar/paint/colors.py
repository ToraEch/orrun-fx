# SPDX-License-Identifier: GPL-3.0-or-later
"""Colour conversions the painter needs (same matrices as ``appearance.color``).

Albedo is stored in linear ACEScg. Blender's colour pickers and attributes are
scene-linear Rec.709, image files are usually sRGB."""

from __future__ import annotations

import numpy as np

REC709_TO_ACESCG = np.array(
    [
        [0.6130974024, 0.3395231462, 0.0473794514],
        [0.0701937225, 0.9163538791, 0.0134523985],
        [0.0206155929, 0.1095697729, 0.8698146342],
    ]
)
ACESCG_TO_REC709 = np.linalg.inv(REC709_TO_ACESCG)


def srgb_to_linear(c):
    c = np.asarray(c, np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((np.maximum(c, 0) + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(np.asarray(c, np.float64), 0.0, None)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def rec709_to_acescg(rgb):
    return np.asarray(rgb, np.float64) @ REC709_TO_ACESCG.T


def acescg_to_rec709(rgb):
    return np.asarray(rgb, np.float64) @ ACESCG_TO_REC709.T


def srgb_to_acescg(rgb):
    return rec709_to_acescg(srgb_to_linear(rgb))


def acescg_to_srgb(rgb):
    return linear_to_srgb(acescg_to_rec709(rgb))

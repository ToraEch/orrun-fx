# SPDX-License-Identifier: GPL-3.0-or-later
"""Making new characters: identity shape space, body and face sliders, presets, output tiers and batches.

Pure numpy. The Orrun FX Character tab drives these through the create_* commands and the
engine's character commands; nothing here needs MHR assets (the bundled body has synthetic
identity modes) or a GPU.
"""

from .identity import IdentityBasis, bundled_basis, load_basis, mhr_basis
from .sliders import SliderSet, slider_set, slider_specs

__all__ = ["IdentityBasis", "SliderSet", "bundled_basis", "load_basis", "mhr_basis", "slider_set", "slider_specs"]

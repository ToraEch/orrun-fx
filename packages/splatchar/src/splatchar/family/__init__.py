# SPDX-License-Identifier: GPL-3.0-or-later
"""Family traits: build relatives from parent characters so they read as one family.

A species says which traits a character has (face regions, body proportions, height,
colours, and for other species things like plate-layout seeds) and how heritable each one
is. A family is a small tree of members: founders are made by hand, everyone else inherits
region by region from their parents (``inherit``), with resemblance, per-parent weights,
pins ("always mum's nose"), frozen and overridden traits, variation seeds and family
signature traits (``tree``). Children are resolved from their parents every time, so a
change to a founder reaches every relative who inherited it.

Pure numpy: nothing here imports torch, scipy or the MHR assets at module level.
"""

from .inherit import gain, inherit_value, trait_rng
from .species import Species, TraitSpec, human_species, load_species
from .tree import Family

__all__ = [
    "Family",
    "Species",
    "TraitSpec",
    "gain",
    "human_species",
    "inherit_value",
    "load_species",
    "trait_rng",
]

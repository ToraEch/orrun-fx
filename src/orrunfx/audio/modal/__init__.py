# SPDX-License-Identifier: GPL-3.0-or-later
"""Physical sound engine: rigid-body modal impact synthesis.

Pipeline (see docs/SOUND.md):

1. :mod:`.tetmesh`   a solid is filled with tetrahedra (boxes exactly, closed meshes by voxels).
2. :mod:`.fem`       linear-elastic FEM stiffness and mass, assembled from Warp kernels.
3. :mod:`.model`     the generalised eigenproblem gives vibration modes (frequency, shape, damping).
4. :mod:`.synth`     contact impulses (:mod:`orrunfx.audio.events`) excite the modes; a Warp
                     kernel rings every mode as a damped resonator into 48 kHz stems.

Materials (Young's modulus, Poisson ratio, density, Rayleigh damping) live in :mod:`.materials`.
"""

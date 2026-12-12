# SPDX-License-Identifier: GPL-3.0-or-later
"""Appearance: relightable material on skin splats (roadmap phase 4).

Splats carry material, not photographs. Each skin surfel stores linear ACEScg
albedo, roughness, specular and an optional shading normal; light is applied at
render time, so a character relights under any environment.

Modules:

- ``color``: colour spaces (sRGB, linear Rec.709, ACEScg) and image files.
- ``lighting``: environment lighting as order-2 spherical harmonics plus suns,
  presets, and Radiance ``.hdr`` HDRI loading.
- ``shading``: the skin BRDF (Lambert plus GGX) evaluated per splat.
- ``camera``: pinhole cameras in the OpenCV convention gsplat uses.
- ``raster``: a numpy reference rasterizer for surfels and for the body mesh.
- ``fit``: fitting albedo, roughness, specular and normals from images, with
  known lighting (flat-lit or light-stage captures) or unknown lighting
  (AI-made views, casual photos), separating colour from lighting.
- ``stretch``: splat density tied to skin stretch, opacity on compression, and
  compression wrinkles.
- ``render``: posing, relighting and the phase 4 gate check.
- ``concept``: condition maps for image models, so a character can be built
  from an AI-made texture or concept with no photo.
- ``gsplat_backend``: the same fit on the GPU with gsplat (needs torch + CUDA).
"""

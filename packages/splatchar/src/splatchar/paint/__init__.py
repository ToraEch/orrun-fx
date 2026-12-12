# SPDX-License-Identifier: GPL-3.0-or-later
"""Paint: layered texturing of splats (no UVs) and of polygon meshes (UDIM texels), one stack.

This package is plain numpy with relative imports only, so the Blender add-on in
``blender/splat_painter`` ships a copy of it and runs it in Blender's Python.
``commands`` (CLI/MCP, needs USD) is the one module that reaches outside it.

Modules:

- ``scene``: ``PaintScene`` (splat positions, frames, base channels, bakes, layer
  stack), the ``.splatpaint.npz`` project file and 3DGS PLY import/export.
- ``colors``: sRGB, linear Rec.709 and ACEScg conversions.
- ``noise``: 3D fractal value noise and triplanar image sampling.
- ``bake``: curvature and ambient occlusion from the splats on a voxel grid.
- ``layers``: fill and paint layers, mask stacks with generators and levels,
  blend modes, and evaluating the stack to final channels.
- ``smart``: smart materials (saved layer stacks driven by the bakes).
- ``brush``: screen-space brush, stencil and project-from-view onto visible splats.
- ``texels``: ``TexelScene``, a polygon mesh's UDIM texels as paint samples, so the same
  stack paints meshes; mesh bakes and UDIM map export.
- ``sync``: ``PaintLink``, one stack over a mesh and its splats, kept in step.
- ``exr``: a small EXR reader and writer (linear maps), numpy and zlib only.
"""

from .brush import ViewCam, brush_weights, paint_dab, project_image, visible_splats
from .layers import Layer, Mask, evaluate, layer_mask
from .scene import PaintScene
from .smart import SMART_MATERIALS, smart_material_layers
from .sync import PaintLink
from .texels import TexelScene

__all__ = [
    "SMART_MATERIALS",
    "Layer",
    "Mask",
    "PaintLink",
    "PaintScene",
    "TexelScene",
    "ViewCam",
    "brush_weights",
    "evaluate",
    "layer_mask",
    "paint_dab",
    "project_image",
    "smart_material_layers",
    "visible_splats",
]

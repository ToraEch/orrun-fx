"""Orrun Render (experimental): one path tracer for Gaussian splats and polygon meshes.

Kept apart from the rest of Orrun FX on purpose: nothing in ``orrunfx`` imports this package until it
has proved itself (see README.md and the design page).
"""

from .render import Renderer, render
from .scene import Camera, Gaussians, Material, Mesh, Scene

__all__ = ["Camera", "Gaussians", "Material", "Mesh", "Renderer", "Scene", "render"]
__version__ = "0.1.0"

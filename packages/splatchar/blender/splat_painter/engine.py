# SPDX-License-Identifier: GPL-3.0-or-later
"""The paint engine: the add-on's bundled copy (``paint/``, made by
scripts/build_blender_addon.py), or splatchar.paint when it is installed in Blender's Python."""

try:
    from .paint import bake, brush, colors, demo, layers, scene, shade, smart  # noqa: F401
except ImportError:  # developing from the repo with splatchar on sys.path
    from splatchar.paint import bake, brush, colors, demo, layers, scene, shade, smart  # noqa: F401

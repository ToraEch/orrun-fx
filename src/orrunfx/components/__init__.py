# SPDX-License-Identifier: GPL-3.0-or-later
"""Outside tools and models Orrun FX and InsideOut need, listed once in ``components.toml``.

``orrunfx.exe --components`` (and Help > Components) opens the setup window; ``orrunfx-components`` does the
same from a terminal. See docs/COMPONENTS.md.
"""

from .store import (
    Event,
    Status,
    activate,
    components_home,
    install,
    install_many,
    missing_required,
    status,
    uninstall,
)
from .manifest import Component, Manifest, ManifestError, load

__all__ = ["Component", "Event", "Manifest", "ManifestError", "Status", "activate", "components_home", "install",
           "install_many", "load", "missing_required", "status", "uninstall"]

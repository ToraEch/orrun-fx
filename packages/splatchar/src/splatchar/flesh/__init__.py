# SPDX-License-Identifier: GPL-3.0-or-later
"""Phase 3: the fat and skin layer. ``field`` is the surface it rides on (numpy, no
Warp needed); ``solver`` and ``gate`` need the ``gpu`` extra (warp-lang), which also
runs on CPU."""

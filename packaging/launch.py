# SPDX-License-Identifier: GPL-3.0-or-later
"""Entry script that PyInstaller freezes into orrunfx.exe."""

import multiprocessing
import sys

from orrunfx.app.__main__ import main

if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())

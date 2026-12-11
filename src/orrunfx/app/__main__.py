# SPDX-License-Identifier: GPL-3.0-or-later
"""Start the orrun-fx app:  python -m orrunfx.app"""

import sys

from PySide6.QtWidgets import QApplication

from .main_window import MainWindow


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("orrun-fx")
    w = MainWindow()
    w.load_preset("fluid_tank_gate", spacing=0.05)
    w.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())

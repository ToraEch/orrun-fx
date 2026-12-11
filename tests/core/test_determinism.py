# SPDX-License-Identifier: GPL-3.0-or-later
"""Fast or repeatable: the setting reaches Warp and every solver module, and both modes simulate."""

import sys

import pytest
import warp as wp

from orrunfx.core import determinism
from orrunfx.core.commands import CommandError, Engine


def module_mode(name):
    return wp.get_module_options(sys.modules[name])["deterministic"]


@pytest.mark.parametrize("repeatable", [False, True])
def test_setting_reaches_every_solver(repeatable):
    e = Engine()
    e.new_scene(preset="fluid_tank_gate", spacing=0.1, device="cpu")
    e.set_settings(repeatable=repeatable)
    e.step(1)
    want = wp.DeterministicMode.RUN_TO_RUN if repeatable else wp.DeterministicMode.NOT_GUARANTEED
    assert determinism.is_repeatable() is repeatable and wp.config.deterministic == want
    for name in ("orrunfx.solvers.rigid_newton", "orrunfx.solvers.sph_fluid"):
        assert module_mode(name) == want, name


def test_new_scenes_are_fast_and_the_setting_is_checked():
    e = Engine()
    e.new_scene(preset="dam_break", spacing=0.1)
    assert e.scene.settings.repeatable is False
    with pytest.raises(CommandError, match="repeatable is true"):
        e.set_settings(repeatable="yes")


def test_fast_mode_still_simulates_the_gate_ordering():
    e = Engine()
    e.new_scene(preset="fluid_tank_gate", spacing=0.08, device="cpu")
    b = e.step(48)["rigid"]["bodies"]
    assert b["light"]["position"][2] > b["neutral"]["position"][2] > b["heavy"]["position"][2]


def test_top_bar_switch(tmp_path):
    import os
    import time

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from orrunfx.app.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    w = MainWindow(end_frame=12)
    w.load_preset("dam_break", spacing=0.1, device="cpu")

    def idle():
        end = time.time() + 120
        while (w.pending or w.busy) and time.time() < end:
            app.processEvents()
            time.sleep(0.01)

    idle()
    assert w.repeat_badge.text() == "FAST"
    w.repeat_badge.click()
    idle()
    assert w.engine.scene.settings.repeatable is True and w.repeat_badge.text() == "REPEATABLE"
    w.undo()
    idle()
    assert w.repeat_badge.text() == "FAST"
    w.close()

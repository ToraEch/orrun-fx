# SPDX-License-Identifier: GPL-3.0-or-later
"""Fuzz the command API: random, extreme and malformed arguments to every command.

Contract: a command either succeeds or raises CommandError with a message. It
never raises anything else, and a refused command changes nothing.
"""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st
from orrunfx_strategies import SIM_RUNNING, assert_scene_valid, command_call

from orrunfx_testing import examples
from orrunfx.core.commands import CommandError, Engine, InternalError


def _fresh(preset: str | None) -> Engine:
    e = Engine()
    e.set_settings(device="cpu")
    if preset:
        e.new_scene(preset, spacing=0.1, device="cpu")
    return e


@settings(max_examples=examples(400))
@given(preset=st.sampled_from([None, "fluid_tank_gate", "heavy_splash"]), data=st.data())
def test_any_command_with_any_arguments(preset, data):
    e = _fresh(preset)
    for _ in range(data.draw(st.integers(1, 6))):
        name, kw = data.draw(command_call(e, allow_files=False), label="call")
        if name in SIM_RUNNING and e.sim is None:
            continue  # simulation runs are fuzzed separately (slow)
        before, history = e.scene.to_dict(), e.get_history()
        try:
            getattr(e, name)(**kw)
        except CommandError as err:
            assert not isinstance(err, InternalError), f"{name} crashed: {err}"
            assert str(err), "an error needs a message"
            assert e.scene.to_dict() == before, f"refused {name} changed the scene"
            assert e.get_history() == history, f"refused {name} left an undo step"
        assert_scene_valid(e)

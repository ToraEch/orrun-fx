# SPDX-License-Identifier: GPL-3.0-or-later
"""Property tests: thousands of random editing sessions, checked against rules
that must always hold.

* undo returns exactly the previous scene, redo exactly the next one
* save then load gives back an identical scene
* the node graph never has duplicate nodes or dangling wires
* refused edits change nothing

Hypothesis shrinks any failure to the shortest sequence of commands that
breaks a rule and prints it as a ready-to-run test.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, precondition, rule
from orrunfx_strategies import assert_scene_valid, in_range

from orrunfx_testing import examples
from orrunfx.core import params as P
from orrunfx.core.commands import UNDO_LIMIT, CommandError, Engine, _thaw

NAMES = st.sampled_from(["a", "b", "crate", "water", "light", "neutral", "heavy", "Ünï cødé", "a b", "a_b"])
VEC = st.lists(st.floats(-2, 2), min_size=3, max_size=3)


def _norm(d: dict) -> str:
    return json.dumps(d, sort_keys=True)


class EditingSession(RuleBasedStateMachine):
    @initialize(preset=st.sampled_from([None, "fluid_tank_gate", "dam_break", "heavy_splash"]))
    def start(self, preset):
        self.e = Engine()
        if preset:
            self.e.new_scene(preset, spacing=0.1)
        self.undo: list[str] = [_norm(_thaw(s)) for _, s in self.e._undo]
        self.redo: list[str] = []

    # -- every edit goes through here --------------------------------------------------------
    def _edit(self, fn, *args, **kw):
        before = _norm(self.e.scene.to_dict())
        n_undo = len(self.e.get_history()["undo"])
        try:
            fn(*args, **kw)
        except CommandError:
            assert _norm(self.e.scene.to_dict()) == before, "a refused edit changed the scene"
            assert len(self.e.get_history()["undo"]) == n_undo
            return
        if len(self.e.get_history()["undo"]) > n_undo or n_undo == UNDO_LIMIT:
            self.undo.append(before)
            del self.undo[:-UNDO_LIMIT]
            self.redo.clear()

    @rule(name=NAMES, pos=VEC, he=in_range(P.SPECS["rigid_box"]["half_extents"]),
          density=in_range(P.SPECS["rigid_box"]["density"]))
    def add_box(self, name, pos, he, density):
        self._edit(self.e.create_object, "rigid_box", name, position=pos, half_extents=he, density=density)

    @rule(name=NAMES, lo=VEC, size=st.lists(st.floats(0.05, 1), min_size=3, max_size=3),
          spacing=st.floats(0.05, 0.2))
    def add_fluid(self, name, lo, size, spacing):
        hi = [a + b for a, b in zip(lo, size, strict=True)]
        self._edit(self.e.create_object, "fluid_block", name, lo=lo, hi=hi, spacing=spacing)

    @precondition(lambda self: self.e.scene.object_names())
    @rule(data=st.data())
    def set_param(self, data):
        name = data.draw(st.sampled_from(self.e.scene.object_names()))
        kind = self.e.get_object(name)["kind"]
        param = data.draw(st.sampled_from(list(P.SPECS[kind])))
        self._edit(self.e.set_param, name, param, data.draw(in_range(P.SPECS[kind][param])))

    @precondition(lambda self: self.e.scene.object_names())
    @rule(data=st.data(), offset=st.lists(st.floats(-1, 1), min_size=3, max_size=3))
    def move(self, data, offset):
        self._edit(self.e.translate_object, data.draw(st.sampled_from(self.e.scene.object_names())), offset)

    @precondition(lambda self: self.e.scene.object_names())
    @rule(data=st.data())
    def delete(self, data):
        self._edit(self.e.delete_object, data.draw(st.sampled_from(self.e.scene.object_names())))

    @rule(lo=VEC, size=st.lists(st.floats(0.1, 3), min_size=3, max_size=3))
    def tank(self, lo, size):
        self._edit(self.e.set_tank, lo, [a + b for a, b in zip(lo, size, strict=True)])

    @rule(fps=in_range(P.SPECS["settings"]["fps"]), g=in_range(P.SPECS["settings"]["gravity"]),
          seed=st.integers(0, 2**32 - 1))
    def settings(self, fps, g, seed):
        self._edit(self.e.set_settings, fps=fps, gravity=g, seed=seed)

    @rule(src=st.sampled_from(["rigid", "fluid"]), dst=st.sampled_from(["rigid", "fluid"]),
          mode=st.sampled_from(["one_way", "lagged", "strong"]), remove=st.booleans())
    def couple(self, src, dst, mode, remove):
        self._edit(self.e.remove_coupling if remove else self.e.set_coupling, src, dst, *(() if remove else (mode,)))

    @rule(frame=st.integers(0, 500), name=st.text(max_size=10), note=st.text(max_size=20), remove=st.booleans())
    def marker(self, frame, name, note, remove):
        self._edit(self.e.remove_marker, frame) if remove else self._edit(self.e.add_marker, frame, name, note)

    @rule(data=st.data())
    def layout(self, data):
        ids = [n["id"] for n in self.e.describe_graph()["nodes"]]
        if ids:
            pos = data.draw(st.dictionaries(st.sampled_from(ids), st.lists(st.floats(-1e4, 1e4), min_size=2,
                                                                                    max_size=2), max_size=3))
            self._edit(self.e.set_node_layout, pos)

    @rule(preset=st.sampled_from([None, "fluid_tank_gate", "dam_break", "heavy_splash"]))
    def new(self, preset):
        self._edit(self.e.new_scene, preset, **({"spacing": 0.1} if preset else {}))

    # -- undo / redo against the model ----------------------------------------------------------
    @rule()
    def undo(self):
        if not self.undo:
            try:
                self.e.undo()
            except CommandError:
                return
            raise AssertionError("undo succeeded with nothing to undo")
        current = _norm(self.e.scene.to_dict())
        self.e.undo()
        assert _norm(self.e.scene.to_dict()) == self.undo[-1], "undo did not restore the previous scene exactly"
        self.undo.pop()
        self.redo.append(current)

    @rule()
    def redo(self):
        if not self.redo:
            try:
                self.e.redo()
            except CommandError:
                return
            raise AssertionError("redo succeeded with nothing to redo")
        current = _norm(self.e.scene.to_dict())
        self.e.redo()
        assert _norm(self.e.scene.to_dict()) == self.redo[-1], "redo did not restore the undone scene exactly"
        self.redo.pop()
        self.undo.append(current)

    # -- invariants ----------------------------------------------------------------------------------
    @invariant()
    def scene_is_valid(self):
        assert_scene_valid(self.e)

    @invariant()
    def save_then_load_is_identical(self):
        with tempfile.TemporaryDirectory() as d:
            p = str(Path(d) / "s.json")
            self.e.save_scene(p)
            other = Engine()
            other.load_scene(p)
        assert _norm(other.scene.to_dict()) == _norm(self.e.scene.to_dict())
        assert other.describe_graph() == self.e.describe_graph()

    @invariant()
    def history_matches(self):
        h = self.e.get_history()
        assert len(h["undo"]) == len(self.undo) and len(h["redo"]) == len(self.redo)


EditingSession.TestCase.settings = settings(max_examples=examples(60), stateful_step_count=40)
test_editing_session = EditingSession.TestCase

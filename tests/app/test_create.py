# SPDX-License-Identifier: GPL-3.0-or-later
"""The Character workspace's Create area (W3), driven against the documented creation commands.

The real commands land with the shared character core; FakeCreateEngine implements their documented
shapes (docs/WORKSPACES.md "Creating characters in the app") on top of a normal Engine, so the UI is
tested now and the same tests run unchanged against the real engine later.
"""

import os
import time
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx.app import workspaces as WS  # noqa: E402
from orrunfx.app.create_panel import STEPS, CreatePanel, NewCharacterDialog  # noqa: E402
from orrunfx.app.main_window import CREATE_COMMANDS, MainWindow  # noqa: E402
from orrunfx.core.commands import Engine  # noqa: E402

BODY = ("height", "shoulder_width", "chest", "waist", "hips", "belly", "arm_length", "upper_arm", "leg_length",
        "thigh", "neck", "hand_size")  # fmt: skip
FACE = ("face_width", "face_length", "jaw_width", "chin", "brow", "eye_spacing", "eye_size", "nose_length",
        "nose_width", "nose_projection", "mouth_width", "lips", "ears")  # fmt: skip
TIERS = [{"tier": "hero", "mesh_lod": 0, "surfels": 400_000, "binding": "sheet", "sim": "full", "label": "Hero",
          "note": "Close-ups: full skin and fat sim"},
         {"tier": "background", "mesh_lod": 2, "surfels": 40_000, "binding": "rigid", "sim": "off",
          "label": "Background", "note": "Crowds and mid shots: no skin sim"}]  # fmt: skip


class FakeCreateEngine(Engine):
    """An Engine with the creation commands, shaped as documented. Records every call."""

    def __init__(self):
        super().__init__()
        self.calls: list[tuple[str, dict]] = []
        self.values: dict[str, dict[str, float]] = {}
        self.tiers: dict[str, str] = {}

    def _chars(self):
        if not hasattr(self.scene, "characters"):
            self.scene.characters = []
        return self.scene.characters

    def new_scene(self, *a, **k):
        r = super().new_scene(*a, **k)
        self.scene.characters = []
        return r

    def character_sliders(self, name):
        v = self.values[name]
        sl = [{"id": i, "label": i.replace("_", " ").capitalize(), "panel": "body", "min": -3.0, "max": 3.0,
               "default": 0.0, "value": v.get(i, 0.0), "cm": 170.0 + 7.0 * v.get(i, 0.0) if i == "height" else None,
               "cm_per_unit": 7.0} for i in BODY]  # fmt: skip
        sl += [{"id": i, "label": i.replace("_", " ").capitalize(), "panel": "face", "min": -3.0, "max": 3.0,
                "default": 0.0, "value": v.get(i, 0.0)} for i in FACE]  # fmt: skip
        return {"basis": "mhr", "identity": [], "sliders": sl, "tier": self.tiers[name], "outputs": {}, "settings": {}}

    def character_presets(self, panel=""):
        ps = [{"id": "tall_lean", "label": "Tall and lean", "panel": "body", "sliders": {"height": 1.5, "waist": -1.0},
               "user": False},
              {"id": "broad_jaw", "label": "Broad jaw", "panel": "face", "sliders": {"jaw_width": 1.2}, "user": False}]
        return {"presets": [p for p in ps if not panel or p["panel"] == panel], "user_file": ""}

    def character_tiers(self, name=""):
        return {"tiers": TIERS, "character": {"tier": self.tiers.get(name, "hero"), "outputs": {}, "settings": {}}}

    def new_character(self, name, tier="hero", preset="", seed=-1, spread=1.0, position=None, output="mesh",
                      out_dir=""):
        self.calls.append(("new_character", {"name": name, "tier": tier, "preset": preset, "seed": seed,
                                             "output": output}))  # fmt: skip
        self._chars().append(SimpleNamespace(name=name, package="", output=output, tier=tier))
        self.values[name] = {}
        self.tiers[name] = tier
        return {"name": name}

    def set_character_sliders(self, name, values, final=True):
        self.calls.append(("set_character_sliders", {"name": name, "values": dict(values), "final": final}))
        self.values[name].update(values)
        return {"name": name, "final": final}

    def apply_character_preset(self, name, preset, amount=1.0, final=True):
        self.calls.append(("apply_character_preset", {"name": name, "preset": preset, "amount": amount}))
        p = next(p for p in self.character_presets()["presets"] if p["id"] == preset)
        self.values[name].update({k: v * amount for k, v in p["sliders"].items()})
        return {"name": name}

    def set_character_outputs(self, name, tier="", outputs=None):
        self.calls.append(("set_character_outputs", {"name": name, "tier": tier}))
        self.tiers[name] = tier or self.tiers[name]
        return {"name": name}

    def create_character_batch(self, count, seed=0, ranges=None, spread=1.0, tier="background", prefix="bg", **_):
        self.calls.append(("create_character_batch", {"count": count, "seed": seed, "ranges": ranges,
                                                      "prefix": prefix}))  # fmt: skip
        out = []
        for i in range(count):
            n = f"{prefix}{i + 1:02d}"
            self._chars().append(SimpleNamespace(name=n, package="", output="mesh", tier=tier))
            self.values[n] = {"height": (ranges or {}).get("height", [0, 0])[0]}
            self.tiers[n] = tier
            out.append({"name": n, "seed": seed + i, "tier": tier, "sliders": self.values[n],
                        "height_cm": 170.0 + i})  # fmt: skip
        return {"members": [o["name"] for o in out], "summaries": out, "specs": []}

    def reroll_character(self, name, seed=-1):
        self.calls.append(("reroll_character", {"name": name}))
        self.values[name] = {"height": 0.7}
        return {"name": name}

    def promote_character(self, name, tier="hero", out_dir=""):
        self.calls.append(("promote_character", {"name": name}))
        self.tiers[name] = tier
        return {"name": name, "package": f"/tmp/{name}"}

    def publish_character(self, name, out_dir=""):
        self.calls.append(("publish_character", {"name": name}))
        return {"name": name, "package": f"/tmp/{name}"}


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def wait(app, cond, timeout=120):
    end = time.time() + timeout
    while not cond():
        assert time.time() < end, "timed out"
        app.processEvents()
        time.sleep(0.01)


def calls(w, name):
    return [a for c, a in w.engine.calls if c == name]


@pytest.fixture
def window(app):
    w = MainWindow(end_frame=12, engine=FakeCreateEngine())
    w.resize(1500, 950)
    w.show()
    w.load_preset("fluid_tank_gate", spacing=0.08, device="cpu")
    wait(app, lambda: w.engine.sim is not None and not w.busy and 0 in w.frames)
    yield w
    w.close()


def test_character_workspace_is_first_in_the_group():
    chars = [w for w in WS.WORKSPACES if w.group == "character"]
    assert chars[0].name == "Character" and chars[0].pipeline is None
    assert "Create" in chars[0].docks and chars[0].shortcut == "Ctrl+2"


def test_create_needs_the_core_commands(app):
    w = MainWindow(end_frame=12)  # the plain engine has no creation commands yet
    w.show()
    try:
        assert not w.can_create and not w.act_new_character.isEnabled()
        w.set_workspace("Character")
        assert w.create_dock.isVisible() and w.create_panel.empty.isVisible()
        assert w.create_panel.new_btn.text().startswith("Import character")
        assert "core" in w.create_panel.empty_text.text()
        w.new_character("x")  # refused quietly, nothing sent
        assert not w.busy
    finally:
        w.close()


def test_new_character_fills_the_create_area(app, window):
    w = window
    assert w.can_create and set(CREATE_COMMANDS) <= set(dir(w.engine))
    w.set_workspace("Character")
    assert w.create_dock.isVisible() and w.character_dock.isVisible() and not w.params_dock.isVisible()
    w.new_character("hero1", tier="hero", output="mesh")
    wait(app, lambda: not w.busy and w.create_name == "hero1")
    assert calls(w, "new_character")[0]["name"] == "hero1"
    p = w.create_panel
    assert p.name == "hero1" and not p.empty.isVisible()
    assert set(p.rows) == set(BODY) | set(FACE)
    assert p.rows["height"].reading.text() == "170.0 cm"
    assert p.tier_buttons["hero"].isChecked() and not p.promote_btn.isVisible()
    names = [c["name"] for c in w.characters()]
    assert "hero1" in names  # the outliner and Character area list it too


def test_dragging_sends_live_moves_then_one_final(app, window):
    w = window
    w.set_workspace("Character")
    w.new_character("hero1")
    wait(app, lambda: not w.busy and w.create_name == "hero1")
    row = w.create_panel.rows["height"]
    row.slider.setSliderDown(True)
    for v in range(1, 40):
        row.slider.setValue(v * 2)
    assert row.reading.text() == f"{170.0 + 0.78 * 7.0:.1f} cm"
    wait(app, lambda: calls(w, "set_character_sliders"))  # live moves go out at most once a frame
    live = calls(w, "set_character_sliders")
    assert all(c["final"] is False for c in live) and len(live) < 10
    row.slider.setSliderDown(False)  # release
    wait(app, lambda: not w.busy and calls(w, "set_character_sliders")[-1]["final"] is True)
    final = calls(w, "set_character_sliders")[-1]
    assert final["values"]["height"] == pytest.approx(0.78)
    assert w.engine.values["hero1"]["height"] == pytest.approx(0.78)
    assert not w._slider_sends


def test_keyboard_move_is_one_final_edit(app, window):
    w = window
    w.new_character("hero1")
    wait(app, lambda: not w.busy and w.create_name == "hero1")
    w.create_panel.rows["waist"].slider.setValue(-50)
    wait(app, lambda: not w.busy and calls(w, "set_character_sliders"))
    assert calls(w, "set_character_sliders") == [{"name": "hero1", "values": {"waist": -0.5}, "final": True}]


def test_preset_tier_and_publish(app, window):
    w = window
    w.new_character("hero1")
    wait(app, lambda: not w.busy and w.create_name == "hero1")
    p = w.create_panel
    page = p.pages["Body"]
    assert page.combo.count() == 1 and p.pages["Face"].combo.count() == 1
    page.amount.setValue(50)
    p._apply_preset("body")
    wait(app, lambda: not w.busy and calls(w, "apply_character_preset"))
    assert calls(w, "apply_character_preset")[0] == {"name": "hero1", "preset": "tall_lean", "amount": 0.5}
    wait(app, lambda: p.rows["height"].value == pytest.approx(0.75))  # the sliders follow the engine
    p.show_page("Tier")
    p.tier_buttons["background"].click()
    wait(app, lambda: not w.busy and w.engine.tiers["hero1"] == "background")
    assert p.tier_buttons["background"].isChecked() and p.promote_btn.isVisibleTo(p)
    p.publish_btn.click()
    wait(app, lambda: not w.busy and calls(w, "publish_character"))


def test_batch_reroll_and_promote(app, window):
    w = window
    w.set_workspace("Character")
    p = w.create_panel
    p.show_page("Batch")
    assert p.pages["Batch"].isVisible()  # a batch needs no picked character
    p.batch_count.setValue(4)
    p.batch_prefix.setText("crowd")
    p.batch_btn.click()
    wait(app, lambda: not w.busy and p.batch_list.count() == 4)
    args = calls(w, "create_character_batch")[0]
    assert args["count"] == 4 and args["prefix"] == "crowd" and args["ranges"]["height"] == [-1.5, 1.5]
    assert {"crowd01", "crowd04"} <= {c["name"] for c in w.characters()}
    p.batch_list.setCurrentRow(1)
    p.reroll_btn.click()
    wait(app, lambda: not w.busy and calls(w, "reroll_character"))
    assert calls(w, "reroll_character")[0]["name"] == "crowd02"
    p.batch_list.setCurrentRow(2)
    p.member_promote_btn.click()
    wait(app, lambda: not w.busy and calls(w, "promote_character"))
    assert w.engine.tiers["crowd03"] == "hero"


def test_new_character_dialog_checks_the_name(app):
    presets = FakeCreateEngine().character_presets()["presets"]
    d = NewCharacterDialog(None, "character1", presets, {"taken"})
    assert d.ok.isEnabled()
    d.name_edit.setText("taken")
    assert not d.ok.isEnabled() and "taken" in d.error.text()
    d.name_edit.setText("kestrel")
    d.tier.buttons["background"].setChecked(True)
    d.start.buttons["random"].setChecked(True)
    d.seed.setValue(7)
    d.output.buttons["surfels"].setChecked(True)
    assert d.values() == ("kestrel", {"tier": "background", "output": "surfels", "seed": 7})
    d.start.buttons["preset"].setChecked(True)
    assert d.preset.isEnabled() and d.values()[1]["preset"] == "tall_lean"


def test_panel_without_character_shows_empty_state(app):
    p = CreatePanel()
    p.resize(380, 700)
    p.show()
    assert p.empty.isVisible() and not p.pages["Body"].isVisible()
    p.show_page("Batch")
    assert p.pages["Batch"].isVisible() and not p.empty.isVisible()
    p.show_page("Face")
    assert p.empty.isVisible()
    assert STEPS == 100 and Qt.Horizontal  # sliders are in hundredths of a sigma

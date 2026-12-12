# SPDX-License-Identifier: GPL-3.0-or-later
"""UI stress tests: seeded random sequences of real user actions against the whole window.

Each run drives the app the way a hurried user would (clicks, drags, keys, undo
bursts, node edits, resizing, workspace switches) and fails on any exception
raised inside Qt, any worker error, or any broken invariant between the engine,
the node editor, the outliner and the viewport. Seeds are fixed so a failure
reproduces; set ORRUNFX_STRESS_SEEDS / ORRUNFX_STRESS_STEPS for longer runs.
"""

from __future__ import annotations

import importlib.util
import os
import random
import sys
import time
import traceback
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QDockWidget  # noqa: E402

from orrunfx.app.main_window import WORKSPACE_DOCKS, MainWindow  # noqa: E402
from orrunfx.core import nodegraph as G  # noqa: E402

TEST_BODY = Path(__file__).parents[1] / "data" / "insideout" / "TestBody"  # a real InsideOut package
HAVE_USD = importlib.util.find_spec("pxr") is not None
SEEDS = [int(s) for s in os.environ.get("ORRUNFX_STRESS_SEEDS", "1,2,3").split(",")]
STEPS = int(os.environ.get("ORRUNFX_STRESS_STEPS", "120"))
PRESET_OPTS = dict(spacing=0.1, device="cpu")


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


class Errors:
    """Collects exceptions that Qt slots raise (PySide6 hands them to sys.excepthook) and worker failures."""

    def __init__(self):
        self.items: list[str] = []

    def hook(self, kind, value, tb):
        self.items.append("".join(traceback.format_exception(kind, value, tb)))


@pytest.fixture
def errors():
    e = Errors()
    old = sys.excepthook
    sys.excepthook = e.hook
    yield e
    sys.excepthook = old


def pump(app, seconds=0.0):
    end = time.time() + seconds
    while True:
        app.processEvents()
        if time.time() >= end:
            break
        time.sleep(0.005)


def settle(app, w, timeout=600):
    # A hang detector, not a speed limit: 30 seeds share 4 CPUs on a CI runner (-n auto), where a cook that
    # takes 50 s alone went past the old 120 s twice on main (December 2026, issue 74). A real hang still
    # fails here, and says what the window was waiting for.
    end = time.time() + timeout
    while w.busy or w.pending:
        if time.time() >= end:
            pytest.fail(f"the window never went idle in {timeout} s: {w.pending} command(s) still unanswered")
        app.processEvents()
        time.sleep(0.01)
    pump(app)


@pytest.fixture
def window(app):
    w = MainWindow(end_frame=24)
    w.resize(1400, 900)
    w.show()
    w.failures = []
    w.worker.failed.connect(w.failures.append)
    w.load_preset("fluid_tank_gate", **PRESET_OPTS)
    settle(app, w)
    yield w
    w.stop()
    w.cancel_cook()
    w.close()
    pump(app, 0.05)


# -- actions ---------------------------------------------------------------------------------------
def rand_point(r, widget):
    return QPoint(r.randrange(2, max(3, widget.width() - 2)), r.randrange(2, max(3, widget.height() - 2)))


def a_click_viewport(r, w):
    w.set_tool(r.choice(["select", "select", "move", "add"]))
    QTest.mouseClick(w.viewport, Qt.LeftButton, pos=rand_point(r, w.viewport))


def a_drag_viewport(r, w):
    w.set_tool(r.choice(["select", "move"]))
    button = r.choice([Qt.LeftButton, Qt.MiddleButton, Qt.RightButton])
    a, b = rand_point(r, w.viewport), rand_point(r, w.viewport)
    QTest.mousePress(w.viewport, button, pos=a)
    for t in (0.25, 0.5, 0.75, 1.0):
        QTest.mouseMove(w.viewport, a + (b - a) * t)
    QTest.mouseRelease(w.viewport, button, pos=b)


def a_wheel(r, w):
    target = r.choice([w.viewport, w.node_view.viewport()])
    w_ev = QTest  # noqa: F841  (wheel via the widget API keeps it platform-independent)
    if target is w.viewport and hasattr(w.viewport, "camera"):
        w.viewport.camera.distance *= r.choice([0.8, 1.25])
        w.viewport.update()
    else:
        w.node_view.scale(*(r.choice([0.8, 1.25]),) * 2)


def a_key(r, w):
    key, mod = r.choice([
        (Qt.Key_W, Qt.NoModifier), (Qt.Key_G, Qt.NoModifier), (Qt.Key_X, Qt.NoModifier),
        (Qt.Key_Delete, Qt.NoModifier), (Qt.Key_Escape, Qt.NoModifier), (Qt.Key_Space, Qt.NoModifier),
        (Qt.Key_Right, Qt.NoModifier), (Qt.Key_Left, Qt.NoModifier), (Qt.Key_Home, Qt.NoModifier),
        (Qt.Key_M, Qt.NoModifier), (Qt.Key_Z, Qt.ControlModifier), (Qt.Key_Z, Qt.ControlModifier | Qt.ShiftModifier),
        (Qt.Key_L, Qt.NoModifier),
    ])  # fmt: skip
    target = r.choice([w, w.viewport, w.node_view])
    target.setFocus()
    QTest.keyClick(target, key, mod)


def a_undo_burst(r, w):
    for _ in range(r.randint(2, 8)):
        (w.undo if r.random() < 0.6 else w.redo)()


def a_select(r, w):
    names = w.engine.scene.object_names()
    if names and r.random() < 0.8:
        w.select(r.choice(names))
    else:
        w.deselect()


def a_edit_param(r, w):
    names = w.engine.scene.object_names()
    if not names:
        return
    name = r.choice(names)
    w.select(name)
    from orrunfx.core import params as P
    from orrunfx.core.commands import CommandError

    try:  # the test's own read can race the worker; the window's must not
        obj = w.engine.get_object(name)
    except CommandError:
        return

    keys = [k for k in obj if P.spec(obj["kind"], k)]
    if not keys:  # an imported character has no scrubbable params yet (its panel still opens)
        return
    key = r.choice(keys)
    spec = P.spec(obj["kind"], key)
    if spec.choices:  # a drop-down: a listed pick, or now and then one that must be refused
        w._edit(name, key, None, r.choice(spec.choices) if r.random() < 0.9 else "teapot")
        return
    if spec.text:  # a name to ride on: a real box, nothing, or one that must be refused
        w._edit(name, key, None, r.choice([*(b.name for b in w.engine.scene.rigid_boxes), "", "ghost"]))
        return
    value = r.uniform(spec.soft_min, spec.soft_max)
    if r.random() < 0.1:
        value = spec.max * 10 if spec.max != float("inf") else 1e9  # past the limit: must be refused, not crash
    if spec.text:
        value = r.choice(["all", "none", "left,top", "middle"]) if obj["kind"] == "metal_sheet" else str(value)
    w._edit(name, key, r.choice("xyz"[: len(obj[key] or "xyz")]) if spec.vector else None, value)


def a_add_node(r, w):
    t = r.choice(list(G.NODE_TYPES))
    w.add_node(t, [r.uniform(-100, 600), r.uniform(-100, 400)])


def a_wire(r, w):
    """Wire a random output to a random input of the same type, the way a drag in the editor would."""
    g = G.Graph(w.engine.scene.graph)
    outs = [(k, s) for k in g.nodes for s in g.type_of(k).outputs]
    ins = [(k, s) for k in g.nodes for s in g.type_of(k).inputs]
    if not outs or not ins:
        return
    k1, s1 = r.choice(outs)
    match = [(k, s) for k, s in ins if s.type == s1.type and k != k1]
    if match:
        k2, s2 = r.choice(match)
        w.add_link(k1, s1.name, k2, s2.name)


def a_delete_in_editor(r, w):
    view = w.node_view
    choice = r.random()
    if choice < 0.5 and view.edges:
        view.select_node(None)
        r.choice(view.edges).setSelected(True)
    elif view.items_by_id:
        k = r.choice(list(view.items_by_id))
        view.select_node(k)
        w._on_graph_node(k)
    w.delete_selected()


def a_drag_node(r, w):
    view = w.node_view
    if not view.items_by_id:
        return
    item = r.choice(list(view.items_by_id.values()))
    start = view.mapFromScene(item.pos() + QPointF(40, 8))
    end = start + QPoint(r.randint(-80, 80), r.randint(-60, 60))
    QTest.mousePress(view.viewport(), Qt.LeftButton, pos=start)
    QTest.mouseMove(view.viewport(), end)
    QTest.mouseRelease(view.viewport(), Qt.LeftButton, pos=end)


def a_drag_socket(r, w):
    """Drag from a random socket to a random point: exercises wire drawing, refusals and drops on nothing."""
    view = w.node_view
    if not view.items_by_id:
        return
    item = r.choice(list(view.items_by_id.values()))
    names = [(n, False) for n in item.node["outputs"]] + [(n, True) for n in item.node["inputs"]]
    if not names:
        return
    name, is_input = r.choice(names)
    start = view.mapFromScene(item.socket_pos(name, is_input))
    end = rand_point(r, view.viewport())
    QTest.mousePress(view.viewport(), Qt.LeftButton, pos=start)
    QTest.mouseMove(view.viewport(), end)
    QTest.mouseRelease(view.viewport(), Qt.LeftButton, pos=end)


def a_node_param(r, w):
    nodes = [k for k, n in w.engine.scene.graph["nodes"].items() if G.NODE_TYPES[n["type"]].params]
    if not nodes:
        return
    k = r.choice(nodes)
    node = w.engine.scene.graph["nodes"].get(k)
    if node is None:
        return
    t = G.NODE_TYPES[node["type"]]
    key = r.choice(list(t.params))
    spec = t.params[key]
    if spec.choices:
        value = r.choice(spec.choices)
    elif spec.text:  # names, groups, patterns: good ones and ones the node must refuse with a message
        value = r.choice(["", "pscale", "density", "heavy", "0-9", "!heavy", "0-99:2", "bad name", "P", "v", "*"])
    elif spec.toggle:
        value = r.random() < 0.5
    else:
        value = r.uniform(spec.soft_min, spec.soft_max)
    w.node_view.select_node(k)
    w._on_graph_node(k)
    w._edit("__node__:" + k, key, r.choice("xyz") if spec.vector else None, value)


def a_spreadsheet(r, w):
    """Look at nodes in the Spreadsheet: pick a node, switch element tabs, type group filters, pin, scroll."""
    sh = w.spreadsheet
    op = r.choice(["node", "class", "group", "pin", "scroll", "show"])
    if op == "node" and w.node_view.items_by_id:
        k = r.choice(list(w.node_view.items_by_id))
        w.node_view.select_node(k)
        w._on_graph_node(k)
    elif op == "class":
        sh.tabs[r.choice(list(sh.tabs))].click()
    elif op == "group":
        sh.set_group(r.choice(["", "heavy", "!heavy", "0-9", "0-99:3", "nope", "bad name", "5-2"]))
    elif op == "pin":
        sh.pin_btn.click()
    elif op == "scroll":
        sh.table.verticalScrollBar().setValue(r.randint(0, max(0, sh.table.verticalScrollBar().maximum())))
    else:
        w.spreadsheet_dock.show()
        w.spreadsheet_dock.raise_()


def a_geometry_chain(r, w):
    """Build a small geometry network (grid -> scatter -> attributes -> copy to points) as a user would."""
    nodes = w.engine.scene.graph["nodes"]
    src = r.choice([k for k, n in nodes.items() if n["type"] in ("grid", "sphere_mesh", "box_mesh")] or [None])
    if src is None:
        w.add_node(r.choice(["grid", "sphere_mesh", "box_mesh"]), [r.uniform(-100, 300), r.uniform(-100, 300)])
        return
    t = r.choice(["scatter", "attribute_randomize", "attribute_create", "group_create", "blast",
                  "transform_geometry", "attribute_promote", "copy_to_points"])
    w.add_node(t, [r.uniform(-100, 300), r.uniform(-100, 300)])


def a_animate(r, w):
    """Key, unkey, add expressions (good and bad), drag keys in Curves, and scrub, as an animator would."""
    nodes = [k for k, n in w.engine.scene.graph["nodes"].items()
             if any(not (s.choices or s.text or s.toggle) for s in G.NODE_TYPES[n["type"]].params.values())]
    if not nodes:
        return
    k = r.choice(nodes)
    node = w.engine.scene.graph["nodes"].get(k)
    if node is None:
        return
    t = G.NODE_TYPES[node["type"]]
    key, spec = r.choice([(n, s) for n, s in t.params.items() if not (s.choices or s.text or s.toggle)])
    chan = f"{key}.{r.choice('xyz')}" if spec.vector else key
    op = r.choice(["toggle", "toggle", "edit", "expr", "bad_expr", "clear", "curves", "scrub", "menu"])
    if op == "toggle":
        w.toggle_key(k, chan)
    elif op == "edit":
        w.go_to(r.randint(0, 48))
        w._anim_edit("set_keyframe", k, chan, frame=float(w.slider.value()), value=r.uniform(spec.soft_min, spec.soft_max))
    elif op == "expr":
        w.edit_expression(k, chan, r.choice(["value", "value + sin(F) * 0.01", "value * 1.0", "F * 0", "value"]))
    elif op == "bad_expr":
        w.edit_expression(k, chan, r.choice(["nope", "1/0", "ch(\"missing.x\")", "value +", "__import__('os')"]))
    elif op == "clear":
        w._anim_edit("clear_animation", k, chan)
    elif op == "curves":
        w._on_graph_node(k)
        ed = w.curves
        for c, data in list(ed.channels.items()):
            if data.get("keys"):
                keys = [list(x) for x in data["keys"]]
                i = r.randrange(len(keys))
                keys[i][1] = r.uniform(spec.soft_min, spec.soft_max)
                ed.keysEdited.emit(k, c, keys)
                break
    elif op == "scrub":
        w.go_to(r.randint(0, 48))
    else:
        w.anim_menu(k, chan)


def a_timeline(r, w):
    op = r.choice(["scrub", "step", "prev", "start", "end", "play", "range", "marker", "cook"])
    if op == "scrub":
        w.slider.setValue(r.randint(0, w.slider.maximum()))
    elif op == "step":
        w.step()
    elif op == "prev":
        w.prev_frame()
    elif op == "start":
        w.jump_start()
    elif op == "end":
        w.jump_end()
    elif op == "play":
        w.toggle_play()
    elif op == "range":
        a = r.randint(0, w.slider.maximum())
        w.set_play_range(a, r.randint(a, w.slider.maximum()))
    elif op == "marker":
        w.add_marker()
    else:
        w.cook_to(r.randint(0, 12))


def a_window(r, w):
    op = r.choice(["resize", "workspace", "workspace_key", "show", "character", "view", "display", "maximize",
                   "maximize_dock", "pin", "palette", "dock", "repeatable", "components", "shading",
                   "create", "start", "menus", "shelf"])
    if op == "resize":
        w.resize(r.randint(640, 1800), r.randint(480, 1100))
    elif op == "workspace":
        w.set_workspace(r.choice(list(WORKSPACE_DOCKS)))
    elif op == "workspace_key":  # Ctrl+PgUp / Ctrl+PgDn / Ctrl+1..6
        w.setFocus()
        QTest.keyClick(w, r.choice([Qt.Key_PageUp, Qt.Key_PageDown, Qt.Key_1, Qt.Key_2, Qt.Key_3, Qt.Key_6]),
                       Qt.ControlModifier)
    elif op == "start":  # the start screen: open it, then pick something or close it
        from orrunfx.app.start_screen import Check

        scr = w.show_start_screen(checks=[Check("ok", "GPU: test")])
        pick = r.choice(["esc", "outside", "focus", "preset"])
        if pick == "esc":
            QTest.keyClick(scr, Qt.Key_Escape)
        elif pick == "outside":
            QTest.mouseClick(scr, Qt.LeftButton, pos=scr.card.geometry().topLeft() / 2)
        elif pick == "focus":
            scr.focus_buttons[r.choice(list(scr.focus_buttons))].click()
            scr.close_screen()
        else:
            scr.new_buttons[r.choice(["fluid_tank_gate", "dam_break"])].click()
    elif op == "menus":  # Object / Select menu items that act on the scene
        r.choice([w.toggle_selected_hidden, w.show_all, lambda: w.select_step(r.choice([-1, 1])),
                  w.act_select_none.trigger])()
    elif op == "shelf":  # shelf tools, tear-off and back, hide and show
        pick = r.choice(["tool", "float", "hide", "reorder"])
        if pick == "tool":
            key = r.choice([k for k in w.shelf.buttons if k not in ("character", "cook")])
            w.shelf.buttons[key].click()
        elif pick == "float":
            w.shelf.float_btn.toggle()
        elif pick == "reorder":
            w.shelf.move_tool(r.choice(list(w.shelf.buttons)), r.randint(0, 4))
        else:
            w.set_shelf_visible(not w.shelf_visible())
    elif op == "shading":  # Solid, Lit (film look) or Debug
        w.shading_buttons[r.choice(list(w.shading_buttons))].click()
    elif op == "show":  # mesh, surfels or compare, in any workspace
        w.show_buttons[r.choice(list(w.show_buttons))].click()
    elif op == "character":  # import the test character (once per name), or pick one in the Character area
        if r.random() < 0.5 and HAVE_USD and "TestBody" not in w.engine.scene.object_names():
            w.import_character(str(TEST_BODY))
        elif w.character_panel.picker.count():
            w.character_panel.picker.setCurrentIndex(r.randrange(w.character_panel.picker.count()))
    elif op == "create":  # the Character workspace's Create area: pages, sliders, tier, batch (no dialogs)
        p = w.create_panel
        p.show_page(r.choice(p.PAGES))
        what = r.choice(["slider", "tier", "batch", "preset", "new"])
        if what == "slider" and p.rows:
            row = r.choice(list(p.rows.values()))
            row.slider.setValue(r.randint(row.slider.minimum(), row.slider.maximum()))
        elif what == "tier" and p.name:
            p.tier_buttons[r.choice(list(p.tier_buttons))].click()
        elif what == "batch":
            p.batch_count.setValue(r.randint(1, 4))
            p.batch_btn.click()
        elif what == "preset" and p.name:
            p._apply_preset(r.choice(["body", "face"]))
        elif what == "new":
            w.new_character(f"monkey{r.randint(0, 3)}")
    elif op == "view":
        w.set_view(r.choice(["persp", "front", "side", "top"]))
    elif op == "display":
        w.set_display(r.choice(["grid", "tank", "particles", "bodies"]), r.random() < 0.5)
    elif op == "maximize":
        w.toggle_maximize()
    elif op == "maximize_dock":
        w.toggle_maximize(r.choice(w.docks()))
    elif op == "pin":
        d = r.choice(w.docks())
        d.pin_btn.setChecked(not d.pin_btn.isChecked())
    elif op == "palette":
        w.open_palette()
        w.palette.input.setText(r.choice(["", "pre", "undo", "zz", "node"]))
        QTest.keyClick(w.palette.input, Qt.Key_Escape)
    elif op == "repeatable":
        w.repeat_badge.click()
    elif op == "components":  # Help > Components: tick things about, never start a download
        d = w.show_components()
        for row in d.rows.values():
            if row.check.isEnabled() and r.random() < 0.5:
                row.check.setChecked(not row.check.isChecked())
            if row.accept is not None and r.random() < 0.5:
                row.accept.setChecked(not row.accept.isChecked())
        if d.comfy_label is not None and d.comfy_start.isEnabled() and r.random() < 0.3:
            d.start_comfyui(popen=lambda *a, **k: None)  # the button's path, without starting a server
        if r.random() < 0.3:  # what "Check for updates" does with its answer (no lookup online)
            d.on_updates({cid: "9.9" for cid in d.rows if d.rows[cid].status.installed and r.random() < 0.5})
        d.refresh()
        d.close()
    else:
        a_panels(r, w)


AREAS = [Qt.LeftDockWidgetArea, Qt.RightDockWidgetArea, Qt.TopDockWidgetArea, Qt.BottomDockWidgetArea]


def docks(w) -> list[QDockWidget]:
    return [w.outliner_dock, w.params_dock, w.log_dock, w.node_dock]


def a_panels(r, w):
    """Rearrange panels the way a user drags them around: float, move, re-dock, tab, split, close, reopen."""
    d = r.choice(docks(w))
    op = r.choice(["float", "move", "redock", "tabify", "split", "hide", "show", "size", "window", "minimize",
                   "state"])  # fmt: skip
    if op == "float":
        d.setFloating(not d.isFloating())
    elif op == "move":  # drag a floating panel somewhere, even half off screen
        if not d.isFloating():
            d.setFloating(True)
        d.move(r.randint(-300, 1600), r.randint(-200, 1000))
        d.resize(r.randint(60, 900), r.randint(40, 700))
    elif op == "redock":
        d.setFloating(False)
        w.addDockWidget(r.choice(AREAS), d)
        d.show()
    elif op == "tabify":
        other = r.choice([o for o in docks(w) if o is not d])
        w.tabifyDockWidget(other, d)
        r.choice([d, other]).raise_()
    elif op == "split":
        other = r.choice([o for o in docks(w) if o is not d])
        if not other.isFloating() and not d.isFloating():
            w.splitDockWidget(other, d, r.choice([Qt.Horizontal, Qt.Vertical]))
    elif op == "hide":
        if d.isVisible():
            d.toggleViewAction().trigger()  # the Window menu's checkbox
    elif op == "show":
        d.show()
        d.raise_()
    elif op == "size":  # drag the splitter between panels
        shown = [o for o in docks(w) if o.isVisible() and not o.isFloating()]
        if shown:
            w.resizeDocks(shown, [r.randint(0, 2000) for _ in shown], r.choice([Qt.Horizontal, Qt.Vertical]))
    elif op == "window":
        w.move(r.randint(-400, 1200), r.randint(-300, 800))
        w.resize(r.randint(320, 2400), r.randint(240, 1400))
    elif op == "minimize":
        w.showMinimized()
        pump(QApplication.instance(), 0.01)
        w.showNormal()
    else:  # save and restore the whole layout, as switching workspaces does
        w.restoreState(w.saveState())


def a_scene(r, w):
    op = r.choice(["preset", "preset", "new"])
    if op == "new":
        w.new_scene()
    else:
        w.load_preset(r.choice(["fluid_tank_gate", "dam_break", "heavy_splash"]), **PRESET_OPTS)


def a_agent(r, w):
    """An agent's call arrives over the live link in the middle of whatever the artist is doing."""
    from concurrent.futures import Future

    names = w.engine.scene.object_names()
    obj = r.choice(names) if names else "ghost"
    op = r.choice(["set", "set", "step", "read", "undo", "pause", "panel_undo", "bad", "look"])
    if op == "pause":
        w.agent_panel.allow.setChecked(not w.agent_panel.allow.isChecked())
    elif op == "panel_undo":
        w.agent_panel.undo_btn.click()
    else:
        call = {"set": ("translate_object", {"name": obj, "offset": [r.uniform(-0.05, 0.05), 0.0, 0.0]}),
                "step": ("step", {"frames": r.randint(1, 3)}), "read": ("describe_scene", {}),
                "undo": ("undo", {}), "look": ("scene_image", {"width": 160}), "bad": ("set_param", {"name": obj, "param": "density", "value": -1})}[op]
        w._agent_request(*call, Future())


def a_pyro(r, w):
    """Drop a smoke or fire preset, kept coarse so CPU cooks stay quick; a second one must be refused politely."""
    from orrunfx.gas.presets import PYRO_PRESETS

    w.add_pyro(r.choice(list(PYRO_PRESETS)), scale=0.25, detail=0.5)


def a_flags(r, w):
    """Toggle display, bypass and template flags by strip, hotkey and command, then scrub, as a TD would."""
    nodes = list(w.engine.scene.graph["nodes"])
    if not nodes:
        return
    k = r.choice(nodes)
    flag = r.choice(["display", "bypass", "template"])
    op = r.choice(["toggle", "toggle", "hotkey", "scrub", "status"])
    if op == "toggle":
        w.toggle_flag(k, flag)
    elif op == "hotkey":
        w.node_view.select_node(k)
        w._on_graph_node(k)
        w.node_view.setFocus()
        QTest.keyClick(w.node_view, {"bypass": Qt.Key_Q, "template": Qt.Key_W, "display": Qt.Key_R}[flag])
    elif op == "scrub":
        w.go_to(r.randint(0, 48))
    else:
        w._refresh_flags()


def a_metal_sheet(r, w):
    """Add a metal sheet (the "metal" solver), or select and delete one."""
    sheets = [m.name for m in w.engine.scene.metal_sheets]
    if sheets and r.random() < 0.5:
        w.node_view.select_node(None)
        w.select(r.choice(sheets))
        w.delete_selected()
    else:
        w.add_object("metal_sheet")


ACTIONS = [
    (a_click_viewport, 6), (a_drag_viewport, 5), (a_wheel, 2), (a_key, 10), (a_undo_burst, 5), (a_select, 6),
    (a_edit_param, 6), (a_add_node, 5), (a_wire, 6), (a_delete_in_editor, 4), (a_drag_node, 3),
    (a_drag_socket, 4), (a_node_param, 5), (a_timeline, 8), (a_window, 4), (a_panels, 6), (a_scene, 1),
    (a_agent, 4), (a_spreadsheet, 4), (a_geometry_chain, 3), (a_animate, 5), (a_flags, 4), (a_metal_sheet, 1),
    (a_pyro, 1),
]  # fmt: skip


# -- invariants -------------------------------------------------------------------------------------
def check_consistent(w):
    scene, graph = w.engine.scene, w.engine.scene.graph
    assert set(w.node_view.items_by_id) == set(graph["nodes"]), "node editor out of step with the graph"
    edges = {(e.edge["from"], e.edge["out"], e.edge["to"], e.edge["in"]) for e in w.node_view.edges}
    assert edges == {(e["from"], e["out"], e["to"], e["in"]) for e in graph["links"]}, "wires out of step"
    G.Graph(graph).validate()
    names = scene.object_names()
    assert len(names) == len(set(names)), f"duplicate object names {names}"
    shown = [w.outliner.topLevelItem(i).child(k).data(0, Qt.UserRole)
             for i in range(w.outliner.topLevelItemCount()) for k in range(w.outliner.topLevelItem(i).childCount())]
    assert sorted(n for n in shown if n) == sorted(names), "outliner out of step with the scene"
    assert w.selected is None or w.selected in names, f"selection {w.selected!r} points at nothing"
    assert w.viewport.hidden <= set(names)
    for d in docks(w):  # every panel still belongs to the window, whatever was done to it
        owner = d.parent()
        while owner is not None and owner is not w:  # floating tab groups sit in a Qt group window
            owner = owner.parent()
        assert owner is w and d.widget() is not None, f"panel {d.objectName()} came loose from the window"
    # the cooked scene matches a fresh cook of the graph
    fresh = G.Graph(graph).cook()
    assert [b.name for b in fresh.rigid_boxes] == [b.name for b in scene.rigid_boxes]
    assert [f.name for f in fresh.fluids] == [f.name for f in scene.fluids]
    assert [b.name for b in fresh.breakables] == [b.name for b in scene.breakables if b.shape == "box"]
    assert [g.name for g in fresh.gas_sources] == [g.name for g in scene.gas_sources]


def run_monkey(app, w, errors, seed, steps):
    r = random.Random(seed)
    funcs, weights = zip(*ACTIONS, strict=True)
    log = []
    for i in range(steps):
        f = r.choices(funcs, weights)[0]
        log.append(f.__name__)
        try:
            f(r, w)
        except Exception:  # a direct call raising is a bug too
            errors.items.append(f"step {i} {f.__name__}:\n{traceback.format_exc()}")
        pump(app, r.choice([0.0, 0.0, 0.01, 0.03]))
        if errors.items:
            break
    w.stop()
    settle(app, w)
    trail = " → ".join(log[-12:])
    assert not errors.items, f"seed {seed}: exception after {trail}\n\n" + "\n".join(errors.items)
    # worker failures from commands the engine refused are fine (they are messages to the user);
    # anything that is not a CommandError is a crash in the engine
    crashes = [m for m in w.failures if "Traceback" in m or "Error:" in m and "CommandError" not in m]
    assert not crashes, f"seed {seed}: worker crashed after {trail}\n" + "\n".join(crashes)
    try:
        check_consistent(w)
    except AssertionError as e:
        activity = [w.log.item(i).text() for i in range(max(0, w.log.count() - 15), w.log.count())]
        raise AssertionError(f"seed {seed}, after {' → '.join(log[-20:])}: {e}\nactivity: {activity}") from None


@pytest.mark.parametrize("seed", SEEDS)
def test_monkey(app, window, errors, seed):
    run_monkey(app, window, errors, seed, STEPS)


# -- targeted bursts ----------------------------------------------------------------------------------
def test_rapid_undo_redo_does_not_desync(app, window, errors):
    w = window
    for i in range(6):
        w.add_node("array", [100.0 * i, 300.0])
    w.add_link("heavy", "objects", "array1", "objects")
    w.add_link("array1", "objects", "rigid_solver", "objects")
    settle(app, w)
    for _ in range(40):
        w.undo()
    for _ in range(40):
        w.redo()
    for _ in range(25):
        w.undo()
        w.redo()
        w.undo()
    settle(app, w)
    assert not errors.items, "\n".join(errors.items)
    check_consistent(w)


def test_many_nodes(app, window, errors):
    w = window
    w.add_node("merge", [400.0, 400.0])
    settle(app, w)
    for i in range(60):
        w.add_node("rigid_box", None)
    settle(app, w)
    assert len(w.engine.scene.rigid_boxes) == 63
    for i in range(20):
        w.node_view.select_node(f"box{i + 1}")
        w._on_graph_node(f"box{i + 1}")
        w.select(f"box{i + 1}")
        w.delete_selected()
    settle(app, w)
    assert not errors.items, "\n".join(errors.items)
    assert len(w.engine.scene.rigid_boxes) == 43
    check_consistent(w)


def test_hammering_keys_while_cooking(app, window, errors):
    w = window
    w.cook_to(20)
    for i in range(80):
        QTest.keyClick(w, [Qt.Key_Right, Qt.Key_Left, Qt.Key_Space, Qt.Key_Z, Qt.Key_X][i % 5],
                       Qt.ControlModifier if i % 5 == 3 else Qt.NoModifier)
        names = w.engine.scene.object_names()
        if i % 10 == 0 and names:  # X may have deleted everything; that is fine
            w.select(names[0])
            if w.selected is None:
                continue
            # both kinds have a density; the test must not read the engine itself, the worker may be mid-undo
            w._edit(w.selected, "density", None, 500.0 + i)
        pump(app, 0.005)
    w.stop()
    settle(app, w)
    assert not errors.items, "\n".join(errors.items)
    check_consistent(w)


def test_rearranging_panels_while_playing_and_cooking(app, window, errors):
    """Drag panels around, float, re-dock and resize the window while the sim plays and the graph cooks."""
    w = window
    r = random.Random(7)
    w.cook_to(12)
    w.toggle_play()
    for i in range(150):
        a_panels(r, w)
        if i % 3 == 0:  # keep clicking and editing in between
            r.choice([a_click_viewport, a_key, a_node_param, a_drag_node, a_edit_param, a_wire])(r, w)
        if i % 25 == 0:
            w.cook_to(r.randint(0, 20))
            if not w.play_timer.isActive():  # keep it playing the whole time
                w.toggle_play()
        pump(app, r.choice([0.0, 0.005, 0.02]))
        assert not errors.items, f"step {i}:\n" + "\n".join(errors.items)
    w.stop()
    settle(app, w)
    assert not errors.items, "\n".join(errors.items)
    crashes = [m for m in w.failures if "Traceback" in m or "Error:" in m and "CommandError" not in m]
    assert not crashes, "\n".join(crashes)
    check_consistent(w)
    # every panel can be brought back and used after all that
    for d in docks(w):
        d.setFloating(False)
        d.show()
    w.set_workspace("Layout")
    pump(app, 0.05)
    w.add_node("rigid_box", None)
    settle(app, w)
    check_consistent(w)

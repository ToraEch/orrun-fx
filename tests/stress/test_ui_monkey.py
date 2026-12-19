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
import tempfile
import time
import numpy as np
import traceback
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("ORRUNFX_NO_UPDATE_CHECK", "1")  # Help > Check for Updates answers without asking GitHub
os.environ.setdefault("ORRUNFX_LIVESIM_STACKS", "240")  # a sim process stuck on one request logs where it is
pytest.importorskip("PySide6")
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent, QWheelEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QDockWidget  # noqa: E402

from orrunfx_testing import wait_until  # noqa: E402
from orrunfx.app.main_window import WORKSPACE_DOCKS, MainWindow  # noqa: E402
from orrunfx.app.stage.window import VERBS as STAGE_VERBS  # noqa: E402
from orrunfx.core import nodegraph as G  # noqa: E402
from orrunfx.hair.nodes import BRUSHES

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
            activity = [w.log.item(i).text() for i in range(max(0, w.log.count() - 15), w.log.count())]
            import faulthandler
            import sys

            faulthandler.dump_traceback(file=sys.stderr, all_threads=True)  # where the worker thread is stuck
            live = getattr(w.worker, "live", None)  # and the sim process, when the worker waits on it
            if live is not None:
                print(f"sim process (alive {live.alive}, frame {live.frame}), last output:\n{live.log}", file=sys.stderr)
            pytest.fail(f"the window never went idle in {timeout} s: {w.pending} command(s) still unanswered; "
                        f"working on {getattr(w, '_work', None)!r}; cooking {w.cooking!r}\nactivity: {activity}")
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
    elif r.random() < 0.5:
        w.node_view.scale(*(r.choice([0.8, 1.25]),) * 2)
    else:  # real notches through wheelEvent: scaled card pictures, the settle timer, overview blocks far out
        vp = w.node_view.viewport()
        at = QPointF(r.uniform(0, vp.width()), r.uniform(0, vp.height()))
        for _ in range(r.randint(1, 8)):
            ev = QWheelEvent(at, vp.mapToGlobal(at), QPoint(0, 0), QPoint(0, r.choice([-240, -120, 120, 240])),
                             Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
            QApplication.sendEvent(vp, ev)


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
    # the sockets the card draws: a zone's pairing socket is drawn as the zone region, not as a socket (N4)
    names = [(n, False) for n in item.lay.outputs] + [(n, True) for n in item.lay.inputs]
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


_PROP: list = []


def _test_prop() -> Path:
    """A small textured glTF (orrunfx_gltf), written once per run into a temporary folder."""
    if not _PROP:
        from orrunfx_gltf import write_prop

        _PROP.append(write_prop(Path(tempfile.mkdtemp(prefix="monkey-prop-"))))
    return _PROP[0]


_SCAN: list = []


def _test_scan() -> Path:
    """A small OBJ scan (orrunfx_gltf.write_scan), written once per run; its fit uses the coarse skin grid."""
    if not _SCAN:
        from orrunfx_gltf import write_scan

        os.environ["ORRUNFX_SCAN_SKIN_GRID"] = "coarse"
        _SCAN.append(write_scan(Path(tempfile.mkdtemp(prefix="monkey-scan-"))))
    return _SCAN[0]


def a_window(r, w):
    op = r.choice(["resize", "workspace", "workspace_key", "show", "character", "view", "display", "maximize",
                   "maximize_dock", "pin", "palette", "dock", "repeatable", "components", "updates", "shading",
                   "view_mode_options", "create", "start", "menus", "shelf",
                   "wedge", "save", "solid", "groom", "shader_check", "field_physical", "field_hardware", "field_collider", "field_pick",
                   "stage", "bake", "grab", "tab_menu", "export", "prop", "scan"])
    if op == "grab":  # G: the selection follows the mouse; a click places it, Esc puts it back
        w.grab_selected()
        if w.viewport._grabbing:
            for _ in range(r.randint(0, 3)):  # arrows nudge during G (Shift fine); the Lens follows live
                w.viewport.nudge_grab(r.choice(list(w.viewport.NUDGE)), fine=r.random() < 0.5)
            w.viewport.end_grab(keep=r.random() < 0.5)
    elif op == "tab_menu":  # the Graph's Tab menu: type to filter, Enter adds the first match
        m = w.node_view.add_menu()
        m.search.setText(r.choice(["rigid", "box", "sol", "zzz", ""]))
        if r.random() < 0.3:
            m.search.returnPressed.emit()
        m.deleteLater()
    elif op == "export":  # File > Export: refresh the greyed reasons, try one (a refused one says why)
        from orrunfx.app import export as EX

        EX.refresh(w)
        kind = r.choice(list(EX.KINDS))
        EX.export(w, kind, str(Path(tempfile.gettempdir()) / f"monkey_{EX.KINDS[kind][1]}"))
        if w.selected_node and r.random() < 0.3:  # a solver's Lens: click what it simulates to select it
            from PySide6.QtWidgets import QPushButton

            rows = [b for b in w.params.findChildren(QPushButton) if "  ·  " in b.text()]
            if rows:
                r.choice(rows).click()
    elif op == "bake":  # Bake (a separate process); short, so the run stays quick; a second press is refused
        w.bake(end=r.randint(1, 3))
        if r.random() < 0.3:
            w.bake_btn.click()
    elif op == "resize":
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
    elif op == "wedge":  # one-click wedge on a box's density; stopped half the time
        boxes = [b.name for b in w.engine.scene.rigid_boxes]
        if boxes and w.wedge_run is None and not w.busy:
            run = w.wedge(r.choice(boxes), "density", None, [300.0, 900.0], frame=1,
                          folder=str(Path(tempfile.gettempdir()) / "orrunfx-monkey-wedge"), show=False)
            if r.random() < 0.5:
                run.cancel()
    elif op == "prefs":  # Preferences change live (and back)
        pick = r.choice(["set", "set", "reset"])
        p = w.prefs
        if pick == "reset":
            p.reset_all()
        else:
            key = r.choice([k for k in p.settings if k not in ("paths.autosave", "paths.logs", "system.device",
                                                                "theme.colours", "components.home", "save.auto_save")])
            s = p.setting(key)
            if s.kind == "bool":
                p.set(key, not p.get(key))
            elif s.kind == "choice":
                p.set(key, r.choice(s.options()))
            elif s.kind in ("int", "float"):
                p.set(key, r.uniform(s.lo, min(s.hi, (s.lo or 0) + 10 * (s.step or 1))))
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
    elif op == "shading":  # Wire, Solid, X-ray, Heatmap, Color, Debug or Lit (film look)
        w.shading_buttons[r.choice(list(w.shading_buttons))].click()
    elif op == "view_mode_options":  # Heatmap's quantity (Z menu or the bottom arm's scale) and Color's grouping
        from orrunfx.app import view_modes as VM

        if r.random() < 0.5:
            w.set_heat(r.choice(list(VM.HEAT_QUANTITIES)))
        else:
            w.set_color_by(r.choice(list(VM.COLOR_BY)))
    elif op == "solid":  # Solid's lighting, matcap, cavity and outline, from the header arrow's menu
        from orrunfx.app import matcap as MC

        w.set_solid(**r.choice([{"light": r.choice(["studio", "matcap", "flat"])},
                                {"light": "matcap", "matcap": r.choice(MC.NAMES)},
                                {"cavity": r.random() < 0.5}, {"outline": r.random() < 0.5},
                                {"tint": r.random() < 0.5}]))
    elif op == "stage":  # Stage (the only layout): its drawers and verbs
        if r.random() < 0.15:  # the rail's fold for unbuilt verbs, or the X on an open drawer
            if w.stage_open and r.random() < 0.5:
                w.stage.drawers[r.choice(w.stage_open)].close_btn.click()
            else:
                w.stage.more_btn.click()
        elif r.random() < 0.5:
            w.toggle_drawer(r.choice(["Find", "Pattern", "Lens", "Timeline", "Graph"]))
        elif r.random() < 0.3:  # F6 / Shift+F6 area cycle, F10 menus (closed again), Ctrl+K toggle, Quick start
            k = r.choice(["f6", "shift_f6", "f10", "palette", "quick"])
            if k in ("f6", "shift_f6"):
                w.cycle_area(back=k == "shift_f6")
            elif k == "f10":
                w.open_menus()
                w.stage_menu.hide()
            elif k == "palette":
                w.open_palette()
                w.open_palette()
            else:
                w.show_quick_start()
                w.quick_start.close()
        elif r.random() < 0.5:  # the bottom arm (mini ruler, frame, selection) and the view-mode leg (Gamma)
            k = r.choice(["ruler", "ruler_key", "view_mode", "frame", "selection", "edit_box", "hover", "walk",
                          "tools"])
            if k == "ruler":
                w.stage.ruler.scrubbed.emit(r.randint(0, max(1, w.end_frame)))
            elif k == "ruler_key":
                QTest.keyClick(w.stage.ruler, r.choice([Qt.Key_Left, Qt.Key_Right]),
                               r.choice([Qt.NoModifier, Qt.ShiftModifier]))
            elif k == "view_mode":
                w.stage.view_buttons[r.choice(list(w.stage.view_buttons))].click()
            elif k == "frame":
                w.stage.frame_btn.click()
            elif k == "edit_box":  # the selection's edit box (Gamma phase 3): a field stepped, an action, the grip
                box = w.sel_layer.box
                if box.isVisible() and box.name:
                    j = r.random()
                    if j < 0.5 and box.fields:
                        f = r.choice(list(box.fields.values()))
                        QTest.keyClick(f, r.choice([Qt.Key_Up, Qt.Key_Down]), r.choice([Qt.NoModifier, Qt.ShiftModifier]))
                        f.committed.emit(f.value)  # as the step timer would, without waiting for it
                    elif j < 0.8:
                        box.buttons[r.choice(list(box.buttons))].click()
                    else:
                        box.grip.moved.emit(QPoint(r.randint(-50, 2000), r.randint(-50, 1200)))
            elif k == "walk":  # the bottom arm's ‹ › walk the scene (panels round)
                r.choice([w.stage.prev_btn, w.stage.next_btn]).click()
            elif k == "tools":  # the verb leg's foot shows or hides the verb's tools beside the verb
                w.stage.tool_btn.click()
            elif k == "hover":  # the hover box follows the object under the mouse
                w.viewport._hover_at(QPointF(r.uniform(0, w.viewport.width()), r.uniform(0, w.viewport.height())))
            else:
                w.stage.chip.click()
        else:
            b = w.stage.verb_buttons[r.choice(list(w.stage.verb_buttons))]
            if b.isEnabled():
                b.click()
    elif op == "shader_check":  # library-material spheres in front of the scene (View > Shading)
        w.act_shader_check.toggle()
    elif op == "field_physical":  # Simulate > Make Physical Parts from Field, on whatever is selected
        g = w.engine.scene.graph or {"nodes": {}}
        if "monkey_part" not in g["nodes"] and r.random() < 0.5:
            w.send("create_node", type="field_sphere", name="monkey_ball", params={"radius": 0.1, "center": [0, 0, 1]})
            w.send("create_node", type="field_material", name="monkey_part", params={"material": "oak"})
            w.send("connect", source="monkey_ball", output="field", target="monkey_part", input="field")
        elif "monkey_part" in g["nodes"] and r.random() < 0.5:
            w.selected_node = "monkey_part"
        if "monkey_part_monkey_part" not in w.engine.scene.object_names():  # a second run would clash names
            w.act_field_physical.trigger()
    elif op == "field_hardware":  # Simulate > Make Cloth Hardware from Field, on whatever is selected
        g = w.engine.scene.graph or {"nodes": {}}
        if "monkey_clasp" not in g["nodes"] and r.random() < 0.5:
            w.send("create_node", type="field_box", name="monkey_clasp",
                   params={"size": [0.04, 0.005, 0.03], "center": [0, 0, 1]})
        elif "monkey_clasp" in g["nodes"] and r.random() < 0.5:
            w.selected_node = "monkey_clasp"
        w.act_field_hardware.trigger()
    elif op == "field_collider":  # Simulate > Use Field As Collider (FS4), on whatever is selected
        g = w.engine.scene.graph or {"nodes": {}}
        if "monkey_mould" not in g["nodes"] and r.random() < 0.5:
            w.send("create_node", type="field_box", name="monkey_mould",
                   params={"size": [0.3, 0.3, 0.05], "center": [0, 0, 0.5]})
        elif "monkey_mould" in g["nodes"] and r.random() < 0.5:
            w.selected_node = "monkey_mould"
        w.act_field_collider.trigger()
    elif op == "field_pick":  # F4: click a field surface (or nothing) to select the node that made it
        g = w.engine.scene.graph or {"nodes": {}}
        w.pick_node(r.choice([*list(g["nodes"])[:8], "no_such_node"]))
        if r.random() < 0.3:  # a field modeling tool (Pull, Bevel, Slot, Loop Cut), then a gesture at the centre
            kind = r.choice(list(w.FIELD_TOOLS))
            if kind == "draw":
                w.set_draw_cut(shape=r.choice(w.DRAW_SHAPES), mode=r.choice(w.DRAW_MODES),
                               depth=r.uniform(0.005, 0.1), grid=r.choice([0.0, 0.01]))
            elif kind in ("bevel", "edgebevel") and r.random() < 0.5:  # the profile: picked, or C switches it
                w.set_bevel_mode(r.choice([*w.BEVEL_MODES, None]))
            else:
                w.set_field_tool(kind)
            live = w.viewport.overlay_field
            if live is not None:
                c = (np.asarray(live.lo) + np.asarray(live.hi)) / 2
                fd = {"node": live.node, "origin": [float(c[0]), float(c[1]), 5.0], "direction": [0.0, 0.0, -1.0],
                      "amount": r.uniform(-0.05, 0.05),
                      "end": ([float(c[0]) + 0.1, float(c[1]), 5.0], [0.0, 0.0, -1.0])}
                if kind == "draw":  # points on the top of the field's box (a miss is refused, never a crash)
                    top = float(live.hi[2])
                    fd["points"] = [[float(c[0]) + dx, float(c[1]) + dy, top]
                                    for dx, dy in ((0, 0), (0.05, 0.03), (0.0, 0.06))[: r.choice([2, 3])]]
                w._field_gesture(kind, fd)  # a miss or a refused gesture lands in the log, never a crash
            w.set_tool("select")
    elif op == "show":  # mesh, surfels or compare, in any workspace
        w.show_buttons[r.choice(list(w.show_buttons))].click()
    elif op == "prop":  # File > Import Textured Prop with a small textured glTF (no dialog: the path is given)
        w.import_prop(str(_test_prop()))
    elif op == "scan":  # File > Import Scanned Skin with a small OBJ scan, then Skin Adjust on it (no dialog)
        w.import_scan_skin(str(_test_scan()))
        if r.random() < 0.7:  # queued behind the import; a refusal (no node yet) lands in the log
            w.send("field_skin_adjust", node="scan", tan=r.uniform(-1, 1), flush=r.uniform(-1, 1),
                   age=r.random(), gloss=r.uniform(-1, 1), hair=r.uniform(0, 2))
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
        if r.random() < 0.5:
            w.setFocus()
            QTest.keyClick(w, Qt.Key_F3)  # Blender's search key opens the same palette
        else:
            w.open_palette()
        w.palette.input.setText(r.choice(["", "pre", "undo", "zz", "node"]))
        QTest.keyClick(w.palette.input, Qt.Key_Escape)
    elif op == "groom":  # the Groom tool: a stroke on whatever is shown (no groom -> a notice)
        w.set_tool("groom")
        pts = [[r.uniform(-0.2, 0.2), r.uniform(-0.2, 0.2), r.uniform(0.7, 1.1)] for _ in range(r.randint(2, 5))]
        if r.random() < 0.4:  # the Groom verb, then a brush picked on the shelf's Groom tab
            if getattr(w, "stage", None) is not None:
                w._stage_verb("Groom")
            else:
                w.set_workspace("Groom")
            w.set_groom_brush(r.choice(BRUSHES))
        w._on_groom(pts, invert=r.random() < 0.3, smooth=r.random() < 0.3)  # Shift: smooth
        if r.random() < 0.3:
            w.escape()  # Esc with no stroke puts the brush down
        if r.random() < 0.5:  # F / Shift+F brush adjust, kept or cancelled
            w.viewport.start_groom_adjust(r.choice(["radius", "strength"]))
            w.viewport._end_groom_adjust(keep=r.random() < 0.5)
        w.set_tool("select")
    elif op == "save":  # Ctrl+S: asks once, then saves in place (the dialog is answered for it)
        from orrunfx.app import main_window as MW

        path = str(Path(tempfile.gettempdir()) / f"monkey_{r.randint(0, 3)}.orrun")
        real = MW.QFileDialog.getSaveFileName
        MW.QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (path, ""))
        try:
            w.act_save_quick.trigger()
        finally:
            MW.QFileDialog.getSaveFileName = real
    elif op == "repeatable":
        w.repeat_badge.click()
    elif op == "updates":  # Help > Check for Updates (offline answer: ORRUNFX_NO_UPDATE_CHECK), then close its box
        from orrunfx.app import main_window as MW

        w.act_check_updates.trigger()
        wait_until(lambda: [b for b in w.findChildren(MW.QMessageBox) if b.isVisible()], 10,
                   pump=QApplication.processEvents)
        for b in w.findChildren(MW.QMessageBox):
            b.close()
    elif op == "components":  # Help > Components: tick things about, never start a download
        d = w.show_components()
        for row in d.rows.values():
            if row.check.isEnabled() and r.random() < 0.5:
                row.check.setChecked(not row.check.isChecked())
            if row.accept is not None and r.random() < 0.5:
                row.accept.setChecked(not row.accept.isChecked())
        if r.random() < 0.3:  # what "Check for updates" does with its answer (no lookup online)
            d.on_updates({cid: "9.9" for cid in d.rows if d.rows[cid].status.installed and r.random() < 0.5})
        d.refresh()
        d.close()
    else:
        a_panels(r, w)


AREAS = [Qt.LeftDockWidgetArea, Qt.RightDockWidgetArea, Qt.TopDockWidgetArea, Qt.BottomDockWidgetArea]


def docks(w) -> list[QDockWidget]:
    return [w.outliner_dock, w.params_dock, w.log_dock, w.node_dock, w.pattern_dock]


def a_stage_bits(r, w):
    """Stage pieces from the 12-13 judge fixes: the Graph's Frame all, a side drawer's resize grip, a verb, a
    plain-word search, and A/H over the graph."""
    st = getattr(w, "stage", None)
    if st is None:
        return
    op = r.choice(["frame", "resize", "verb", "search", "keys", "mode"])
    if op == "frame" and hasattr(w, "graph_frame_btn"):
        w.graph_frame_btn.click()
    elif op == "resize":
        n = r.choice([n for n, d in st.drawers.items() if d.resizable])
        st.resize_drawer(n, None if r.random() < 0.2 else r.randint(-100, 3000))
    elif op == "verb":
        w._stage_verb(r.choice([v.name for v in STAGE_VERBS if v.workspace]))
    elif op == "search":
        from orrunfx.app.palette import rank

        rank(r.choice(["garment", "sew a shirt", "water", "zz", ""]), w.palette_entries())
    elif op == "keys":
        QTest.keyClick(w.node_view, r.choice([Qt.Key_A, Qt.Key_H, Qt.Key_Home]))
    elif op == "mode":  # the mode row (M1): Object, Edit (needs a shown field), Sculpt and Rig say they are not ready
        b = r.choice(list(st.mode_buttons.values()))
        if b.isVisible() and b.isEnabled():
            b.click()


def a_panels(r, w):
    """Rearrange panels the way a user drags them around: float, move, re-dock, tab, split, close, reopen."""
    d = r.choice(docks(w))
    op = r.choice(["float", "move", "redock", "tabify", "split", "hide", "show", "size", "window", "minimize",
                   "state", "header"])  # fmt: skip
    if op == "header":  # the panel's own title-bar buttons: put back, close, or a double-click on the title
        pick = r.choice(["dock", "close", "dblclick"])
        if pick == "dock" and d.dock_btn.isVisible():
            d.dock_btn.click()
        elif pick == "close" and d.isVisible():
            d.close_btn.click()
        elif pick == "dblclick" and d.titleBarWidget() is not None and d.isVisible():
            QTest.mouseDClick(d.titleBarWidget(), Qt.LeftButton)
    elif op == "float":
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


def _trace_picture(r) -> str:
    """A small picture of one to three random blobs on paper, for the Trace button."""
    import tempfile

    from PySide6.QtGui import QColor, QImage, QPainter

    img = QImage(240, 160, QImage.Format_RGB32)
    img.fill(QColor(245, 242, 235))
    p = QPainter(img)
    for _ in range(r.randint(1, 3)):
        col = QColor(r.randrange(160), r.randrange(160), r.randrange(160))
        p.setPen(col)
        p.setBrush(col)
        x, y, a, b = r.randrange(200), r.randrange(120), r.randint(4, 90), r.randint(4, 70)
        (p.drawEllipse if r.random() < 0.5 else p.drawRect)(x, y, a, b)
    p.end()
    path = tempfile.NamedTemporaryFile(suffix=".png", delete=False).name
    img.save(path)
    return path


def a_pattern(r, w):
    """The 2D pattern window: any tool, clicks, drags, double-clicks and keys, then the garments go again
    (a cloth sim on the CPU is too slow for the timeline steps of the rest of the run).

    It never waits for the worker: earlier actions can leave a dozen builds and steps of a cloth-and-smoke scene
    queued at ~10 s a frame on a shared CPU, and draining that here, several times a run, pushed seeds past
    the 600 s test limit (issue 132). Commands queue in order, so the deletes still come after the edits."""
    from orrunfx.app.pattern_editor import TOOLS

    if r.random() < 0.3:
        w.set_workspace("Cloth")
    # stop any cook and edit at the start, where a pattern maker works anyway: no edit re-cooks frames
    w.go_to(0)
    w.cancel_cook()
    ed = w.pattern
    for _ in range(r.randint(1, 6)):
        ed.set_tool(r.choice([t[0] for t in TOOLS]))
        op = r.choice(["click", "drag", "double", "key", "wheel", "fabric", "mirror", "place", "trims", "cloth3d", "size",
                       "autosew", "trace"])
        a = rand_point(r, ed)
        if op == "click":
            QTest.mouseClick(ed, Qt.LeftButton, Qt.NoModifier, a)
        elif op == "drag":
            b = rand_point(r, ed)
            QTest.mousePress(ed, Qt.LeftButton, Qt.NoModifier, a)
            QTest.mouseMove(ed, b)
            QTest.mouseRelease(ed, Qt.LeftButton, Qt.NoModifier, b)
        elif op == "double":
            QTest.mouseDClick(ed, Qt.LeftButton, Qt.NoModifier, a)
        elif op == "key":
            QTest.keyClick(ed, r.choice([Qt.Key_Delete, Qt.Key_Return, Qt.Key_Escape, Qt.Key_F, Qt.Key_Home,
                                         Qt.Key_W, Qt.Key_R, Qt.Key_S, Qt.Key_B]))
        elif op == "wheel":
            ed.auto_frame = False
            ed.scale = max(20.0, ed.scale * r.choice([0.5, 2.0]))
        elif op == "fabric" and w.pattern_fabric.isEnabled():
            w.pattern_fabric.setCurrentIndex(r.randrange(w.pattern_fabric.count()))
            w._set_pattern_fabric()
        elif op == "mirror":
            w._mirror_pattern_panel()
        elif op == "trims":  # stitch style of a picked seam, fastener style of a picked fastener or the tool
            w.pattern_stitch.setCurrentIndex(r.randrange(w.pattern_stitch.count()))
            w._set_pattern_stitch()
            w.pattern_fastener.setCurrentIndex(r.randrange(w.pattern_fastener.count()))
            w._set_pattern_fastener()
        elif op == "size" and w.pattern_size.isEnabled():  # grading: add a size up or down, or switch size
            w.pattern_size.setCurrentIndex(r.randrange(w.pattern_size.count()))
            w._set_pattern_size()
        elif op == "cloth3d":  # a 3D cloth tool from the shelf's Cloth tab, then clicks on the 3D view
            from orrunfx.cloth.tools import CLOTH_TOOLS

            t = r.choice([t for t in CLOTH_TOOLS if t.kind != "action"])
            w.set_cloth_tool(t.key)
            for _ in range(r.randint(1, 3)):
                if t.kind in ("drag", "stroke"):  # Drag and Pinch: press, move, release
                    a, b = rand_point(r, w.viewport), rand_point(r, w.viewport)
                    QTest.mousePress(w.viewport, Qt.LeftButton, Qt.NoModifier, a)
                    QTest.mouseMove(w.viewport, b)
                    QTest.mouseRelease(w.viewport, Qt.LeftButton, Qt.NoModifier, b)
                else:
                    QTest.mouseClick(w.viewport, Qt.LeftButton, Qt.NoModifier, rand_point(r, w.viewport))
            if r.random() < 0.2:
                w.escape()
            if r.random() < 0.5:
                w.set_tool("select")
        elif op == "autosew":  # C4: the Auto sew button, on whatever the pattern holds now
            w._auto_sew()
        elif op == "trace":  # C4: trace panels from a picture of blobs (no dialogs: the picture and width given)
            w._trace_pattern(path=_trace_picture(r), width=r.choice([0.3, 1.0, 2.5]))
        elif op == "place":  # place on body: from the menu, or by clicking the 3D view with points shown
            w.pattern_place.setChecked(r.random() < 0.7)
            w._fill_place_menu()
            acts = [a for m in w.pattern_place_menu.actions() if m.menu() for a in m.menu().actions()]
            if acts and r.random() < 0.5:
                r.choice(acts).trigger()
            else:
                QTest.mouseClick(w.viewport, Qt.LeftButton, Qt.NoModifier, rand_point(r, w.viewport))
        pump(QApplication.instance(), 0.01)
    for g in list(w.engine.scene.garments):
        w.send("delete_object", name=g.name)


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
    op = r.choice(["set", "set", "step", "read", "undo", "pause", "panel_undo", "bad", "look", "script", "bad_script"])
    if op == "pause":
        w.agent_panel.allow.setChecked(not w.agent_panel.allow.isChecked())
    elif op == "panel_undo":
        w.agent_panel.undo_btn.click()
    else:
        call = {"set": ("translate_object", {"name": obj, "offset": [r.uniform(-0.05, 0.05), 0.0, 0.0]}),
                "step": ("step", {"frames": r.randint(1, 3)}), "read": ("describe_scene", {}),
                "undo": ("undo", {}), "look": ("scene_image", {"width": 160}), "bad": ("set_param", {"name": obj, "param": "density", "value": -1}),
                # code mode: a script is one undo step (panel_undo / undo take it back whole); a failing one changes nothing
                "script": ("run_script", {"label": "monkey", "code": f"for i in range(3):\n    translate_object(name={obj!r}, "
                                          f"offset=[{r.uniform(-0.02, 0.02):.4f}, 0.0, 0.0])\nlook(scene_image(width=160))"}),
                "bad_script": ("run_script", {"code": f"translate_object(name={obj!r}, offset=[0.01, 0, 0])\n"
                                              f"set_param(name={obj!r}, param='density', value=-1)"})}[op]
        w._agent_request(*call, Future())


def a_pyro(r, w):
    """Drop a smoke or fire preset, kept coarse so CPU cooks stay quick; a second one must be refused politely.
    Detail 0.25 gives each preset 8x fewer voxels than 0.5 (5k-85k): at 0.5 the Thruster cooked 5 s a frame here
    (1.7 s at 0.25), so a 117-frame cook ran past settle()'s hang detector on a busy runner (issue 259)."""
    from orrunfx.gas.presets import PYRO_PRESETS

    w.add_pyro(r.choice(list(PYRO_PRESETS)), scale=0.25, detail=0.25)


def a_mpm(r, w):
    """Drop sand, snow, mud or jelly (MPM); the first one adds a coarse MPM Domain. MPM runs on the sims' Vulkan kit
    (simkit), so the step is skipped where SlangPy is not installed (ui-stress installs only the app's core)."""
    import importlib.util

    if importlib.util.find_spec("slangpy") is None:
        return
    w.add_mpm(r.choice(["sand", "snow", "mud", "jelly"]))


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


def a_handles(r, w):
    """Select a node with handles, switch handles, and drag parts with the mouse, as an artist would."""
    from orrunfx.core import handles as H

    nodes = [k for k, n in w.engine.scene.graph["nodes"].items() if H.specs(n["type"])]
    if not nodes:
        w._graph_edit("create_node", type=r.choice(["grid", "sphere_mesh", "box_mesh", "line", "transform_geometry"]))
        return
    k = r.choice(nodes)
    w._on_graph_node(k)
    if w.handle_buttons and r.random() < 0.4:
        r.choice(w.handle_buttons).click()
    if not w.viewport.handles:
        return
    vp = w.viewport
    a = rand_point(r, vp)
    QTest.mousePress(vp, Qt.LeftButton, pos=a)
    for _ in range(r.randint(1, 6)):
        QTest.mouseMove(vp, rand_point(r, vp))
    QTest.mouseRelease(vp, Qt.LeftButton, pos=rand_point(r, vp))
    if r.random() < 0.3:  # straight at a part, so the drag code runs often
        g = vp.handles[0] if vp.handles else None
        if g is not None:
            part = r.choice(g.desc["parts"])
            w._on_handle(g, part, {"by": [r.uniform(-0.3, 0.3) for _ in range(3)]} if g.desc["kind"] != "rotate"
                         else {"by": r.uniform(-90, 90)}, r.random() < 0.5)


def a_pose(r, w):
    """Pose a character on its body: Pose tool, drag a joint, key, rest, mirror (the A6 control rig)."""
    chars = [n for n in w.engine.scene.object_names() if w.engine.get_object(n).get("kind") == "character"]
    if not chars:
        return
    w.selected = w.viewport.selected = r.choice(chars)
    w._fill_props()
    w.rig.set_on(r.random() < 0.85)
    g = next((g for g in w.viewport.handles if getattr(g, "rig", False)), None)
    if g is None:
        return
    op = r.choice(["drag", "drag", "look", "key", "rest", "mirror", "flip", "cancel"])
    parts = [p for p in w.rig.controls if p in w.rig.positions]
    if op in ("drag", "look") and parts:
        part = r.choice(parts if op == "drag" else [p for p in parts if p not in w.rig.ends] or parts)
        g.hot = part
        for i in range(r.randint(1, 4)):
            w._on_handle(g, part, {"by": [r.uniform(-0.4, 0.4) for _ in range(3)]}, i == 3)
        if w.rig.dragging:
            w._on_handle(g, part, {"by": [0.0, 0.0, 0.0]}, r.random() < 0.7) if r.random() < 0.5 else w._cancel_handle(g)
    elif op == "cancel":
        w._cancel_handle(g)
    else:
        {"key": w.rig.key, "rest": w.rig.reset, "mirror": w.rig.mirror, "flip": w.rig.flip}[op]()


def a_late_results(r, w):
    """Ask a worker for something, then make the answer stale before it lands (issue 388's pattern): pose with the
    live flesh and at once turn the tool off, move the selection or switch the flesh off; or toggle a flag and
    scrub at once so a geometry job is overtaken. A result must land on the GUI thread or be dropped, never
    reach what is gone (app/ui_results.py; ORRUNFX_CHECK_THREADS raises on a delivery off the GUI thread)."""
    from PySide6.QtWidgets import QApplication

    op = r.choice(["pose_off", "pose_deselect", "pose_flesh_off", "flags_scrub"])
    if op == "flags_scrub":
        nodes = list(w.engine.scene.graph["nodes"])
        if nodes:
            w.toggle_flag(r.choice(nodes), r.choice(["display", "template"]))
            w.go_to(r.randint(0, 48))
        QApplication.processEvents()
        return
    chars = [n for n in w.engine.scene.object_names() if w.engine.get_object(n).get("kind") == "character"]
    if not chars:
        return
    w.selected = w.viewport.selected = r.choice(chars)
    w._fill_props()
    w.rig.set_on(True)
    w.rig.set_flesh(True)
    g = next((g for g in w.viewport.handles if getattr(g, "rig", False)), None)
    parts = [p for p in w.rig.controls if p in w.rig.positions]
    if g is not None and parts:
        part = r.choice(parts)
        g.hot = part
        w._on_handle(g, part, {"by": [r.uniform(-0.3, 0.3) for _ in range(3)]}, True)
    if op == "pose_off":
        w.rig.set_on(False)
    elif op == "pose_deselect":
        w.selected = w.viewport.selected = None
        w._fill_props()
    else:
        w.rig.set_flesh(False)
    for _ in range(r.randint(0, 5)):  # sometimes the stale answer lands at once, sometimes later
        QApplication.processEvents()


def a_dope(r, w):
    """Animate a character (A7): Dope Sheet key moves, copies, mirrored pastes and deletes, several keys moved,
    stretched and deleted at once, onion skins, live flesh, the pose library (blended, and other bodies'); a limb's
    keys on their own, muscle channels (Lens, Dope Sheet, effort from motion), skin ghosts and playblasts."""
    chars = [n for n in w.engine.scene.object_names() if w.engine.get_object(n).get("kind") == "character"]
    if not chars:
        return
    w.selected = w.viewport.selected = r.choice(chars)
    w._fill_props()
    d = w.dope
    op = r.choice(["move", "copy", "mirror", "delete", "many", "seek", "onion", "flesh", "save", "apply", "remove",
                   "limb", "muscle", "motion", "ghosts", "playblast", "mocap"])
    if op == "limb" and d.limbs:  # a limb's row: open it, and move or delete that limb's part of a key
        i = r.randrange(len(d.limbs))
        if len(d.limbs[i]["joints"]) > 1:
            d.toggle(i)
        row = ("joint", d.limbs[i]["joints"][0]) if len(d.limbs[i]["joints"]) == 1 else ("limb", d.limbs[i]["name"])
        ks = d.row_keys(row)
        if ks:
            d._pick(r.choice(ks), row, False)
            if r.random() < 0.3:
                d.delete_selected()
            else:
                w.slider.setValue(r.randint(0, w.slider.maximum()))
                d.to_playhead(d.row_keys(row)[0] if d.row_keys(row) else ks[0], copy=r.random() < 0.5)
        return
    if op == "muscle":  # key a muscle by hand (Lens), or edit its Dope Sheet row
        w.rig.joint = r.choice([*w.rig.controls, None]) if w.rig.controls else None
        ms = w.rig.muscles()[:8]
        if ms and (r.random() < 0.6 or not d.muscles):
            w.rig.key_muscle(r.choice(ms), r.random())
        elif d.muscles:
            m = r.choice(list(d.muscles))
            ks = d.row_keys(("muscle", m))
            if ks:
                d._pick(r.choice(ks), ("muscle", m), False)
                d.delete_selected() if r.random() < 0.5 else d.to_playhead(ks[0], copy=True)
        return
    if op == "motion":
        w.rig.set_from_motion(not w.rig.from_motion())
        return
    if op == "ghosts":
        w.rig.set_onion_count(r.randint(1, 3))
        return
    if op == "mocap":  # motion capture (A8): read a BVH or USD file, change a limb's mapping or the
        # follow-through, import every few frames
        name = w.selected
        if w.rig.motion_for(name) is None or r.random() < 0.3:
            clip = r.choice(["biped_walk.bvh", "biped_walk.usda"])
            w.rig.pick_motion(name, str(Path(__file__).parent.parent / "data" / "motion" / clip))
        m = w.rig.motion_for(name)
        if m is None:
            return
        if m["target"] and r.random() < 0.5:
            t = r.choice(m["target"])
            extra = ["follow"] if t["kind"] == "arm" else []
            w.rig.map_limb(t["key"], r.choice([None, *[s["key"] for s in m["source"]], *extra]), r.choice([0.0, 0.25, 0.5]))
        if r.random() < 0.3:
            w.rig.set_follow(r.choice([0.0, 0.3, 0.5, 1.0]))
        if r.random() < 0.2:
            w.rig.auto_map()
        w.slider.setValue(r.randint(0, w.slider.maximum()))
        w.rig.import_motion(r.choice([1, 2, 4]))
        return
    if op == "playblast":  # a short one, sometimes stopped part way
        import tempfile

        from orrunfx.app.playblast import Playblast

        f = r.randint(0, max(0, w.slider.maximum() - 2))
        pb = Playblast(w, f, f + 2, tempfile.mkdtemp(prefix="orrun-pb-"), r.choice(["pose", "cache"]))
        pb.run()
        if r.random() < 0.3:
            pb.cancel()
        return
    if op in ("move", "copy", "mirror", "delete") and d.keys:
        k = r.choice(d.keys)
        d.selected, d.extra = k["time"], []
        if op == "delete":
            d.delete_selected()
        else:
            w.slider.setValue(r.randint(0, w.slider.maximum()))
            d.to_playhead(k, copy=op != "move", mirror=op == "mirror")
    elif op == "many" and d.keys:
        d.select_all()
        times = d.selection()
        if r.random() < 0.2:
            d.delete_selected()
        elif r.random() < 0.5:
            w._graph_edit("char_rig_move_keys", name=d.name, times=times, by=r.choice([-1, 1]) * r.randint(1, 12) / d.fps)
        else:
            w._graph_edit("char_rig_scale_keys", name=d.name, times=times, factor=r.uniform(0.3, 2.5),
                          pivot=w.slider.value() / d.fps)
    elif op == "seek":
        d.on_seek(r.randint(0, w.slider.maximum()))
    elif op == "onion":
        w.rig.set_onion(not w.rig.onion)
    elif op == "flesh":
        w.rig.set_flesh(not w.rig.flesh_on)
    elif w.rig.on and w.rig.name and "tests/data" not in str(w.rig.package).replace("\\", "/"):
        names = w.rig.poses()  # (a package in the repo's test data never gets a library file)
        if op == "save":
            w.rig.save_pose(r.choice(["a", "b", "reach"]))
        elif op == "apply" and (names or w.rig.other_poses()):
            label, source = r.choice([(n, None) for n in names] + w.rig.other_poses())
            w.rig.apply_pose(label, r.choice([1.0, r.random()]), source)
        elif names:
            w.rig.delete_pose(r.choice(names))


def a_metal_sheet(r, w):
    """Add a metal sheet (the "metal" solver), or select and delete one."""
    sheets = [m.name for m in w.engine.scene.metal_sheets]
    if sheets and r.random() < 0.5:
        w.node_view.select_node(None)
        w.select(r.choice(sheets))
        w.delete_selected()
    else:
        w.add_object("metal_sheet")


def a_upgrade(r, w):
    """Press Upgrade on a node of an older version, when the scene has one (old scenes from the corpus)."""
    from PySide6.QtWidgets import QToolButton

    old = [k for k, n in w.engine.scene.graph["nodes"].items()
           if n.get("version", 1) < G.NODE_TYPES[n["type"]].version]
    if not old:
        return
    k = r.choice(old)
    w._on_graph_node(k)
    for b in w.params.findChildren(QToolButton):
        if b.objectName() == "upgradeButton" and b.isVisible():
            b.click()
            break


def a_assets(r, w):
    """Package a few nodes as an asset, add it, unpack it, as a TD tidying a network would."""
    from orrunfx.core import assets as AS

    nodes = w.engine.scene.graph["nodes"]
    packable = [k for k, n in nodes.items() if G.type_for(n).category in AS.INSIDE and not G.type_for(n).makes]
    op = r.choice(["package", "package", "unpack", "add", "menu"])
    if op == "package" and packable:
        sel = r.sample(packable, min(len(packable), r.randint(1, 3)))
        w.package_asset(sel, name=r.choice(["Rocks", "Lift", "Tidy", "Rocks"]))
    elif op == "unpack":
        assets = [k for k, n in nodes.items() if AS.is_asset(n["type"])]
        if assets:
            w.node_view.unpackRequested.emit(r.choice(assets))
    elif op == "add":
        types = [t for t in G.NODE_TYPES if AS.is_asset(t)]
        if types:
            w._graph_edit("create_node", type=r.choice(types))
    else:
        if packable:
            w.node_view.select_node(r.choice(packable))
        w.node_view.add_menu().deleteLater()


def a_edit_mode(r, w):
    """Edit mode on a field (M1, M2 cages): Tab in, pick elements, run a tool with typed numbers or cancel it,
    knife clicks, the pies, proportional editing, repair ops, Back to Parametric, Tab out. Refusals (an inset
    wider than its face, a bridge of one face) are expected and must not desync."""
    from orrunfx.fields.edit_commands import EDIT_COMMANDS  # noqa: F401 - the app imports it too

    em = w.edit_mode
    g = w.engine.scene.graph
    if em.mode != "edit":
        fields = [k for k, n in g["nodes"].items() if n["type"] in ("field_box", "field_cylinder", "field_edit")]
        if not fields:
            w._graph_edit("create_node", type="field_box", name="mk_hull")
            return
        if g.get("display") not in fields:
            w._graph_edit("set_node_flag", node=r.choice(fields), flag="display")
            return
        w.viewport.setFocus()
        QTest.keyClick(w.viewport, Qt.Key_Tab)
        return
    vp = w.viewport
    vp.setFocus()
    step = r.choice(["pick", "pick", "mode", "tool", "tool", "cage", "select", "repair", "panel", "out", "undo"])
    if step == "pick":
        feats = em.pickable()
        if feats:
            em.select([r.choice(feats).name], r.choice(["set", "add"]))
    elif step == "mode":
        QTest.keyClick(vp, r.choice([Qt.Key_1, Qt.Key_2, Qt.Key_3, Qt.Key_4]))
    elif step == "tool":
        key, mod = r.choice([(Qt.Key_G, Qt.NoModifier), (Qt.Key_E, Qt.NoModifier), (Qt.Key_I, Qt.NoModifier),
                             (Qt.Key_B, Qt.ControlModifier), (Qt.Key_R, Qt.ControlModifier), (Qt.Key_S, Qt.NoModifier),
                             (Qt.Key_R, Qt.NoModifier), (Qt.Key_V, Qt.NoModifier), (Qt.Key_X, Qt.NoModifier),
                             (Qt.Key_X, Qt.ControlModifier), (Qt.Key_E, Qt.ShiftModifier), (Qt.Key_O, Qt.NoModifier),
                             (Qt.Key_O, Qt.ShiftModifier)])
        QTest.keyClick(vp, key, mod)
        if em.modal is not None:
            for ch in r.choice(["2", "0.5", "-1", "", "12"]):
                QTest.keyClick(vp, ch)
            QTest.keyClick(vp, r.choice([Qt.Key_Return, Qt.Key_Return, Qt.Key_Escape]))
    elif step == "cage":  # M2: the knife, the merge / edge / extrude pies
        what = r.choice(["knife", "pie", "pie"])
        if what == "knife":
            QTest.keyClick(vp, Qt.Key_K)
            for _ in range(r.randint(0, 3)):
                QTest.mouseClick(vp, Qt.LeftButton, Qt.NoModifier, QPoint(r.randrange(max(1, vp.width())),
                                                                        r.randrange(max(1, vp.height()))))  # fmt: skip
            QTest.keyClick(vp, r.choice([Qt.Key_Return, Qt.Key_Escape, Qt.Key_Backspace]))
            if em.modal is not None:
                QTest.keyClick(vp, Qt.Key_Escape)
        else:
            key, mod = r.choice([(Qt.Key_M, Qt.NoModifier), (Qt.Key_E, Qt.ControlModifier), (Qt.Key_E, Qt.AltModifier)])
            QTest.keyClick(vp, key, mod)
            pie = em.pie
            if pie is not None and pie.isVisible():
                QTest.keyClick(pie, r.choice([Qt.Key_1, Qt.Key_2, Qt.Key_3, Qt.Key_4, Qt.Key_Escape]))
            if em.modal is not None:
                for ch in r.choice(["0.5", "45", ""]):
                    QTest.keyClick(vp, ch)
                QTest.keyClick(vp, r.choice([Qt.Key_Return, Qt.Key_Escape]))
    elif step == "select":
        key, mod = r.choice([(Qt.Key_A, Qt.NoModifier), (Qt.Key_A, Qt.AltModifier), (Qt.Key_Equal, Qt.ControlModifier),
                             (Qt.Key_Minus, Qt.ControlModifier), (Qt.Key_L, Qt.ControlModifier),
                             (Qt.Key_H, Qt.NoModifier), (Qt.Key_H, Qt.AltModifier), (Qt.Key_Z, Qt.AltModifier)])
        QTest.keyClick(vp, key, mod)
    elif step == "repair":
        en = em.edit_node()
        box = getattr(w, "edit_panel", None)
        if en and box is not None and box._ops and box._ops["ops"]:
            i = r.randrange(len(box._ops["ops"]))
            acts = [a for a in box.repair_menu(i).actions() if not a.isSeparator()]
            r.choice(acts).trigger()
    elif step == "panel":  # the Edit panel's buttons: key the op, expand/collapse the chain, insert at the end
        box = getattr(w, "edit_panel", None)
        if box is not None:
            btns = [box.key_btn, box.expand_btn, box.collapse_btn, box.insert_btn, box.param_btn]
            shown = [b for b in btns if b.isVisible() and b.isEnabled()]
            if shown:
                r.choice(shown).click()
    elif step == "undo":
        QTest.keyClick(vp, Qt.Key_Z, Qt.ControlModifier)
    else:
        QTest.keyClick(vp, Qt.Key_Tab)


def a_sculpt_mode(r, w):
    """Sculpt mode (M3): show a Character Body, enter Sculpt, drag strokes across the view, the keys (tissues 1-5,
    N, X, M, F radius, Shift+Space pie), the panel's buttons (brushes, falloff, stamp, mirror, tissues, New Layer,
    Driver), joint handles, undo, Tab out. A stroke that misses the body orbits as usual."""
    sm = w.sculpt_mode
    em = w.edit_mode
    g = w.engine.scene.graph
    if not sm.active:
        bodies = [k for k, n in g["nodes"].items() if n["type"] in ("character_body", "sculpt_layer")]
        if not bodies:
            w._graph_edit("create_node", type="character_body", name="mk_arm")
            return
        if g.get("display") not in bodies:
            w._graph_edit("set_node_flag", node=r.choice(bodies), flag="display")
            return
        em.set_mode("sculpt")
        return
    vp = w.viewport
    vp.setFocus()
    step = r.choice(["stroke", "stroke", "key", "panel", "panel", "joint", "undo", "out"])
    if step == "stroke":
        pts = sm.joints()
        if pts and r.random() < 0.8:  # along a bone, where the body is
            _n, b, par = r.choice(pts)
            a = dict((n, p) for n, p, _ in pts).get(par, b)
            xy, _z = sm._project(np.array([a + (b - a) * t for t in np.linspace(0.2, 0.8, 5)]))
            path = [QPoint(int(x), int(y)) for x, y in xy]
        else:
            path = [QPoint(r.randrange(max(1, vp.width())), r.randrange(max(1, vp.height()))) for _ in range(4)]
        mod = r.choice([Qt.NoModifier, Qt.NoModifier, Qt.ControlModifier, Qt.ShiftModifier])
        QTest.mousePress(vp, Qt.LeftButton, mod, path[0])
        for q in path[1:]:
            QApplication.sendEvent(vp, QMouseEvent(QEvent.MouseMove, QPointF(q), QPointF(vp.mapToGlobal(q)),
                                                   Qt.NoButton, Qt.LeftButton, mod))  # fmt: skip
        QTest.mouseRelease(vp, Qt.LeftButton, mod, path[-1])
    elif step == "key":
        key, mod = r.choice([(Qt.Key_1, Qt.NoModifier), (Qt.Key_2, Qt.NoModifier), (Qt.Key_3, Qt.NoModifier),
                             (Qt.Key_4, Qt.NoModifier), (Qt.Key_5, Qt.NoModifier), (Qt.Key_N, Qt.NoModifier),
                             (Qt.Key_X, Qt.NoModifier), (Qt.Key_M, Qt.NoModifier), (Qt.Key_F, Qt.NoModifier),
                             (Qt.Key_F, Qt.ShiftModifier), (Qt.Key_Space, Qt.ShiftModifier),
                             (Qt.Key_Escape, Qt.NoModifier)])  # fmt: skip
        QTest.keyClick(vp, key, mod)
        if sm.pie is not None and sm.pie.isVisible():
            QTest.keyClick(sm.pie, r.choice([Qt.Key_1, Qt.Key_2, Qt.Key_3, Qt.Key_Escape]))
        if sm.adjust is not None:
            QTest.mouseClick(vp, Qt.LeftButton, Qt.NoModifier, QPoint(r.randrange(max(1, vp.width())), 10))
    elif step == "panel":
        box = w.sculpt_panel
        if box is not None:
            btns = [*box.brush_buttons.values(), box.falloff_btn, box.stamp_btn, *box.sym_buttons.values(),
                    *box.tissue_buttons.values(), box.new_layer_btn, box.driver_btn]  # fmt: skip
            shown = [b for b in btns if b.isVisible() and b.isEnabled()]
            if shown:
                r.choice(shown).click()
    elif step == "joint":
        pts = sm.joints()
        if pts:
            _n, b, _par = r.choice(pts)
            xy, _z = sm._project(b[None])
            q0 = QPoint(int(xy[0, 0]), int(xy[0, 1]))
            q1 = q0 + QPoint(r.randint(-40, 40), r.randint(-40, 40))
            QTest.mousePress(vp, Qt.LeftButton, Qt.NoModifier, q0)
            QApplication.sendEvent(vp, QMouseEvent(QEvent.MouseMove, QPointF(q1), QPointF(vp.mapToGlobal(q1)),
                                                   Qt.NoButton, Qt.LeftButton, Qt.NoModifier))  # fmt: skip
            QTest.mouseRelease(vp, Qt.LeftButton, Qt.NoModifier, q1)
    elif step == "undo":
        QTest.keyClick(vp, Qt.Key_Z, Qt.ControlModifier)
    else:
        QTest.keyClick(vp, Qt.Key_Tab)


def a_rig_mode(r, w):
    """Rig mode (R1, R2a, R2b): the Rig button in the mode row, then the Rig box buttons and keys (bind, joint
    placing, key, kinematic/physical, rocks, pose keys, the Build/Pose/Weights sub-tools, bones, chains, IK/FK,
    mirror, auto bind, soft weights: Shift+click soft, lock, smooth, mirror weights, dual quaternion, brush size,
    undo) and drags (bone strokes, bone turns, weight strokes with Ctrl and Alt). Refusals (nothing picked, no rig
    yet, no soft parts) are expected."""
    rm = getattr(w, "rig_mode", None)
    stage = getattr(w, "stage", None)
    if rm is None or stage is None:
        return
    g = w.engine.scene.graph
    if not rm.active:
        fields = [k for k, n in g["nodes"].items() if n["type"].startswith("field_") or n["type"] in ("rig", "rig_pose")]
        if not fields:
            w._graph_edit("create_node", type="field_box", name="rk_part")
            return
        if g.get("display") not in fields:
            w._graph_edit("set_node_flag", node=r.choice(fields), flag="display")
            return
        stage.mode_buttons["rig"].click()
        return
    vp = w.viewport
    vp.setFocus()
    step = r.choice(["button", "button", "key", "key", "click", "drag", "undo", "out"])
    box = getattr(w, "rig_panel", None)
    if step == "button" and box is not None:
        btn = r.choice([box.bind_btn, box.joint_btn, box.key_btn, box.kinematic_btn, box.physical_btn, box.rocks_btn,
                        box.bone_btn, box.ik_btn, box.mirror_btn, box.ikfk_btn, box.autobind_btn,
                        *box.tool_buttons.values(), *box.soft_buttons])  # R2a: bone sub-tools; R2b: soft weights
        # R2b's soft weight buttons, by name (the coverage check reads names): lock, smooth, mirror, dual quaternion
        assert set(box.soft_buttons) == {box.lock_btn, box.smooth_btn, box.wmirror_btn, box.dq_btn}
        if btn.isVisible() and btn.isEnabled():
            btn.click()
    elif step == "key":
        key, mod = r.choice([(Qt.Key_B, Qt.NoModifier), (Qt.Key_J, Qt.NoModifier), (Qt.Key_I, Qt.NoModifier),
                             (Qt.Key_P, Qt.NoModifier), (Qt.Key_R, Qt.AltModifier), (Qt.Key_G, Qt.AltModifier),
                             (Qt.Key_L, Qt.NoModifier), (Qt.Key_Escape, Qt.NoModifier), (Qt.Key_1, Qt.NoModifier),
                             (Qt.Key_2, Qt.NoModifier), (Qt.Key_3, Qt.NoModifier), (Qt.Key_E, Qt.NoModifier),
                             (Qt.Key_M, Qt.NoModifier), (Qt.Key_F, Qt.NoModifier), (Qt.Key_A, Qt.NoModifier),
                             (Qt.Key_I, Qt.ShiftModifier), (Qt.Key_K, Qt.NoModifier), (Qt.Key_S, Qt.NoModifier),
                             (Qt.Key_D, Qt.NoModifier), (Qt.Key_BracketLeft, Qt.NoModifier),
                             (Qt.Key_BracketRight, Qt.NoModifier)])
        QTest.keyClick(vp, key, mod)
    elif step == "click":  # Shift+click in Weights makes a part soft (R2b)
        QTest.mouseClick(vp.viewport() if hasattr(vp, "viewport") else vp, Qt.LeftButton,
                         r.choice([Qt.NoModifier, Qt.NoModifier, Qt.ShiftModifier]),
                         QPoint(r.randrange(max(1, vp.width())), r.randrange(max(1, vp.height()))))  # fmt: skip
    elif step == "drag":  # a bone stroke (Build, after E), a bone turned or an IK end moved (Pose), a weight stroke
        tgt = vp.viewport() if hasattr(vp, "viewport") else vp
        mod = r.choice([Qt.NoModifier, Qt.NoModifier, Qt.ControlModifier, Qt.AltModifier])  # R2b: paint, down, blur
        pts = [QPoint(r.randrange(max(1, vp.width())), r.randrange(max(1, vp.height()))) for _ in range(4)]
        QTest.mousePress(tgt, Qt.LeftButton, mod, pts[0])
        for q in pts[1:]:
            QTest.mouseMove(tgt, q)
        QTest.mouseRelease(tgt, Qt.LeftButton, mod, pts[-1])
    elif step == "undo":
        QTest.keyClick(vp, Qt.Key_Z, Qt.ControlModifier)
    else:
        stage.mode_buttons[r.choice(["object", "rig"])].click()


# menu and toolbar actions without a dialog, pressed through the QAction (what a menu click or a toolbar button does)
MENU_ACTIONS = (
    "act_undo", "act_redo", "act_play", "act_next", "act_prev", "act_start", "act_end", "act_reset", "act_cancel",
    "act_stop_render", "act_marker", "act_remove_marker", "act_frame", "act_add_box", "act_add_fluid", "act_add_sheet", "act_add_wall",
    "act_move", "act_delete", "act_hide", "act_show_all", "act_select_tool", "act_select_next", "act_select_prev",
    "act_props", "act_handles", "act_handle_next", "act_handle_prev",
)


def a_node_look(r, w):
    """Node look (N1): zoom through far, mid and near, scrub a key setting on a near node, hold I for the info
    card, press P for the preview, and lock the drawer level, as someone reading a network would."""
    v = w.node_view
    items = list(v.items_by_id.values())
    op = r.choice(["zoom", "zoom", "scrub", "type", "info", "preview", "lock"])
    if op == "zoom":
        v.resetTransform()
        k = r.choice([0.5, 0.7, 1.0, 1.4, 2.0])
        v.scale(k, k)
        v._update_lod()
    elif not items:
        return
    elif op in ("scrub", "type"):
        v.resetTransform()
        v.scale(1.5, 1.5)
        v._update_lod()
        it = r.choice(items)
        it.setSelected(True)  # a selected near node shows its settings
        v._fit_near()
        if not it.lay.params:
            return
        name, _label, _row, fr = r.choice(it.lay.params)
        v.centerOn(it.mapToScene(fr.center()))
        at = v.mapFromScene(it.mapToScene(fr.center()))
        if op == "scrub":
            QTest.mousePress(v.viewport(), Qt.LeftButton, pos=at)
            QTest.mouseMove(v.viewport(), at + QPoint(r.randint(-120, 120), 0))
            QTest.mouseRelease(v.viewport(), Qt.LeftButton, pos=at + QPoint(r.randint(-120, 120), 0))
        else:
            QTest.mouseClick(v.viewport(), Qt.LeftButton, pos=at)
            if v._typing is not None:
                v._typing.setText(r.choice(["2", "-1e9", "abc", "0.5", ""]))
                v._end_typing(commit=r.random() < 0.8)
    elif op == "info":
        it = r.choice(items)
        v.show_info(it.node["id"])
        v.viewport().repaint()
        v.show_info(None)
    elif op == "preview":
        v.toggle_preview(r.choice(items).node["id"])
    else:
        v.set_lod_lock(r.choice(["far", None, None]))


def a_networks(r, w):
    """Network layer (N3): make subnets from a few nodes, dive in and climb out, unpack, promote a setting, open
    help cards, look into assets, and flip the Graph's full view, as someone tidying a network would."""
    from orrunfx.core import nets as NETS

    v = w.node_view
    graph = w.engine.scene.graph or {"nodes": {}}
    subs = list(NETS.nets(graph))
    items = [k for k, it in v.items_by_id.items() if not it.node.get("rail")]
    op = r.choice(["collapse", "enter", "up", "up", "unpack", "promote", "help", "full", "asset", "rename", "add"])
    if op == "collapse" and items and v.asset_look is None:
        v.collapseRequested.emit(r.sample(items, min(len(items), r.randint(1, 3))))
    elif op == "enter" and subs:
        v.enter(r.choice(subs + [None]))
    elif op == "up":
        QTest.keyClick(v, Qt.Key_U)
    elif op == "unpack" and subs:
        v.unpackSubnetRequested.emit(r.choice(subs))
    elif op == "promote" and subs:
        net = r.choice(subs)
        inside = sorted(NETS.inside(graph, net))
        if inside:
            k = r.choice(inside)
            params = list(G.NODE_TYPES[graph["nodes"][k]["type"]].params)
            if params:
                v.promoteRequested.emit(net, f"{k}.{r.choice(params)}")
    elif op == "help" and items:
        v.show_help(r.choice(items))
        v.viewport().repaint()
        QTest.keyClick(v, Qt.Key_Escape)
    elif op == "full":
        if getattr(w, "graph_full_btn", None) is not None and r.random() < 0.5:
            w.graph_full_btn.click()
        else:
            w.toggle_graph_full()
    elif op == "asset" and items:
        k = r.choice(items)
        if v.dive(k):
            v.viewport().repaint()
            QTest.keyClick(v, Qt.Key_U)
    elif op == "rename" and subs:
        w._graph_edit("set_subnet", net=r.choice(subs), label=r.choice(["Wall", "Sea wall", "x" * 90, ""]))
    elif op == "add":
        w.add_node(r.choice(["grid", "__subnet__", "scatter"]), [r.randint(-200, 600), r.randint(-200, 400)])


def a_zones(r, w):
    """Zones and Bake (N4): add for-each, repeat and simulation zones from the Add menu, wire nodes through them,
    bake a Bake node's frames and delete the bake, as someone building a loop or a small sim would."""
    v = w.node_view
    graph = w.engine.scene.graph or {"nodes": {}}
    op = r.choice(["zone", "zone", "wire", "bake", "clear", "paint"])
    if op == "zone":
        w.add_node(r.choice(["__zone_foreach__", "__zone_repeat__", "__zone_simulation__", "bake", "particle_step"]),
                   [r.randint(-200, 600), r.randint(-200, 400)])
    elif op == "wire":
        starts = [k for k, n in graph["nodes"].items() if n["type"] in ("foreach_begin", "repeat_begin", "sim_begin")]
        geo = [k for k, n in graph["nodes"].items() if n["type"] in ("grid", "line", "scatter", "box_mesh")]
        if starts and geo:
            w.add_link(r.choice(geo), "geometry", r.choice(starts), "geometry")
    elif op in ("bake", "clear"):
        bakes = [k for k, n in graph["nodes"].items() if n["type"] == "bake"]
        if bakes:
            k = r.choice(bakes)
            w._graph_edit("set_node_param", name=k, param="end", value=r.choice([1, 3, 0]))
            v.select_node(k)
            w._on_graph_node(k)
            btn = getattr(w, "bake_node_btn" if op == "bake" else "clear_bake_btn", None)
            try:
                if btn is not None and btn.isEnabled():
                    btn.click()
            except RuntimeError:  # the Lens was rebuilt under it (a reply landed): nothing to press
                pass
    else:
        v.viewport().repaint()


N5_NODES = ["gas_volume", "gas_emit", "gas_advect", "gas_buoyancy", "gas_vorticity", "gas_diffuse", "gas_project",
            "gas_dissipate", "force_wind", "force_fan", "force_point", "force_vortex", "force_drag", "particle_source",
            "particle_attract", "particle_collide", "particle_kill", "particle_follow_gas"]


def a_sim_parts(r, w):
    """Simulation building blocks (N5): add forces, gas microsolvers and particle operators from the Add menu,
    chain them into a simulation zone's body, nudge their settings (some past their limits) and scrub, as
    someone building a spell from parts would."""
    graph = w.engine.scene.graph or {"nodes": {}}
    nodes = graph["nodes"]
    op = r.choice(["add", "add", "chain", "chain", "param", "scrub"])
    if op == "add":
        w.add_node(r.choice(N5_NODES + ["__zone_simulation__", "particle_step"]),
                   [r.randint(-200, 600), r.randint(-200, 400)])
    elif op == "chain":
        parts = [k for k, n in nodes.items() if n["type"] in N5_NODES or n["type"] == "particle_step"]
        ends = [k for k, n in nodes.items() if n["type"] in ("sim_begin", "sim_end", "gas_volume")]
        if parts and ends:
            a, b = r.choice(parts + ends), r.choice(parts + ends)
            if a != b:
                w.add_link(a, "geometry", b, "geometry")
    elif op == "param":
        parts = [k for k, n in nodes.items() if n["type"] in N5_NODES]
        if parts:
            k = r.choice(parts)
            name, value = r.choice([("rate", r.choice([0.0, 50.0, 1e9])), ("voxel", r.choice([0.02, 0.2, -1.0])),
                                    ("strength", r.choice([0.0, 3.0, -50.0])), ("channels", r.choice(["density", "", "x y"])),
                                    ("swirl", r.choice([1.0, 20.0])), ("response", r.choice(["bounce", "kill", "nope"]))])
            w._graph_edit("set_node_param", name=k, param=name, value=value)
    else:
        w.go_to(r.choice([1, 2, 5, 12]))
        w.node_view.viewport().repaint()


def a_network_edit(r, w):
    """Network editing (N2): copy, paste, duplicate, cut, box, note, swap, align, reroute dots and folding, by
    key and by menu, on whatever is selected, as someone tidying a network fast would."""
    v = w.node_view
    items = list(v.items_by_id.values())
    v.scene().clearSelection()
    for it in r.sample(items, min(len(items), r.randint(0, 3))):
        it.setSelected(True)
    v.setFocus()
    op = r.choice(["copy", "paste", "dup", "cut", "box", "note", "swap", "align", "dot", "fold", "delete"])
    keys = {"copy": (Qt.Key_C, Qt.ControlModifier), "paste": (Qt.Key_V, Qt.ControlModifier),
            "dup": (Qt.Key_D, Qt.ShiftModifier), "cut": (Qt.Key_X, Qt.ControlModifier),
            "box": (Qt.Key_O, Qt.ShiftModifier), "note": (Qt.Key_P, Qt.ShiftModifier)}
    if op in keys:
        QTest.keyClick(v, keys[op][0], keys[op][1])
        if op == "note":
            QApplication.processEvents()
            QTest.keyClicks(v, r.choice(["wave side +X", "", "keep < 400 pieces"]))
            QTest.keyClick(v, Qt.Key_Escape)
        if v._typing is not None:  # a new box's name
            v._typing.setText(r.choice(["Wall", "", "Sim"]))
            v._end_typing(commit=True)
    elif op == "swap" and items:
        m = v.swap_menu(r.choice(items).node["id"])
        subs = [a.menu() for a in m.actions() if a.menu()]
        acts = [a for s in subs for a in s.actions()]
        if acts:
            r.choice(acts).trigger()
    elif op == "align":
        v.align(r.choice(["row", "column"]))
    elif op == "dot" and v.edges:
        e = r.choice(v.edges)
        e.add_dot(e.path().pointAtPercent(r.random()) + QPointF(0, r.randint(-60, 60)))
    elif op == "fold" and v.boxes:
        b = r.choice(list(v.boxes.values()))
        v.request("set_network_box", {"box": b.id, "folded": not b.folded})
    elif op == "delete":
        for x in r.sample(list(v.boxes.values()) + list(v.notes.values()), min(2, len(v.boxes) + len(v.notes))):
            x.setSelected(True)
        w.delete_selected()


def a_menu_action(r, w):
    getattr(w, r.choice(MENU_ACTIONS)).trigger()


ACTIONS = [
    (a_click_viewport, 6), (a_drag_viewport, 5), (a_wheel, 2), (a_key, 10), (a_undo_burst, 5), (a_select, 6),
    (a_edit_param, 6), (a_add_node, 5), (a_wire, 6), (a_delete_in_editor, 4), (a_drag_node, 3),
    (a_drag_socket, 4), (a_node_param, 5), (a_timeline, 8), (a_window, 4), (a_panels, 6), (a_scene, 1),
    (a_pattern, 3),
    (a_agent, 4), (a_spreadsheet, 4), (a_geometry_chain, 3), (a_animate, 5), (a_flags, 4), (a_handles, 4), (a_pose, 3), (a_dope, 2), (a_metal_sheet, 1), (a_upgrade, 1), (a_assets, 3),
    (a_pyro, 1), (a_mpm, 1), (a_stage_bits, 3), (a_menu_action, 4), (a_node_look, 3), (a_network_edit, 3), (a_networks, 3), (a_zones, 2), (a_sim_parts, 2), (a_edit_mode, 4), (a_rig_mode, 3),
    (a_sculpt_mode, 3),
]  # fmt: skip
ACTIONS.append((a_late_results, 2))  # issue 388's pattern (own line: the list above changes often)


# -- invariants -------------------------------------------------------------------------------------
def check_consistent(w):
    from orrunfx.core import nets as NETS

    scene, graph = w.engine.scene, w.engine.scene.graph
    v = w.node_view
    if v.asset_look is None:  # the editor shows one level of the graph (N3): compare with that level
        level = NETS.view(G.Graph(graph).describe(), graph, v.current_net) if NETS.nets(graph) else {
            "nodes": [{"id": k} for k in graph["nodes"]], "edges": graph["links"]}
        assert set(v.items_by_id) == {n["id"] for n in level["nodes"]}, "node editor out of step with the graph"
        edges = {(e.edge["from"], e.edge["out"], e.edge["to"], e.edge["in"]) for e in v.edges}
        # a zone's pairing wire is drawn as the zone region, not as a wire (N4), also where it crosses a subnet
        from orrunfx.app import node_zones as NZ

        shown_nodes = {n["id"]: n for n in level["nodes"]}
        want = {(e["from"], e["out"], e["to"], e["in"]) for e in level["edges"]
                if not NZ.is_zone_wire(e, {**shown_nodes, **{k: n for k, n in graph["nodes"].items()}})}
        assert edges == want, "wires out of step"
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
        body = d.widget() if d.widget() is not None else getattr(d, "stage_body", None)  # Stage: in a drawer
        assert owner is w and body is not None, f"panel {d.objectName()} came loose from the window"
        in_drawer = getattr(d, "stage_body", None) is not None  # Activity has no drawer: it may float in Stage
        assert w.stage is None or not in_drawer or body.window() is w, f"panel {d.objectName()} left the Stage drawers"
    # the cooked scene matches a fresh cook of the graph; an edit the app kept broken (keep_broken_edits, N2)
    # leaves the last good cook in place and the graph says so: then a fresh cook fails the same way
    if w.engine.graph_status().get("broken"):
        with pytest.raises(G.GraphError):
            G.Graph(graph).cook()
        return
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
    try:
        settle(app, w)
    except pytest.fail.Exception as e:  # name the seed and the last steps, so a hang can be replayed
        pytest.fail(f"seed {seed}, after {' → '.join(log[-20:])}: {e}")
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


def test_late_worker_results_never_reach_what_is_gone(app, window, errors):
    """Issue 388's pattern as a burst: live flesh and geometry jobs overtaken by the tool turning off, the selection
    moving and scrubbing, again and again, with the character imported (a_late_results)."""
    if not HAVE_USD:
        pytest.skip("the test character is a USD package")
    w = window
    w.import_character(str(TEST_BODY))
    settle(app, w)
    r = random.Random(388)
    for _ in range(30):
        a_late_results(r, w)
    settle(app, w)
    pump(app, 0.5)
    assert not errors.items, "\n".join(errors.items)
    assert w.rig.results.parent() is w  # dropped with the window, whatever is still queued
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


def test_scan_skin_import_and_adjust_in_the_window(app, window, errors):
    """File > Import Scanned Skin (path given) and then Skin Adjust on it, through the window's own queue."""
    w = window
    w.import_scan_skin(str(_test_scan()))
    settle(app, w)
    w.send("field_skin_adjust", node="scan", tan=0.5, age=0.4)
    settle(app, w)
    assert not errors.items, "\n".join(errors.items)
    nodes = w.engine.scene.graph["nodes"]
    assert nodes["scan"]["type"] == "scan_skin_import"
    assert any(n["type"] == "skin_adjust" for n in nodes.values())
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

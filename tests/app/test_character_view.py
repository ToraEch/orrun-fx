# SPDX-License-Identifier: GPL-3.0-or-later
"""Characters in the viewport: posed mesh and surfels from the snapshot, and the Compare split."""

import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QPointF  # noqa: E402
from PySide6.QtGui import QColor  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx.app import character_view as CV  # noqa: E402
from orrunfx.app.character_panel import CharacterPanel  # noqa: E402
from orrunfx.app.theme import TOKENS  # noqa: E402
from orrunfx.app.viewport import Viewport  # noqa: E402
from orrunfx.app.worker import Snapshot  # noqa: E402
from orrunfx.core.commands import Engine  # noqa: E402

DATA = Path(__file__).parents[1] / "data" / "insideout"


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def wait(app, cond, timeout=300):
    end = time.time() + timeout
    while not cond():
        assert time.time() < end, "timed out"
        app.processEvents()
        time.sleep(0.01)


def tetra():
    pts = np.array([[0, 0, 1.0], [0.3, 0, 1.0], [0, 0.3, 1.0], [0, 0, 1.4]], np.float32)
    tris = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], np.int32)
    return pts, tris


def surfels(n=200):
    rng = np.random.default_rng(1)
    c = rng.normal(size=(n, 3)).astype(np.float32)
    nrm = c / np.linalg.norm(c, axis=1, keepdims=True)
    return {"centres": nrm * 0.2 + np.array([0, 0, 1.2], np.float32), "normals": nrm,
            "radii": np.full(n, 0.02, np.float32), "albedo": np.tile(np.float32([0.8, 0.5, 0.4]), (n, 1))}


def test_faces_triangulate_and_normals_face_out():
    assert CV.triangulate_faces([3, 4], [0, 1, 2, 3, 4, 5, 6]).tolist() == [[0, 1, 2], [3, 4, 5], [3, 5, 6]]
    pts, tris = tetra()
    n = CV.vertex_normals(pts, tris)
    assert np.allclose(np.linalg.norm(n, axis=1), 1)
    centre = pts.mean(0)
    assert ((n * (pts - centre)).sum(1) > 0).all()  # outward, for an outward-wound mesh
    lo, hi = CV.bounds({"a": {"mesh": {"points": pts, "triangles": tris}, "surfels": None}})
    assert np.allclose(lo, pts.min(0)) and np.allclose(hi, pts.max(0))
    assert CV.bounds({}) is None


def test_gather_reads_a_package_and_poses_it_through_the_shot():
    pytest.importorskip("pxr")
    e = Engine()
    e.import_character(str(DATA / "shot_lean.usda"), name="leaning", position=[1, 0, 0])
    g = CV.gather(e)["leaning"]
    assert g["source"] == "package" and g["surfels"] is None
    first = g["mesh"]["points"].copy()
    assert g["mesh"]["triangles"].shape == (176, 3) and first[:, 0].min() == pytest.approx(1 - 0.16, abs=1e-5)
    e.new_scene(preset="fluid_tank_gate", spacing=0.1, device="cpu")
    e.import_character(str(DATA / "shot_lean.usda"), name="leaning")
    e.build()
    e.step(24)  # one second in: the hips walked 10 cm along x
    later = CV.gather(e)["leaning"]["mesh"]["points"]
    assert later[:, 0].mean() > first[:, 0].mean() - 1 + 0.05


def test_gather_takes_core_characters_from_their_solver():
    pts, tris = tetra()
    sf = surfels()

    class Solver:
        def skin(self, name):
            return pts, np.zeros_like(pts)

        def skin_faces(self, name):
            return [3] * len(tris), tris.ravel()

        def surfels(self, name):
            return sf

    engine = SimpleNamespace(scene=SimpleNamespace(characters=[SimpleNamespace(name="Kestrel")], mesh_colliders=[]),
                             sim=SimpleNamespace(time=0.5, solvers={"character": Solver()}))
    g = CV.gather(engine)["Kestrel"]
    assert g["source"] == "core" and g["mesh"]["triangles"].tolist() == tris.tolist()
    assert len(g["surfels"]["centres"]) == 200
    broken = SimpleNamespace(skin=lambda n: 1 / 0, skin_faces=lambda n: None)  # never takes the viewport down
    engine.sim.solvers["character"] = broken
    assert CV.gather(engine)["Kestrel"] == {"mesh": None, "surfels": None, "source": "core"}


def make_viewport(app, show):
    v = Viewport()
    v.resize(800, 500)
    v.show()
    pts, tris = tetra()
    v.set_scene(SimpleNamespace(tank=None, rigid_boxes=[], fluids=[]))
    v.character_show = show
    v.set_snapshot(Snapshot(0, 0.0, characters={"K": {"mesh": {"points": pts, "triangles": tris},
                                                       "surfels": surfels(), "source": "core"}}))
    v.frame_all()
    app.processEvents()
    return v


def colours(img, x0, x1):
    return {img.pixelColor(x, y).name() for x in range(x0, x1, 3) for y in range(0, img.height(), 3)}


def near(c, target, tol=40):
    a, b = QColor(c), QColor(target)
    return all(abs(p - q) < tol for p, q in zip(a.getRgb()[:3], b.getRgb()[:3], strict=True))


def test_compare_splits_the_view_and_draws_each_output_on_its_side(app):
    v = make_viewport(app, "compare")
    (x0, w0, a), (x1, w1, b) = v.views()
    assert (x0, a, b) == (0, ("mesh",), ("surfels",)) and x1 == w0 == 400 and w0 + w1 == 800
    assert v.view_at(100) == (0, 400) and v.view_at(700) == (400, 400)
    o, d = v._ray(QPointF(600, 250))  # the centre of the right half looks at the camera target
    o2, d2 = v.camera.ray(200, 250, 400, 500)
    assert np.allclose(d, d2)
    assert [lab.isVisible() for lab in v._compare_labels] == [True, True]
    assert "27" not in v._compare_labels[0].text() and "4 triangles" in v._compare_labels[0].text()
    assert "200 surfels" in v._compare_labels[1].text()
    img = v.grab().toImage()
    left, right = colours(img, 0, 400), colours(img, 400, 800)
    skin = QColor.fromRgbF(0.8, 0.5, 0.4).name()
    assert any(near(c, TOKENS["char.clay"], 70) for c in left) and not any(near(c, skin, 25) for c in left)
    assert any(near(c, skin, 60) for c in right)
    v.character_show = "mesh"
    v.update_compare_labels()
    assert len(v.views()) == 1 and not any(lab.isVisible() for lab in v._compare_labels)
    v.close()


def test_hidden_characters_are_not_drawn(app):
    v = make_viewport(app, "mesh")
    v.hidden.add("K")
    assert v.characters() == {} and v.character_bounds() is None
    v.close()


def test_final_output_picks_between_the_two_outputs(app):
    p = CharacterPanel()
    p.show()
    got = []
    p.finalOutputChanged.connect(lambda n, o: got.append((n, o)))
    p.set_characters([{"name": "Kestrel", "source": "k.usda", "core": True, "output": "mesh", "triangles": 9,
                       "surfels": 50}])
    assert p.final_buttons["mesh"].isChecked() and p.final_buttons["surfels"].isEnabled()
    p.final_buttons["surfels"].click()
    assert got == [("Kestrel", "surfels")]
    p.set_characters([{"name": "Body", "source": "b.usda"}])  # a package body: mesh only
    assert not p.final_buttons["surfels"].isEnabled() and p.final_note.isVisible()


def test_imported_character_draws_in_the_window(app):
    pytest.importorskip("pxr")
    from orrunfx.app.main_window import MainWindow

    w = MainWindow(end_frame=24)
    w.resize(1400, 900)
    w.show()
    try:
        w.load_preset("fluid_tank_gate", spacing=0.08, device="cpu")
        wait(app, lambda: w.engine.sim is not None and not w.busy and 0 in w.frames)
        w.import_character(str(DATA / "TestBody"))
        wait(app, lambda: not w.busy and w.frames and "TestBody" in (w.frames[min(w.frames)].characters or {}))
        wait(app, lambda: "TestBody" in w.viewport.characters())
        w.set_workspace("Poly")
        w.set_character_show("compare")
        assert len(w.viewport.views()) == 2
        assert w.character_panel.cards["poly"].state_key == "ready"
        assert "176 triangles" in w.character_panel.cards["poly"].detail.text()
        w.viewport.frame_all()
        lo, hi = w.viewport.character_bounds()
        assert hi[2] == pytest.approx(1.5, abs=1e-4)
    finally:
        w.close()


def test_a_character_without_surfels_stands_in_as_a_dim_mesh(app):
    pts, tris = tetra()
    chars = {"K": {"mesh": {"points": pts, "triangles": tris}, "surfels": None, "source": "package"}}

    def shot(show, characters):
        v = make_viewport(app, show)
        v.set_snapshot(Snapshot(0, 0.0, characters=characters))
        app.processEvents()
        img = v.grab().toImage()
        v.close()
        return img

    full, ghost, empty = shot("mesh", chars), shot("surfels", chars), shot("surfels", {})
    # the brightest pixel the mesh covers, and the same pixel in the other two shots
    x, y = max(((x, y) for x in range(0, 800, 4) for y in range(0, 500, 4)),
               key=lambda p: full.pixelColor(*p).lightness() - empty.pixelColor(*p).lightness())
    lf, lg, le = (img.pixelColor(x, y).lightness() for img in (full, ghost, empty))
    assert lf > le + 60 and lg != le and lg < lf * 0.8  # drawn, but dim

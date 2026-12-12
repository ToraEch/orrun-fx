# SPDX-License-Identifier: GPL-3.0-or-later
"""GPU viewport tests. Need an OpenGL 3.3 context (a GPU, or Mesa under Xvfb); skipped otherwise."""

import numpy as np
import pytest

pytest.importorskip("OpenGL")
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx.app.gl_viewport import look_at, perspective  # noqa: E402


def test_look_at_puts_target_on_negative_z():
    eye = np.array([1.0, -2.0, 1.5])
    v = look_at(eye, (0.0, 0.0, 0.0))
    p = v @ np.array([0.0, 0.0, 0.0, 1.0])
    assert p[0] == pytest.approx(0) and p[1] == pytest.approx(0) and p[2] == pytest.approx(-np.linalg.norm(eye))


def test_perspective_maps_near_and_far_to_clip_range():
    m = perspective(1.0, 1.5, 0.1, 10.0)
    for z, ndc in ((-0.1, -1.0), (-10.0, 1.0)):
        c = m @ np.array([0, 0, z, 1.0])
        assert c[2] / c[3] == pytest.approx(ndc)


@pytest.fixture(scope="module")
def gl_app():
    app = QApplication.instance() or QApplication([])
    from orrunfx.app.gl_viewport import gl_available

    if not gl_available():
        pytest.skip("no OpenGL 3.3 context on this platform")
    return app


def test_renders_scene(gl_app):
    from orrunfx.app.gl_viewport import GLViewport
    from orrunfx.app.worker import Snapshot
    from orrunfx.scene.presets import fluid_tank_gate

    vp = GLViewport()
    vp.resize(400, 300)
    vp.show()
    scene = fluid_tank_gate()
    vp.set_scene(scene)
    pts = np.array([[0.6, 0.3, 0.2]], np.float32)
    vp.set_snapshot(Snapshot(0, 0.0, points=pts, speeds=np.zeros(1, np.float32)))
    gl_app.processEvents()
    img = vp.grabFramebuffer()
    assert vp.ready and vp.error is None
    # the centre particle is drawn in the fluid colour (blue dominant), not the backdrop
    c = img.pixelColor(img.width() // 2, img.height() // 2)
    assert c.blue() > 120 and c.blue() > c.red()
    vp.close()


def test_renders_character_mesh_and_surfels_side_by_side(gl_app):
    from types import SimpleNamespace

    from orrunfx.app.gl_viewport import GLViewport
    from orrunfx.app.worker import Snapshot

    # a closed box "body" and a ball of skin-coloured surfels at the same place
    c = np.array([[x, y, z] for x in (-0.2, 0.2) for y in (-0.2, 0.2) for z in (0.8, 1.2)], np.float32)
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    tris = np.array([t for a, b, cc, d in quads for t in ((a, b, cc), (a, cc, d))], np.int32)
    rng = np.random.default_rng(0)
    n = rng.normal(size=(3000, 3)).astype(np.float32)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    sf = {"centres": n * 0.2 + np.float32([0, 0, 1.0]), "normals": n, "radii": np.full(3000, 0.03, np.float32),
          "albedo": np.tile(np.float32([0.9, 0.3, 0.2]), (3000, 1))}
    vp = GLViewport()
    vp.resize(600, 300)
    vp.show()
    vp.set_scene(SimpleNamespace(tank=None, rigid_boxes=[], fluids=[]))
    vp.character_show = "compare"
    vp.set_snapshot(Snapshot(0, 0.0, characters={"K": {"mesh": {"points": c, "triangles": tris},
                                                        "surfels": sf, "source": "core"}}))
    vp.frame_all()
    gl_app.processEvents()
    img = vp.grabFramebuffer()
    assert vp.ready and vp.error is None
    ratio = img.width() / 600
    left = img.pixelColor(int(150 * ratio), int(150 * ratio))  # clay: grey, red ~ green ~ blue
    right = img.pixelColor(int(450 * ratio), int(150 * ratio))  # the surfels' albedo: red dominant
    assert abs(left.red() - left.blue()) < 40 and left.red() > 60
    assert right.red() > right.green() + 40
    vp.close()


@pytest.mark.parametrize("shading", ["solid", "lit"])
def test_renders_cloth_in_fabric_colours_from_both_sides(gl_app, shading):
    from orrunfx.app import cloth_view as CLV
    from orrunfx.app.gl_viewport import GLViewport
    from orrunfx.app.worker import Snapshot
    from orrunfx.core.commands import Engine

    e = Engine()
    e.new_scene("cloth_gate")
    e.set_panel("tunic", "front", material="denim")
    cloth = CLV.gather(e)
    vp = GLViewport()
    vp.resize(400, 300)
    vp.show()
    vp.set_scene(e.scene)
    vp.set_snapshot(Snapshot(0, 0.0, cloth=cloth))
    vp.set_shading(shading)
    vp.frame_all()
    for view in ("front", "side"):  # the front panel faces you, then the cloth is seen edge on from the side
        vp.set_view(view)
        gl_app.processEvents()
        img = vp.grabFramebuffer()
        assert vp.ready and vp.error is None
    vp.set_view("front")
    vp.camera.yaw += np.pi  # from behind: back faces must still be lit, never black
    gl_app.processEvents()
    img = vp.grabFramebuffer()
    c = img.pixelColor(img.width() // 2, img.height() // 2)
    # the far side is in the sun's shadow in Lit, so dimmer there, but still lit by the sky
    assert max(c.red(), c.green(), c.blue()) > (60 if shading == "solid" else 30)
    vp.close()


def _fluid_view(gl_app, shading):
    from orrunfx.app.gl_viewport import GLViewport
    from orrunfx.app.worker import Snapshot
    from orrunfx.scene.presets import fluid_tank_gate

    vp = GLViewport()
    vp.resize(480, 320)
    vp.show()
    scene = fluid_tank_gate()
    vp.set_scene(scene)
    lo, hi = np.array(scene.tank.lo), np.array(scene.tank.hi)
    g = np.stack(np.meshgrid(*[np.linspace(lo[i] + 0.05, (hi[i] - 0.05) if i < 2 else lo[2] + 0.2, 14)
                               for i in range(3)], indexing="ij"), -1).reshape(-1, 3).astype(np.float32)
    vp.set_snapshot(Snapshot(0, 0.0, points=g, speeds=np.zeros(len(g), np.float32)))
    vp.set_shading(shading)
    gl_app.processEvents()
    img = vp.grabFramebuffer()
    a = np.array([[img.pixelColor(x, y).getRgb()[:3] for x in range(0, img.width(), 4)]
                  for y in range(0, img.height(), 4)], float)
    return vp, a


def test_lit_is_the_default_and_draws_a_film_frame(gl_app):
    vp, lit = _fluid_view(gl_app, "lit")
    assert vp.shading == "lit" and vp.film is not None, vp.film_error
    # a real picture: a range of tones, nothing blown out or black across the frame, no NaN holes
    lum = lit.mean(-1)
    assert 25 < lum.mean() < 170
    assert lum.std() > 8
    assert (lum < 2).mean() < 0.02 and (lum > 253).mean() < 0.02
    # the water reads as water: somewhere it is clearly bluer than it is red
    assert ((lit[..., 2] - lit[..., 0]) > 25).mean() > 0.01
    vp.close()


def test_shading_modes_look_different(gl_app):
    frames = {}
    for mode in ("solid", "lit", "debug"):
        vp, frames[mode] = _fluid_view(gl_app, mode)
        assert vp.shading == mode
        vp.close()
    assert np.abs(frames["lit"] - frames["solid"]).mean() > 3
    with pytest.raises(ValueError):
        vp.set_shading("teapot")


def test_lit_falls_back_to_solid_without_float_targets(gl_app):
    vp, _ = _fluid_view(gl_app, "solid")
    vp.film = None  # what initializeGL leaves when the GPU cannot render to float textures
    vp.set_shading("lit")
    assert vp.shading == "solid"
    vp.close()


def test_light_fits_the_tank():
    from orrunfx.app.gl_film import light_radius, ortho

    c, r = light_radius((0, 0, 0), (1.0, 0.4, 0.5), 3.0)
    assert np.allclose(c, (0.5, 0.2, 0.25)) and r >= np.linalg.norm((1.0, 0.4, 0.5)) / 2
    c, r = light_radius(None, None, 3.0)
    assert r == 3.0
    m = ortho(-1, 1, -1, 1, 0.1, 10)
    assert np.allclose(m @ np.array([1, 1, -10, 1.0]), (1, 1, 1, 1))

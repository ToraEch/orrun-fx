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

# SPDX-License-Identifier: GPL-3.0-or-later
"""Golden-image regression tests.

Reference shots are rendered and compared with the committed images in
tests/golden/images/<platform>/. On the platform that made a golden the match
must be exact, down to the pixel. Other platforms (different fonts and
rasterisers) compare against the Linux golden with a small tolerance.

Any mismatch writes the new render and a diff image to tests/golden/_out/
(CI uploads that folder). When a change is intended, accept it with

    pytest tests/golden --update-goldens
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx.core.commands import Engine  # noqa: E402

HERE = Path(__file__).parent
GOLDEN = HERE / "images"
OUT = HERE / "_out"
SIZE = (320, 240)
PLATFORM = {"linux": "linux", "win32": "windows", "darwin": "macos"}.get(sys.platform, sys.platform)
TOLERANCE = {"max_channel_diff": 48, "max_bad_fraction": 0.01}  # cross-platform only
# Simulated shots: CPUs with different vector units can round the last bit of a float
# differently, and SPH is chaotic, so a few particles may land a pixel away. A real change
# (a box in another place, a different splash) moves far more than this.
SHOT_TOLERANCE = {"max_channel_diff": 32, "max_bad_fraction": 0.002}
TEXT_BOX = (0, SIZE[1] - 80, 80, SIZE[1])  # axis gizmo labels: font rendering differs between machines


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def to_array(img: QImage) -> np.ndarray:
    img = img.convertToFormat(QImage.Format_RGBA8888)
    ptr = img.constBits()
    return np.frombuffer(ptr, np.uint8, img.sizeInBytes()).reshape(img.height(), img.bytesPerLine())[
        :, : img.width() * 4].reshape(img.height(), img.width(), 4).copy()  # fmt: skip


def from_array(a: np.ndarray) -> QImage:
    a = np.ascontiguousarray(a)
    return QImage(a.data, a.shape[1], a.shape[0], a.shape[1] * 4, QImage.Format_RGBA8888).copy()


def compare(name: str, img: QImage, request, platform_key: str = PLATFORM, tolerance: dict | None = None) -> None:
    got = to_array(img)
    x0, y0, x1, y1 = TEXT_BOX
    got[y0:y1, x0:x1] = 0  # never compare text
    own = GOLDEN / platform_key / f"{name}.png"
    if request.config.getoption("--update-goldens"):
        own.parent.mkdir(parents=True, exist_ok=True)
        from_array(got).save(str(own))
        return
    ref_path, exact = (own, True) if own.exists() else (GOLDEN / "linux" / f"{name}.png", False)
    if not ref_path.exists():
        _write_out(name, platform_key, got, None)
        pytest.skip(f"no golden image {own.relative_to(HERE)} yet: the render is in tests/golden/_out/; "
                    "commit it (or run --update-goldens) to start checking")
    ref = to_array(QImage(str(ref_path)))
    ref[y0:y1, x0:x1] = 0
    if ref.shape != got.shape:
        _write_out(name, platform_key, got, None)
        pytest.fail(f"{name}: size {got.shape[1]}x{got.shape[0]}, golden {ref.shape[1]}x{ref.shape[0]}")
    diff = np.abs(got.astype(int) - ref.astype(int)).max(axis=2)
    if tolerance is None and not exact:
        tolerance = TOLERANCE
    if tolerance is None:
        bad = int((diff > 0).sum())
        ok = bad == 0
        detail = f"{bad} pixels differ (exact match required on {platform_key})"
    else:
        frac = float((diff > tolerance["max_channel_diff"]).mean())
        ok = frac <= tolerance["max_bad_fraction"]
        detail = (f"{frac:.2%} of pixels differ by more than {tolerance['max_channel_diff']} "
                  f"(allowed {tolerance['max_bad_fraction']:.1%}, vs {ref_path.parent.name} golden)")
    if not ok:
        _write_out(name, platform_key, got, diff)
        pytest.fail(f"{name}: {detail}. New render and diff in tests/golden/_out/")


def _write_out(name, platform_key, got, diff):
    OUT.mkdir(exist_ok=True)
    from_array(got).save(str(OUT / f"{name}.{platform_key}.png"))
    if diff is not None:
        d = np.zeros_like(got)
        d[..., 0] = np.clip(diff * 4, 0, 255)
        d[..., 3] = 255
        from_array(d).save(str(OUT / f"{name}.{platform_key}.diff.png"))


def render_software(scene, snap) -> QImage:
    from orrunfx.app.viewport import Viewport

    vp = Viewport()
    vp.resize(*SIZE)
    vp.set_scene(scene)
    vp.set_snapshot(snap)
    img = vp.grab().toImage()
    vp.deleteLater()
    return img


def _sim_snapshot(preset: str, frames: int):
    from orrunfx.app.worker import snapshot

    e = Engine()
    e.new_scene(preset, spacing=0.1, device="cpu")
    e.step(frames)
    return e.scene, snapshot(e)


# -- software viewport: the render itself ---------------------------------------------------------------
def test_viewport_still_frame(app, request):
    """Fixed, hand-made frame: catches any change in how the viewport draws."""
    from orrunfx.app.worker import Snapshot
    from orrunfx.scene.presets import fluid_tank_gate

    scene = fluid_tank_gate(spacing=0.1)
    g = np.stack(np.meshgrid(np.linspace(0.1, 1.1, 12), np.linspace(0.1, 0.5, 5), np.linspace(0.05, 0.35, 4),
                             indexing="ij"), -1).reshape(-1, 3).astype(np.float32)
    bodies = np.array([[b.position[0], b.position[1], b.position[2] - 0.2, 0, 0, 0.3826834, 0.9238795]
                       for b in scene.rigid_boxes], np.float32)
    snap = Snapshot(10, 10 / 24, points=g, speeds=np.linspace(0, 2, len(g)).astype(np.float32), bodies=bodies)
    compare("viewport_still_frame", render_software(scene, snap), request)


# -- reference shots: simulation + render --------------------------------------------------------------
@pytest.mark.slow
@pytest.mark.parametrize("preset, frames", [("fluid_tank_gate", 24), ("heavy_splash", 12), ("dam_break", 18)])
def test_reference_shot(app, request, preset, frames):
    """Simulate a preset on the CPU and render it: catches any change in the physics or the render."""
    scene, snap = _sim_snapshot(preset, frames)
    compare(f"shot_{preset}_f{frames}", render_software(scene, snap), request, tolerance=SHOT_TOLERANCE)


# -- GPU viewport on the nightly RTX 4090 runner ---------------------------------------------------------
@pytest.mark.gpu
def test_gpu_viewport_reference_shot(app, request):
    from orrunfx.app.gl_viewport import GLViewport, gl_available

    if not gl_available():
        pytest.skip("no OpenGL 3.3 context")
    scene, snap = _sim_snapshot("fluid_tank_gate", 24)
    vp = GLViewport()
    vp.resize(*SIZE)
    vp.show()
    vp.set_scene(scene)
    vp.set_snapshot(snap)
    app.processEvents()
    img = vp.grabFramebuffer()
    vp.close()
    compare("gl_shot_fluid_tank_gate_f24", img, request, platform_key=f"{PLATFORM}-gl", tolerance=SHOT_TOLERANCE)

# SPDX-License-Identifier: GPL-3.0-or-later
"""Agents can see: scene pictures, contact sheets, before/after and the node graph, drawn off-screen."""

from __future__ import annotations

import asyncio
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from mcp import Client  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402

from orrunfx.core.commands import CommandError, Engine  # noqa: E402
from orrunfx.mcp.server import create_server  # noqa: E402
from orrunfx.render.preview import MAX_EDGE, ensure_qt  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def qt():
    return ensure_qt()


@pytest.fixture
def engine():
    e = Engine()
    e.new_scene("fluid_tank_gate", spacing=0.1, device="cpu")
    return e


def size(path):
    img = QImage(path)
    assert not img.isNull(), path
    return img.width(), img.height()


def test_scene_image_names_what_it_shows(engine, tmp_path):
    out = engine.scene_image(width=800, path=str(tmp_path / "a.png"))
    assert size(out["image"]) == (800, 500) and out["image"] == str((tmp_path / "a.png").resolve())
    assert "frame 0" in out["caption"] and "3 rigid" in out["caption"] and "fluid particles" in out["caption"]
    assert {"light", "neutral", "heavy", "water"} <= set(out["labelled"])
    assert engine.get_history()["undo"] == ["new scene (fluid_tank_gate)"]  # looking changes nothing


def test_every_view_and_the_size_limits(engine):
    for view in ("persp", "front", "side", "top"):
        assert f"{view} view" in engine.scene_image(view=view, width=200)["caption"]
    big = engine.scene_image(width=5000)
    assert max(size(big["image"])) == MAX_EDGE
    with pytest.raises(CommandError, match="view must be one of"):
        engine.scene_image(view="fisheye")
    with pytest.raises(CommandError, match="at least"):
        engine.scene_image(width=10)


def test_contact_sheet_runs_the_frames_and_labels_them(engine):
    out = engine.contact_sheet(frames=6, shots=4, width=600)
    assert out["frames_shown"] == [0, 2, 4, 6] and engine.sim.frame == 6
    assert "frames 0 to 6" in out["caption"] and out["stats"]["frame"] == 6
    w, h = size(out["image"])
    assert w <= 600 and h > 0
    with pytest.raises(CommandError, match="shots"):
        engine.contact_sheet(frames=4, shots=0)


def test_compare_says_how_much_changed(engine, tmp_path):
    a = engine.scene_image(width=400, path=str(tmp_path / "a.png"))["image"]
    same = engine.compare_images(a, a, width=900)
    assert same["changed_fraction"] == 0 and "no visible change" in same["caption"]
    engine.step(6)
    b = engine.scene_image(width=400, path=str(tmp_path / "b.png"))["image"]
    diff = engine.compare_images(a, b, labels=["start", "frame 6"])
    assert diff["changed_fraction"] > 0.01 and diff["tiles"] == ["start", "frame 6", "changed"]
    with pytest.raises(CommandError, match="cannot read"):
        engine.compare_images(a, str(tmp_path / "missing.png"))
    with pytest.raises(CommandError, match="two names"):
        engine.compare_images(a, b, labels=["one"])


def test_graph_image(engine):
    out = engine.graph_image(width=1000)
    assert "8 nodes" in out["caption"] and size(out["image"])[0] == 1000


def test_capture_view_without_the_app_says_so(engine):
    out = engine.capture_view(width=300)
    assert out["source"] == "offscreen" and out["caption"].startswith("no app open")


@pytest.mark.slow
def test_cloth_is_drawn(tmp_path):
    e = Engine()
    e.new_scene("cloth_gate", device="cpu")
    out = e.scene_image(width=600)
    assert "3 cloth" in out["caption"] and not out["warnings"]
    assert {"strap_left", "strap_right"} <= set(out["labelled"])


def test_the_agent_gets_the_picture_over_mcp():
    async def run():
        async with Client(create_server()) as c:
            await c.call_tool("new_scene", {"preset": "fluid_tank_gate", "params": {"spacing": 0.1, "device": "cpu"}})
            r = await c.call_tool("scene_image", {"width": 300})
            assert not r.is_error, r.content[0].text
            kinds = [x.type for x in r.content]
            assert kinds == ["text", "image"] and r.content[1].mime_type == "image/png"
            assert r.structured_content["result"]["width"] == 300
            r = await c.call_tool("describe_scene", {})
            assert [x.type for x in r.content] == ["text"]  # only pictures carry pictures

    asyncio.run(run())


def test_characters_are_drawn_and_named():
    pytest.importorskip("pxr")
    from pathlib import Path

    data = Path(__file__).resolve().parents[1] / "data"
    e = Engine()
    e.new_scene("fluid_tank_gate", spacing=0.1, device="cpu")
    e.import_character(str(next(data.rglob("shot_lean.usda"))), name="leaning")
    out = e.scene_image(width=400)
    assert "1 character" in out["caption"] and "leaning" in out["labelled"] and not out["warnings"]


def test_pictures_from_other_packages_are_attached_too(tmp_path):
    """char_* tools (splatchar) write PNGs under their own key names; the agent still sees them."""
    from orrunfx.mcp.server import _with_picture

    png = tmp_path / "body.png"
    e = Engine()
    e.new_scene("fluid_tank_gate", spacing=0.1, device="cpu")
    e.scene_image(width=200, path=str(png))
    r = _with_picture({"out_png": str(png), "poses": 2})
    assert [c.type for c in r.content] == ["text", "image"] and r.structured_content["result"]["image"] == str(png)
    assert _with_picture({"path": "scene.orrun"}) == {"path": "scene.orrun"}

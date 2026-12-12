# SPDX-License-Identifier: GPL-3.0-or-later
"""Breakables through the command API, the node graph, scene files and USD caches."""

import numpy as np
import pytest

from orrunfx.core.commands import CommandError, Engine
from orrunfx.destruction.fracture import box_mesh


def _engine():
    e = Engine()
    e.create_object("breakable", "wall", position=[0, 0, 0.5], half_extents=[0.6, 0.1, 0.5], pieces=12, detail=0.0)
    return e


def test_create_a_breakable_and_simulate_it():
    e = _engine()
    nodes = {n["id"]: n["type"] for n in e.describe_graph()["nodes"]}
    assert nodes["wall"] == "breakable" and "rigid_solver" in nodes.values()
    e.step(frames=2)
    st = e.get_scene_stats()["rigid"]["breakables"]["wall"]
    assert st["pieces"] >= 8 and st["bonds"] > st["pieces"] and st["broken"] == 0


def test_fracture_and_glue_nodes_change_every_breakable_on_their_wire():
    e = _engine()
    e.create_node("fracture", "frac", params={"pieces": 6, "style": "stone"})
    e.create_node("glue", "weak", params={"strength": 0.01, "anchored": "off"})
    e.disconnect("wall", "objects", "rigid_solver", "objects")
    e.connect("wall", "objects", "frac", "objects")
    e.connect("frac", "objects", "weak", "objects")
    e.connect("weak", "objects", "rigid_solver", "objects")
    wall = e.get_object("wall")
    assert (wall["pieces"], wall["style"], wall["strength"], wall["anchored"]) == (6, "stone", 0.01, False)


def test_bad_values_are_refused_and_change_nothing():
    e = _engine()
    for param, value in (("pieces", 0), ("material", "cheese"), ("style", "lace"), ("strength", -1.0)):
        with pytest.raises(CommandError):
            e.set_param("wall", param, value)
    assert e.get_object("wall")["pieces"] == 12


def test_scene_files_keep_breakables(tmp_path):
    e = _engine()
    e.set_param("wall", "material", "brick")
    e.save_scene(str(tmp_path / "s.json"))
    e2 = Engine()
    e2.load_scene(str(tmp_path / "s.json"))
    assert e2.get_object("wall")["material"] == "brick"


def test_a_modeled_solid_breaks_too_and_lives_in_the_scene():
    e = Engine()
    v, f = box_mesh((0.2, 0.2, 0.2))
    e.create_object("breakable", "block", shape="mesh", points=(v + [0, 0, 0.2]).tolist(), triangles=f.tolist(),
                    pieces=6, material="stone", detail=0.0)
    assert "block" not in e.scene.graph["nodes"]
    e.set_param("block", "pieces", 4)
    e.translate_object("block", [0.0, 0.0, 1.0])
    assert e.get_object("block")["position"][2] == pytest.approx(1.0)
    e.step(frames=1)
    assert e.get_scene_stats()["rigid"]["breakables"]["block"]["pieces"] >= 3
    with pytest.raises(CommandError, match="closed"):
        e.create_object("breakable", "open", shape="mesh", points=v.tolist(), triangles=f[:-2].tolist())
    e.delete_object("block")
    assert "block" not in e.scene.object_names()


def test_usd_cache_holds_every_piece_with_its_broken_faces(tmp_path):
    pxr = pytest.importorskip("pxr")
    e = Engine()
    e.create_object("breakable", "wall", position=[0, 0, 0.5], half_extents=[0.6, 0.1, 0.5], pieces=6, detail=0.05)
    e.start_recording()
    e.step(frames=2)
    out = e.export_cache(str(tmp_path / "c.usda"))
    stage = pxr.Usd.Stage.Open(out["path"])
    pieces = [p for p in stage.Traverse() if p.GetName().startswith("piece_")]
    assert len(pieces) == e.get_scene_stats()["rigid"]["breakables"]["wall"]["pieces"]
    inside = [p for p in stage.Traverse() if p.GetName() == "interior"]
    assert inside
    mesh = pxr.UsdGeom.Mesh(stage.GetPrimAtPath(pieces[0].GetPath().AppendChild("geo")))
    pts = np.array(mesh.GetPointsAttr().Get())
    assert len(pts) > 8

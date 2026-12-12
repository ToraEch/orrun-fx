# SPDX-License-Identifier: GPL-3.0-or-later
"""Sound materials as scene data: the rigid box tag, the Sound Material node, choice parameters, old files."""

import json

import pytest

from orrunfx.audio.modal import materials
from orrunfx.audio.modal.render import guess_material, material_of
from orrunfx.core import nodegraph as G
from orrunfx.core import params as P
from orrunfx.core.commands import CommandError, Engine
from orrunfx.scene.scene import RigidBox, Scene


def test_the_choice_list_is_the_sound_engines_material_library():
    assert P.SOUND_MATERIALS[0] == "auto"
    assert set(P.SOUND_MATERIALS[1:]) == set(materials.MATERIALS)


def test_choice_parameters_check_and_describe_themselves():
    spec = P.SPECS["rigid_box"]["sound_material"]
    spec.check("sound_material", "glass")
    for bad in ("teapot", 3.0, None, ""):
        with pytest.raises(ValueError, match="one of"):
            spec.check("sound_material", bad)
    d = spec.to_dict()
    assert d["choices"][0] == "auto" and "steel" in d["choices"]
    json.dumps(d)
    assert P.SPECS["rigid_box"]["density"].to_dict()["choices"] == []  # numbers have none


def test_material_of_uses_the_tag_or_guesses():
    box = RigidBox("b", (0, 0, 0), (0.1, 0.1, 0.1), density=7850.0)
    assert box.sound_material == "auto" and material_of(box) == guess_material(7850.0)
    box.sound_material = "glass"
    assert material_of(box) == "glass"


def test_set_param_tags_a_box_and_refuses_unknown_materials():
    e = Engine(Scene(rigid_boxes=[RigidBox("crate", (0, 0, 0.5), (0.1, 0.1, 0.1), 700.0)]))
    e.set_param("crate", "sound_material", "wood")
    assert e.scene.rigid_boxes[0].sound_material == "wood" and e.get_object("crate")["sound_material"] == "wood"
    with pytest.raises(CommandError, match="one of"):
        e.set_param("crate", "sound_material", "cheese")
    e.undo()
    assert e.scene.rigid_boxes[0].sound_material == "auto"
    assert e.object_modes("crate", max_modes=2)["material"] == guess_material(700.0)
    e.set_param("crate", "sound_material", "steel")
    assert e.object_modes("crate", max_modes=2)["material"] == "steel"
    assert "choices" in e.describe_params("rigid_box")["rigid_box"]["sound_material"]


def test_sound_material_node_tags_everything_on_its_wire():
    g = G.Graph()
    a = g.add_node("rigid_box", "a", {"position": (0.0, 0.0, 0.5)})
    b = g.add_node("rigid_box", "b", {"position": (0.3, 0.0, 0.5), "sound_material": "glass"})
    arr = g.add_node("array", "arr", {"count": 3})
    tag = g.add_node("sound_material", "tag", {"material": "ceramic"})
    solver, out = g.add_node("rigid_solver"), g.add_node("output")
    g.connect(a, "objects", arr, "objects")
    g.connect(arr, "objects", tag, "objects")
    g.connect(tag, "objects", solver, "objects")
    g.connect(b, "objects", solver, "objects")
    g.connect(solver, "state", out, "solvers")
    cooked = g.cook()
    tags = {box.name: box.sound_material for box in cooked.rigid_boxes}
    assert tags == {"a": "ceramic", "a.001": "ceramic", "a.002": "ceramic", "b": "glass"}
    with pytest.raises(G.GraphError, match="one of"):
        g.set_param(tag, "material", "auto-tune")
    g.set_param(tag, "material", "auto")
    assert {box.sound_material for box in g.cook().rigid_boxes} == {"auto", "glass"}


def test_scene_round_trip_keeps_the_tag_and_old_graphs_still_load():
    s = Scene(rigid_boxes=[RigidBox("crate", (0, 0, 0.5), (0.1, 0.1, 0.1), 700.0, sound_material="wood")])
    back = Scene.from_dict(json.loads(json.dumps(s.to_dict())))
    assert back.rigid_boxes[0].sound_material == "wood"
    g = G.Graph(G.graph_from_scene(s))
    assert g.nodes["crate"]["params"]["sound_material"] == "wood"
    # a file saved before the tag existed: no sound_material on its rigid_box node, no field on its boxes
    old = json.loads(json.dumps(g.data))
    del old["nodes"]["crate"]["params"]["sound_material"]
    G.Graph(old).validate()
    assert old["nodes"]["crate"]["params"]["sound_material"] == "auto"
    d = s.to_dict()
    del d["rigid_boxes"][0]["sound_material"]
    d["graph"] = None
    assert Scene.from_dict(d).rigid_boxes[0].sound_material == "auto"
    # but a node missing a parameter that has always been there is still refused
    with pytest.raises(G.GraphError, match="do not match"):
        G.Graph({"nodes": {"a": {"type": "array", "params": {"count": 3}, "pos": [0, 0]}}, "links": []}).validate()


def test_render_uses_the_tag(tmp_path):
    s = Scene(rigid_boxes=[RigidBox("pane", (0, 0, 0.3), (0.2, 0.15, 0.006), 2600.0, sound_material="glass")])
    r = Engine(s).render_sound(0.5, str(tmp_path), floor=False, max_modes=8)
    assert r["materials"]["pane"] == "glass"
    r2 = Engine(s).render_sound(0.5, str(tmp_path / "b"), {"pane": "steel"}, floor=False, max_modes=8)
    assert r2["materials"]["pane"] == "steel"  # an explicit choice wins over the tag


def test_agent_reference_lists_the_choices():
    from orrunfx.agent import reference

    text = reference()
    assert "### Sound Material (`sound_material`)" in text and "one of auto, ceramic" in text

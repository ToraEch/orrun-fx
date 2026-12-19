# SPDX-License-Identifier: GPL-3.0-or-later
"""Scene format versions and node type versions (docs/SCENE_FORMAT.md): old scenes always open, and a
node keeps the behaviour of the version it was made with until it is upgraded."""

import json
from pathlib import Path

import pytest

from orrunfx.core import nodegraph as G
from orrunfx.core.commands import COMMANDS, CommandError, Engine
from orrunfx.core.params import ParamSpec
from orrunfx.scene import fileformat as F

CORPUS = sorted((Path(__file__).parent.parent / "data" / "scenes").glob("*.orrun"))
# corpus files saved on purpose with an older node version (that node keeps cooking with its old code)
OUTDATED = {"format2-hair-sim-v1.orrun": ["sim"], "format2-hair-sim-v2.orrun": ["sim"],
            "format2-scatter-v1.orrun": ["pebbles"], "format5-gas-maccormack.orrun": ["box", "torch"],
            "format6-hair-object-v1.orrun": ["mane"], "format10-gas-domain-v2.orrun": ["box", "torch"],
            "format10-mpm-snow-v1.orrun": ["snowball"]}


# -- the scene file format ---------------------------------------------------------------------------
def test_saved_scenes_carry_the_format_version(tmp_path):
    e = Engine()
    e.new_scene("dam_break")
    e.save_scene(str(tmp_path / "a.orrun"))
    data = json.loads((tmp_path / "a.orrun").read_text())
    assert data["format"]["name"] == "orrun-scene" and data["format"]["version"] == F.FORMAT_VERSION
    assert all(n["version"] >= 1 for n in data["graph"]["nodes"].values())
    assert e.describe_scene()["format_version"] == F.FORMAT_VERSION


@pytest.mark.parametrize("path", CORPUS, ids=[p.name for p in CORPUS])
def test_every_scene_in_the_corpus_opens_and_builds(path):
    """Every format ever shipped keeps opening. Add a file here whenever FORMAT_VERSION goes up."""
    e = Engine()
    out = e.load_scene(str(path))
    v = json.loads(path.read_text()).get("format", {}).get("version", 0)
    assert len(out["upgraded"]) == F.FORMAT_VERSION - v
    assert out["outdated_nodes"] == OUTDATED.get(path.name, [])
    if e.scene.rigid_boxes or e.scene.fluids:
        e.build()


def test_mpm_body_v1_snow_keeps_the_first_snow():
    """MPM Body version 1's snow is Stomakhin 2013's; upgrading makes it packed snow (Cam-Clay, version 2)."""
    e = Engine()
    e.load_scene(str(Path(__file__).parent.parent / "data" / "scenes" / "format10-mpm-snow-v1.orrun"))
    assert [b.material for b in e.scene.mpm_bodies] == ["snow"]
    up = e.upgrade_node("snowball")
    assert (up["from_version"], up["version"]) == (1, 2) and up["params"]["material"] == "packed_snow"
    assert [b.material for b in e.scene.mpm_bodies] == ["packed_snow"]


def test_migration_from_format_0_marks_nodes_version_1():
    old = {"settings": {}, "graph": {"nodes": {"a": {"type": "grid", "params": {}}}, "links": []}}
    new, done = F.migrate(old)
    assert new["graph"]["nodes"]["a"]["version"] == 1 and new["format"]["version"] == F.FORMAT_VERSION
    assert "version" not in old["graph"]["nodes"]["a"]  # the input is never changed
    assert done and done[0].startswith("format 0")
    assert F.migrate(new) == (new, [])


def test_newer_or_foreign_files_are_refused_clearly(tmp_path):
    e = Engine()
    newer = {"format": {"name": "orrun-scene", "version": F.FORMAT_VERSION + 1, "app": "9.0"}}
    (tmp_path / "n.orrun").write_text(json.dumps(newer))
    with pytest.raises(CommandError, match="Update Orrun FX"):
        e.load_scene(str(tmp_path / "n.orrun"))
    (tmp_path / "x.orrun").write_text(json.dumps({"format": {"name": "something-else", "version": 1}}))
    with pytest.raises(CommandError, match="not an Orrun FX scene"):
        e.load_scene(str(tmp_path / "x.orrun"))
    (tmp_path / "b.orrun").write_text(json.dumps({"format": {"name": "orrun-scene", "version": "1"}}))
    with pytest.raises(CommandError, match="whole number"):
        e.load_scene(str(tmp_path / "b.orrun"))


def test_every_migration_step_exists():
    assert sorted(F.MIGRATIONS) == list(range(F.FORMAT_VERSION))


# -- node type versions ------------------------------------------------------------------------------
@pytest.fixture
def scale_v2():
    """A test node: version 1 scales by `amount`, version 2 renames it to `factor` and doubles it."""
    name = "test_versioned_scale"
    spec = ParamSpec("Amount", "", 0.0, 100.0, 0.0, 10.0)

    @G.node(name, "Versioned Scale", "attribute", "attribute", inputs=[G.Socket("geometry", "geometry")],
            outputs=[G.Socket("geometry", "geometry")], params={"amount": spec}, defaults={"amount": 1.0})
    def _v1(ctx, inputs, p):
        g = inputs["geometry"].copy()
        g.attribs["point"]["P"] = g.P * p["amount"]
        return {"geometry": g}

    yield name, _v1
    G.NODE_TYPES.pop(name, None)
    G.NODE_VERSIONS.pop(name, None)


def _add_v2(name):
    @G.node(name, "Versioned Scale", "attribute", "attribute", inputs=[G.Socket("geometry", "geometry")],
            outputs=[G.Socket("geometry", "geometry")],
            params={"factor": ParamSpec("Factor", "", 0.0, 100.0, 0.0, 10.0)}, defaults={"factor": 1.0},
            version=2, upgrade=lambda p: {"factor": p["amount"] * 2})
    def _v2(ctx, inputs, p):
        g = inputs["geometry"].copy()
        g.attribs["point"]["P"] = g.P * p["factor"] * 0.5  # same result as v1 for upgraded params
        return {"geometry": g}


def test_old_nodes_keep_their_version_until_upgraded(scale_v2, tmp_path):
    name, _ = scale_v2
    e = Engine()
    e.create_node("grid", "g", {"size": [2, 2, 0], "rows": 2, "columns": 2})
    e.create_node(name, "s", {"amount": 3.0})
    e.connect("g", "geometry", "s", "geometry")
    e.save_scene(str(tmp_path / "old.orrun"))
    _add_v2(name)
    assert G.NODE_TYPES[name].version == 2
    e2 = Engine()
    out = e2.load_scene(str(tmp_path / "old.orrun"))
    assert out["outdated_nodes"] == ["s"]
    n = e2.get_node("s")
    assert (n["version"], n["latest_version"]) == (1, 2) and n["params"] == {"amount": 3.0}
    assert e2.geometry("s").P[:, 0].max() == pytest.approx(3.0)  # still cooks with version 1
    up = e2.upgrade_node("s")
    assert (up["from_version"], up["version"]) == (1, 2) and up["params"] == {"factor": 6.0}
    assert e2.geometry("s").P[:, 0].max() == pytest.approx(3.0)
    e2.undo()
    assert e2.get_node("s")["version"] == 1
    e2.create_node(name, "fresh", {})
    assert e2.get_node("fresh")["version"] == 2
    assert e2.upgrade_node("fresh")["from_version"] == 2  # already newest: nothing to do


def test_a_node_from_a_newer_build_is_refused(scale_v2, tmp_path):
    name, _ = scale_v2
    data = {"graph": {"nodes": {"s": {"type": name, "version": 7, "params": {"amount": 1.0}, "pos": [0, 0]}},
                      "links": []}}
    (tmp_path / "s.orrun").write_text(json.dumps(data))
    with pytest.raises(CommandError, match="newer Orrun FX"):
        Engine().load_scene(str(tmp_path / "s.orrun"))


def test_registering_versions_is_checked(scale_v2):
    name, fn = scale_v2
    with pytest.raises(ValueError, match="twice"):
        G.node(name, "X", "attribute", "attribute")(fn)
    with pytest.raises(ValueError, match="upgrade"):
        G.node(name, "X", "attribute", "attribute", version=2)(fn)
    with pytest.raises(ValueError, match="needs version 3"):
        G.node(name, "X", "attribute", "attribute", version=4, upgrade=lambda p: p)(fn)


def test_upgrade_is_an_mcp_tool():
    assert "upgrade_node" in COMMANDS

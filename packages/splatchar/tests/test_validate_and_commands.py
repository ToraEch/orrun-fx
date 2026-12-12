# SPDX-License-Identifier: GPL-3.0-or-later
import json

import numpy as np
import pytest
from pxr import Sdf, Usd, Vt

from splatchar import cli, commands
from splatchar.package import publish
from splatchar.stub import stub_arm
from splatchar.validate import validate_stage


def _codes(stage):
    return {i.code for i in validate_stage(stage) if i.severity == "error"}


@pytest.fixture
def stage(tmp_path):
    return Usd.Stage.Open(str(publish(stub_arm(), tmp_path).path))


def test_rejects_wrong_units_and_axis(stage):
    stage.SetMetadata("metersPerUnit", 0.01)
    stage.SetMetadata("upAxis", "Y")
    assert {"units", "up_axis"} <= _codes(stage)


def test_rejects_bad_skin_weights(stage):
    pv = stage.GetPrimAtPath("/StubArm/Geo/Body").GetAttribute("primvars:skel:jointWeights")
    w = np.array(pv.Get())
    w[:10] = 0.9
    pv.Set(Vt.FloatArray.FromNumpy(w))
    assert "skin_weights" in _codes(stage)


def test_rejects_muscle_on_missing_joint(stage):
    m = stage.GetPrimAtPath("/StubArm/Anatomy/Muscles/biceps_brachii_L")
    m.GetAttribute("splatchar:muscle:insertion").Set("root/nowhere")
    assert "muscle_joint" in _codes(stage)


def test_rejects_moved_splats(stage):
    sp = stage.GetPrimAtPath("/StubArm/Splats/Skin")
    pos = np.array(sp.GetAttribute("positions").Get())
    pos[0] += 0.05
    sp.GetAttribute("positions").Set(Vt.Vec3fArray.FromNumpy(pos))
    assert "splat_rest_mismatch" in _codes(stage)


def test_rejects_bad_opacity(stage):
    sp = stage.GetPrimAtPath("/StubArm/Splats/Skin")
    op = np.array(sp.GetAttribute("opacities").Get())
    op[0] = 3.0  # a logit, not a linear opacity
    sp.GetAttribute("opacities").Set(Vt.FloatArray.FromNumpy(op))
    assert "splat_opacity" in _codes(stage)


def test_rejects_missing_skeleton(tmp_path):
    pub = publish(stub_arm(), tmp_path)
    layer = Sdf.Layer.FindOrOpen(str(pub.path.parent / "rig.usda"))
    del layer.GetPrimAtPath("/StubArm").nameChildren["Skel"]
    assert "no_skeleton" in _codes(Usd.Stage.Open(str(pub.path)))


def test_rejects_thick_surfels(stage):
    sp = stage.GetPrimAtPath("/StubArm/Splats/Skin")
    a = sp.GetAttribute("primvars:splatchar:bind:localScale")
    v = np.array(a.Get())
    v[:, 2] = 0.001
    a.Set(Vt.Vec3fArray.FromNumpy(v))
    assert "splat_scale" in _codes(stage)


def test_commands_and_cli(tmp_path, capsys):
    out = commands.run("create_stub_character", out_dir=str(tmp_path))
    assert out["version"] == "stub_arm_v001" and out["splats"] > 0
    assert commands.run("validate", path=out["path"])["ok"]
    info = commands.run("package_info", path=out["path"])
    assert info["joints"] == 4 and info["muscles"] == 2 and info["upAxis"] == "Z"
    assert cli.main(["validate", "--path", out["path"]]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["ok"] is True
    names = {c["name"] for c in commands.run("list_commands")["commands"]}
    assert {"create_stub_character", "validate", "package_info"} <= names


def test_mcp_server_exposes_every_command():
    pytest.importorskip("mcp")
    import anyio

    from splatchar.mcp_server import build_server

    tools = anyio.run(build_server().list_tools)
    assert {t.name for t in tools} == set(commands.COMMANDS)

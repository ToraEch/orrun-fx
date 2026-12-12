# SPDX-License-Identifier: GPL-3.0-or-later
"""Smoke and fire in Blender: a real gas sequence from the engine, shaded and rendered in Cycles (needs bpy)."""

import json

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

from orrunfx.gas.vdb import VdbGrid, write_vdb  # noqa: E402
from orrunfx.render import blender_pyro as bp  # noqa: E402


@pytest.fixture(scope="module")
def gas(tmp_path_factory):
    """A small fire written the way export_gas_sequence writes it (numpy only: this job has no warp)."""
    folder = tmp_path_factory.mktemp("pyro") / "gas"
    folder.mkdir()
    tiles = np.array([[i, j, k] for i in (-1, 0) for j in (-1, 0) for k in (0, 1)])
    ijk = np.stack(np.meshgrid(*[np.arange(8)] * 3, indexing="ij"), -1)
    frames = []
    for f in (3, 6):
        pos = (tiles[:, None, None, None, :] * 8 + ijk[None] + 0.5) * 0.05
        r = np.linalg.norm(pos - (0.0, 0.0, 0.25 + 0.02 * f), axis=-1)
        blob = np.clip(1.0 - r / 0.3, 0.0, 1.0).astype(np.float32)
        grids = [VdbGrid("density", tiles, blob * 0.5, 0.05, (0, 0, 0)),
                 VdbGrid("temperature", tiles, blob * 1800.0, 0.05, (0, 0, 0)),
                 VdbGrid("flame", tiles, (blob > 0.6).astype(np.float32), 0.05, (0, 0, 0))]
        write_vdb(folder / f"gas_{f:04d}.vdb", grids)
        frames.append({"frame": f, "file": f"gas_{f:04d}.vdb"})
    (folder / "pyro.json").write_text(json.dumps({
        "format": "orrunfx-pyro-1", "domain": "fire", "lo": [-0.4, -0.4, 0.0], "hi": [0.4, 0.4, 0.8],
        "voxel_size": 0.05, "ambient": 293.15, "fps": 24, "burns": True, "frames": frames}))
    return folder


@pytest.mark.parametrize("text,expected", [("all", [3, 6]), ("6", [6]), ("1-6", [3, 6]), ("6 3 9", [6, 3])])
def test_parse_frames_keeps_written_frames(text, expected):
    assert bp.parse_frames(text, [3, 6]) == expected


def test_manifest_describes_the_domain(gas):
    man = json.loads((gas / "pyro.json").read_text())
    assert man["format"] == "orrunfx-pyro-1" and man["burns"] is True
    assert [f["file"] for f in man["frames"]] == ["gas_0003.vdb", "gas_0006.vdb"]
    assert all((gas / f["file"]).is_file() for f in man["frames"])


def test_build_and_render_fire(gas, tmp_path):
    a = bp.args(["--dir", str(gas), "--out", str(tmp_path / "f_####"), "--frames", "6", "--samples", "4",
                 "--res", "64x36", "--device", "CPU", "--blend", str(tmp_path / "s.blend")])  # fmt: skip
    info = bp.build(a)
    assert info["frames"] == [6] and info["burns"]
    vol = bpy.data.objects["Pyro"]
    assert vol.type == "VOLUME" and vol.active_material.name == "Pyro"
    nodes = {n.bl_idname for n in vol.active_material.node_tree.nodes}
    assert "ShaderNodeVolumePrincipled" in nodes
    out = bp.render(a, info)
    assert len(out) == 1 and (tmp_path / "f_0006.png").stat().st_size > 0
    vol.data.grids.load()
    assert {"density", "temperature", "flame"} <= {g.name for g in vol.data.grids}
    assert (tmp_path / "s.blend").is_file()


def test_missing_frames_are_a_clear_error(gas, tmp_path):
    a = bp.args(["--dir", str(gas), "--out", str(tmp_path / "f"), "--frames", "99"])
    with pytest.raises(RuntimeError, match="were written"):
        bp.build(a)

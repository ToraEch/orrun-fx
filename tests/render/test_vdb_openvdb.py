# SPDX-License-Identifier: GPL-3.0-or-later
"""Files from our VDB writer open in the real OpenVDB library and in Blender (needs bpy)."""

import sys
from pathlib import Path

import numpy as np
import pytest

from orrunfx.gas.vdb import VdbGrid, write_vdb

bpy = pytest.importorskip("bpy")


def _openvdb():
    try:
        import openvdb  # Blender's own build, inside the bpy package

        return openvdb
    except ImportError:
        pass
    # bpy's own Python folder (bpy/<version>/python/lib/python3.x/site-packages, or Lib\site-packages on Windows)
    roots = Path(bpy.__file__).parents
    found = [p for r in roots for pat in ("python/lib/python3*/site-packages", "python/Lib/site-packages")
             for p in r.glob(pat)]
    for p in found:
        if (p / "openvdb").exists() or list(p.glob("openvdb*.so")) or list(p.glob("openvdb*.pyd")):
            sys.path.append(str(p))
            import openvdb

            return openvdb
    pytest.skip("this bpy build has no openvdb module")


def grids():
    rng = np.random.default_rng(2)
    tiles = np.unique(rng.integers(-20, 20, size=(30, 3)), axis=0)
    dens = rng.random((len(tiles), 8, 8, 8)).astype(np.float32)
    dens[dens < 0.5] = 0.0
    vel = rng.normal(size=(len(tiles), 8, 8, 8, 3)).astype(np.float32)
    return [VdbGrid("density", tiles, dens, 0.05, (0.1, 0.2, 0.3)), VdbGrid("velocity", tiles, vel, 0.05, (0.1, 0.2, 0.3))]


def test_openvdb_reads_every_voxel(tmp_path):
    vdb = _openvdb()
    gs = grids()
    path = write_vdb(tmp_path / "x.vdb", gs)
    read, _meta = vdb.readAll(str(path))
    by = {g.name: g for g in read}
    d = by["density"]
    assert d.activeVoxelCount() == int((gs[0].blocks > 0).sum())
    assert d.transform.voxelSize()[0] == pytest.approx(0.05)
    assert d.transform.indexToWorld((0, 0, 0)) == pytest.approx((0.1, 0.2, 0.3))
    acc = d.getConstAccessor()
    for t, b in zip(gs[0].tiles[:6], gs[0].blocks[:6], strict=True):
        for ijk in [(0, 0, 0), (7, 3, 1), (2, 5, 7)]:
            assert acc.getValue(tuple(int(v) for v in t * 8 + ijk)) == pytest.approx(float(b[ijk]))
    v = by["velocity"].getConstAccessor()
    t, b = gs[1].tiles[3], gs[1].blocks[3]
    assert v.getValue(tuple(int(x) for x in t * 8 + (4, 4, 4))) == pytest.approx(tuple(float(x) for x in b[4, 4, 4]))


def test_blender_loads_the_grids(tmp_path):
    path = write_vdb(tmp_path / "y.vdb", grids())
    vol = bpy.data.volumes.new("smoke")
    vol.filepath = str(path)
    vol.grids.load()
    assert vol.grids.error_message == ""
    assert {(g.name, g.data_type) for g in vol.grids} == {("density", "FLOAT"), ("velocity", "VECTOR_FLOAT")}

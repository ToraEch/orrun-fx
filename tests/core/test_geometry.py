# SPDX-License-Identifier: GPL-3.0-or-later
"""Geometry: attributes on points, vertices, prims and detail; groups; delete and merge."""

import numpy as np
import pytest

from orrunfx.core.geometry import Geometry, GeometryError, pattern_mask


def quad_pair() -> Geometry:
    """Two quads sharing an edge: 6 points, 8 vertices, 2 prims."""
    P = [[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0], [1, 1, 0], [2, 1, 0]]
    return Geometry.from_polys(P, [[0, 1, 4, 3], [1, 2, 5, 4]])


def test_counts_and_topology():
    g = quad_pair()
    assert g.counts() == {"point": 6, "vertex": 8, "prim": 2, "detail": 1}
    assert g.prim_points(1).tolist() == [1, 2, 5, 4]
    assert g.vertex_prim().tolist() == [0, 0, 0, 0, 1, 1, 1, 1]
    tris, owner = g.triangles()
    assert tris.shape == (4, 3) and owner.tolist() == [0, 1, 0, 1]


@pytest.mark.parametrize("cls", ["point", "vertex", "prim", "detail"])
def test_attributes_on_every_class(cls):
    g = quad_pair()
    n = g.count(cls)
    g.set_attrib(cls, "f", np.arange(n, dtype=float))
    g.set_attrib(cls, "i", list(range(n)), type="int")
    g.set_attrib(cls, "s", [f"x{k}" for k in range(n)])
    g.add_attrib(cls, "Cd", "float", 3, default=(1.0, 0.5, 0.0))
    info = {i.name: (i.type, i.size) for i in g.attrib_info(cls)}
    assert info["f"] == ("float", 1) and info["i"] == ("int", 1) and info["s"] == ("string", 1)
    assert info["Cd"] == ("float", 3)
    assert g.attrib(cls, "Cd")[n - 1].tolist() == [1.0, 0.5, 0.0]
    rows = g.rows(cls, 0, 100)
    assert rows["total"] == n and rows["columns"]["s"][-1] == f"x{n - 1}"


def test_one_value_broadcasts_and_bad_shapes_are_refused():
    g = quad_pair()
    g.set_attrib("point", "pscale", 2.0)
    assert g.attrib("point", "pscale").tolist() == [2.0] * 6
    g.set_attrib("point", "v", [0.0, 0.0, 1.0])  # one vector for all points
    assert g.attrib("point", "v").shape == (6, 3)
    with pytest.raises(GeometryError, match="one value"):
        g.set_attrib("point", "bad", [1.0, 2.0, 3.0, 4.0, 5.0])
    with pytest.raises(GeometryError, match="NaN"):
        g.set_attrib("point", "bad", [np.nan] * 6)
    with pytest.raises(GeometryError, match="name"):
        g.set_attrib("point", "2bad", 1.0)
    with pytest.raises(GeometryError, match="position"):
        g.set_attrib("point", "P", 1.0)
    with pytest.raises(GeometryError, match="cannot be removed"):
        g.remove_attrib("point", "P")


def test_missing_attribute_names_what_exists():
    g = quad_pair()
    g.set_attrib("point", "pscale", 1.0)
    with pytest.raises(GeometryError, match="pscale"):
        g.attrib("point", "density")


def test_groups_select_patterns_and_inversion():
    g = quad_pair()
    g.set_group("point", "left", [True, False, False, True, False, False])
    assert g.select("point", "left").sum() == 2
    assert g.select("point", "!left").sum() == 4
    assert g.select("point", "left 5").tolist() == [True, False, False, True, False, True]
    assert g.select("point", "").all()
    assert pattern_mask("0-9:3 20", 25).nonzero()[0].tolist() == [0, 3, 6, 9, 20]
    with pytest.raises(GeometryError, match="no point group"):
        g.select("point", "nope")
    with pytest.raises(GeometryError, match="one true/false"):
        g.set_group("prim", "x", [True])


def test_delete_points_drops_their_prims_and_keeps_attributes_aligned():
    g = quad_pair()
    g.set_attrib("point", "id", list(range(6)), type="int")
    g.set_attrib("prim", "piece", ["a", "b"])
    g.set_attrib("vertex", "corner", list(range(8)), type="int")
    g.set_group("point", "right", [False, False, True, False, False, True])
    out = g.delete("point", g.group("point", "right"))
    assert out.counts() == {"point": 4, "vertex": 4, "prim": 1, "detail": 1}
    assert out.attrib("point", "id").tolist() == [0, 1, 3, 4]
    assert out.attrib("prim", "piece").tolist() == ["a"]
    assert out.attrib("vertex", "corner").tolist() == [0, 1, 2, 3]
    assert out.prim_points(0).tolist() == [0, 1, 3, 2]  # remapped point numbers
    assert out.group("point", "right").sum() == 0
    assert g.count("point") == 6, "delete returns a copy"


def test_delete_prims_removes_unused_points_but_keeps_loose_ones():
    g = quad_pair()
    out = g.delete("prim", np.array([False, True]))
    assert out.counts()["point"] == 4 and out.counts()["prim"] == 1
    kept = g.delete("prim", np.array([False, True]), keep_points=True)
    assert kept.counts()["point"] == 6


def test_merge_fills_missing_attributes_and_offsets_topology():
    a, b = quad_pair(), quad_pair()
    a.set_attrib("point", "pscale", 2.0)
    b.set_attrib("prim", "name", ["p", "q"])
    b.set_group("point", "g", [True] * 6)
    m = Geometry.merge([a, b])
    assert m.counts() == {"point": 12, "vertex": 16, "prim": 4, "detail": 1}
    assert m.attrib("point", "pscale").tolist() == [2.0] * 6 + [0.0] * 6
    assert m.attrib("prim", "name").tolist() == ["", "", "p", "q"]
    assert m.group("point", "g").tolist() == [False] * 6 + [True] * 6
    assert m.prim_points(2).tolist() == [6, 7, 10, 9]


def test_merge_refuses_conflicting_types():
    a, b = quad_pair(), quad_pair()
    a.set_attrib("point", "x", 1.0)
    b.set_attrib("point", "x", ["text"] * 6)
    with pytest.raises(GeometryError, match="same"):
        Geometry.merge([a, b])


def test_copy_is_independent():
    g = quad_pair()
    g.set_attrib("point", "pscale", 1.0)
    c = g.copy()
    c.attrib("point", "pscale")[0] = 9.0
    c.P[0] = [5, 5, 5]
    assert g.attrib("point", "pscale")[0] == 1.0 and g.P[0].tolist() == [0, 0, 0]


def test_detail_values_and_spreadsheet_columns():
    g = quad_pair()
    g.set_detail("wind", [1.0, 0.0, 0.0])
    g.set_detail("label", "storm")
    assert g.detail("wind") == [1.0, 0.0, 0.0] and g.detail("label") == "storm"
    cols = [c[0] for c in g.column_names("point")]
    assert cols[:3] == ["P.x", "P.y", "P.z"]
    assert [c[0] for c in g.column_names("prim")][:2] == ["Vertices", "Closed"]
    assert g.value_text("prim", "", 0, -2) == "0 1 4 3"


def test_summary_is_json_friendly():
    import json

    g = quad_pair()
    g.set_attrib("point", "name", [f"n{i}" for i in range(6)])
    g.set_group("prim", "first", [True, False])
    s = g.summary()
    json.dumps(s)
    json.dumps(g.rows("prim", 0, 10))
    assert s["bounds"]["max"] == [2.0, 1.0, 0.0]
    assert {"class": "prim", "name": "first", "count": 1} in s["groups"]

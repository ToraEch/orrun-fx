# SPDX-License-Identifier: GPL-3.0-or-later
"""Viewport handles: the maths of each kind and the get_handles / move_handle commands."""

import numpy as np
import pytest

from orrunfx.core import handles as H
from orrunfx.core import nodegraph as G
from orrunfx.core.commands import COMMANDS, CommandError, Engine


def test_every_handle_names_real_parameters():
    for t, hs in H.HANDLES.items():
        assert t in G.NODE_TYPES, t
        for s in hs:
            for p in (*s.params, *s.origin):
                assert p in G.NODE_TYPES[t].params, (t, s.name, p)
            assert s.kind in ("move", "box", "radius", "scale", "rotate", "vector")
            H.describe(s, dict(G.NODE_TYPES[t].defaults))  # every handle draws from defaults


def test_move_axes_and_planes():
    s = H.spec("grid", "center")
    p = {"center": [0, 0, 0], "size": [1, 1, 0]}
    assert H.drag(s, p, "x", to=[2, 5, 7]) == {"center": [2, 0, 0]}
    assert H.drag(s, p, "xz", to=[2, 5, 7]) == {"center": [2, 0, 7]}
    assert H.drag(s, p, "center", by=[1, 2, 3]) == {"center": [1, 2, 3]}
    with pytest.raises(H.HandleError, match="exactly one"):
        H.drag(s, p, "x")
    with pytest.raises(H.HandleError, match="no part"):
        H.drag(s, p, "+x", to=[0, 0, 0])
    with pytest.raises(H.HandleError, match="finite"):
        H.drag(s, p, "x", to=[float("nan"), 0, 0])


def test_box_faces_corners_and_centred():
    corners = H.spec("tank", "box")
    p = {"lo": [0, 0, 0], "hi": [1, 1, 1]}
    assert H.drag(corners, p, "+x", to=[3, 9, 9]) == {"lo": [0, 0, 0], "hi": [3, 1, 1]}
    out = H.drag(corners, p, "-z", to=[0, 0, 5])  # past the other face: stops just short of it
    assert out["lo"][2] < out["hi"][2] == 1
    assert H.drag(corners, p, "center", to=[1, 1, 1]) == {"lo": [0.5, 0.5, 0.5], "hi": [1.5, 1.5, 1.5]}
    half = H.spec("rigid_box", "size")
    q = {"position": [0, 0, 1], "half_extents": [0.1, 0.1, 0.1]}
    r = H.drag(half, q, "+y", to=[0, 0.5, 0])
    assert r["half_extents"] == pytest.approx([0.1, 0.5, 0.1]) and r["position"] == pytest.approx([0, 0, 1])
    full = H.spec("box_mesh", "size")
    r = H.drag(full, {"center": [0, 0, 0], "size": [1, 1, 1]}, "-x", to=[-2, 0, 0])
    assert r["size"] == pytest.approx([4, 1, 1])


def test_radius_vector_and_scale():
    r = H.spec("sphere_mesh", "radius")
    assert H.drag(r, {"center": [1, 0, 0], "radius": 0.5}, "radius", to=[1, 2, 0]) == {"radius": 2.0}
    v = H.spec("line", "direction")
    out = H.drag(v, {"origin": [0, 0, 0], "direction": [0, 0, 1], "length": 1}, "tip", to=[0, 3, 4])
    assert out["direction"] == pytest.approx([0, 0.6, 0.8]) and out["length"] == pytest.approx(5)
    with pytest.raises(H.HandleError):
        H.drag(v, {"origin": [0, 0, 0], "direction": [0, 0, 1], "length": 1}, "tip", to=[0, 0, 0])
    sc = H.spec("transform_geometry", "scale")
    p = {"pivot": [1, 0, 0], "translate": [0, 0, 0], "scale": [1, 1, 1], "rotate": [0, 0, 0]}
    assert H.drag(sc, p, "y", to=[1, 2.5, 0])["scale"] == pytest.approx([1, 2.5, 1])
    assert H.drag(sc, p, "uniform", to=[1, 0, 2])["scale"] == pytest.approx([2, 2, 2])


def test_rotate_rings_change_one_euler_angle():
    s = H.spec("transform_geometry", "rotate")
    p = {"pivot": [0, 0, 0], "translate": [0, 0, 0], "rotate": [10, 20, 30]}
    assert H.drag(s, p, "y", by=15)["rotate"] == pytest.approx([10, 35, 30])
    ax = H.euler_axes([10, 20, 30])
    R = G.NODE_TYPES  # noqa: F841 - just to keep the import used in this test module
    from orrunfx.core.geo_nodes import _rotation

    # the ring for angle i is the axis that a small change of angle i turns about
    for i in range(3):
        d = np.zeros(3)
        d[i] = 1e-3
        dR = (_rotation(np.array([10, 20, 30]) + d) - _rotation([10, 20, 30])) @ _rotation([10, 20, 30]).T
        w = np.array([dR[2, 1], dR[0, 2], dR[1, 0]])
        assert np.cross(w / np.linalg.norm(w), ax[i]) == pytest.approx(np.zeros(3), abs=1e-4)
    u, _ = H.ring_basis(ax[2])
    assert H.drag(s, p, "z", to=(u * 2).tolist())["rotate"][2] == pytest.approx(0, abs=1e-9)


# -- commands ----------------------------------------------------------------------------------------
@pytest.fixture
def eng():
    e = Engine()
    e.create_node("grid", "g", {"size": [2, 2, 0], "rows": 3, "columns": 3})
    e.create_node("transform_geometry", "t", {})
    e.connect("g", "geometry", "t", "geometry")
    return e


def test_commands_are_tools():
    assert "get_handles" in COMMANDS and "move_handle" in COMMANDS


def test_get_and_move_handle(eng):
    hs = eng.get_handles("t")["handles"]
    assert [h["name"] for h in hs] == ["translate", "rotate", "scale", "pivot"]
    out = eng.move_handle("t", "translate", "z", to=[0, 0, 2])
    assert out["values"]["translate"] == [0, 0, 2] and out["keyed"] == []
    assert eng.geometry("t").P[:, 2].max() == pytest.approx(2)
    eng.undo()
    assert eng.geometry("t").P[:, 2].max() == pytest.approx(0)
    assert eng.get_handles("g")["handles"][1]["kind"] == "box"
    assert eng.get_handles("t", frame=3)["node"] == "t"
    with pytest.raises(CommandError, match="no handle"):
        eng.move_handle("t", "nope", "x", by=[1, 0, 0])
    with pytest.raises(CommandError):
        eng.get_handles("missing")


def test_move_handle_keys_animated_channels_and_refuses_expressions(eng):
    eng.set_keyframe("t", "translate", 0, 0.0, component="z")
    eng.set_keyframe("t", "translate", 10, 1.0, component="z")
    out = eng.move_handle("t", "translate", "z", to=[0, 0, 3], frame=5)
    assert out["keyed"] == ["translate.z"]
    keys = eng.get_animation("t")["channels"]["translate.z"]["keys"]
    assert [k[0] for k in keys] == [0, 5, 10] and keys[1][1] == pytest.approx(3)
    eng.move_handle("t", "translate", "x", by=[1, 0, 0], frame=5)  # a plain channel: set, not keyed
    assert eng.get_node("t")["params"]["translate"][0] == pytest.approx(1)
    eng.set_expression("t", "translate", "F * 0.1", component="y")
    with pytest.raises(CommandError, match="expression"):
        eng.move_handle("t", "translate", "y", by=[0, 1, 0], frame=5)
    with pytest.raises(CommandError, match="expression"):
        eng.move_handle("t", "translate", "center", by=[0, 1, 0], frame=5)


def test_move_handle_respects_parameter_limits():
    e = Engine()
    e.create_node("sphere_mesh", "s", {})
    with pytest.raises(CommandError):
        e.move_handle("s", "radius", "radius", to=[1e9, 0, 0])
    assert e.get_node("s")["params"]["radius"] == G.NODE_TYPES["sphere_mesh"].defaults["radius"]

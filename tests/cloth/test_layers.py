"""Layer order: higher layers start clear of the lower ones under them."""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx.cloth.layers import (
    LAYER_CLEARANCE,
    box_obstacle,
    check_layers,
    closest_on_triangles,
    stack_layers,
    vertex_layers,
)
from orrunfx.cloth.pattern import build_garment
from orrunfx.scene.scene import Garment, Panel, Scene


def tube(radius, z0=0.9, z1=1.3, h=0.02, arc=(0.0, 2 * np.pi), centre=(0.0, 0.0)):
    """A grid sheet rolled into (part of) a vertical tube: positions, triangles, angle per vertex."""
    a0, a1 = arc
    full = np.isclose(a1 - a0, 2 * np.pi)
    nu = max(int(np.ceil(radius * (a1 - a0) / h)), 3)
    nv = max(int(np.ceil((z1 - z0) / h)), 1)
    cols = nu if full else nu + 1
    ang = a0 + (a1 - a0) * np.arange(cols) / nu
    z = np.linspace(z0, z1, nv + 1)
    A, Z = np.meshgrid(ang, z)
    x = np.column_stack([centre[0] + radius * np.cos(A.ravel()), centre[1] + radius * np.sin(A.ravel()), Z.ravel()])
    tris = []
    for j in range(nv):
        for i in range(nu):
            i1 = (i + 1) % cols
            a, b, c, d = j * cols + i, j * cols + i1, (j + 1) * cols + i, (j + 1) * cols + i1
            tris += [(a, b, d), (a, d, c)]
    return x, np.array(tris), A.ravel()


def sheet(name, x, tris, layer, h=0.02, offset=0.0):
    return {"name": name, "positions": x, "triangles": tris, "layers": np.full(len(x), layer), "resolution": h,
            "offset": offset}  # fmt: skip


def radial(x, centre=(0.0, 0.0)):
    return np.hypot(x[:, 0] - centre[0], x[:, 1] - centre[1])


def test_one_layer_is_left_where_it_was():
    x, t, _ = tube(0.15)
    y, u, _ = tube(0.13)
    before = (x.copy(), y.copy())
    moved = stack_layers([sheet("shirt", x, t, 0), sheet("vest", y, u, 0)])
    assert moved == {"shirt": 0.0, "vest": 0.0}
    assert np.array_equal(x, before[0]) and np.array_equal(y, before[1])


def test_an_outer_layer_placed_inside_is_pushed_out_clear_of_the_inner_one():
    x, t, _ = tube(0.15)
    y, u, _ = tube(0.13)  # the coat was placed inside the shirt
    x0 = x.copy()
    moved = stack_layers([sheet("shirt", x, t, 0), sheet("coat", y, u, 1)])
    assert np.array_equal(x, x0), "the inner layer stays put"
    assert radial(y).min() >= 0.15 + LAYER_CLEARANCE - 1e-9
    assert moved["coat"] == pytest.approx(0.02 + LAYER_CLEARANCE, abs=2e-3)
    assert np.allclose(y[:, 2], tube(0.13)[0][:, 2]), "pushed straight out, not up or down"


def test_a_layer_already_clear_is_not_moved():
    x, t, _ = tube(0.15)
    y, u, _ = tube(0.18)
    y0 = y.copy()
    assert stack_layers([sheet("shirt", x, t, 0), sheet("coat", y, u, 1)])["coat"] == 0.0
    assert np.array_equal(y, y0)


def test_a_dent_is_pushed_out_and_its_neighbours_follow_smoothly():
    x, t, _ = tube(0.15)
    y, u, ang = tube(0.17)
    dent = (np.abs(ang - np.pi) < 0.25) & (np.abs(y[:, 2] - 1.1) < 0.05)
    y[dent, :2] *= 0.145 / 0.17  # a patch poked in through the shirt
    edges0 = np.linalg.norm(y[u[:, 0]] - y[u[:, 1]], axis=1)
    stack_layers([sheet("shirt", x, t, 0), sheet("coat", y, u, 1)])
    assert radial(y).min() >= 0.15 + LAYER_CLEARANCE - 1e-9
    # the far side of the coat, well clear of the dent, is untouched
    far = np.abs(ang) < 0.5
    assert np.allclose(radial(y)[far], 0.17)
    # no spike: edges change by a fraction of the push, not the whole of it
    edges1 = np.linalg.norm(y[u[:, 0]] - y[u[:, 1]], axis=1)
    assert np.max(np.abs(edges1 - edges0)) < 0.01


def test_a_lower_layer_on_the_front_does_not_push_the_back():
    x, t, _ = tube(0.15, arc=(-0.6, 0.6))  # a bib on the front (+x) only
    y, u, ang = tube(0.14)
    stack_layers([sheet("bib", x, t, 0), sheet("coat", y, u, 1)])
    r = radial(y)
    front = np.cos(ang) > np.cos(0.45)
    back = np.cos(ang) < 0
    assert r[front].min() >= 0.15 + LAYER_CLEARANCE - 1e-9
    assert np.allclose(r[back], 0.14), "the back has nothing under it"


def test_three_layers_stack_in_order_and_offsets_add_up():
    x, t, _ = tube(0.15)
    y, u, _ = tube(0.15)
    z, w, _ = tube(0.15)
    stack_layers([sheet("coat", z, w, 2, offset=0.003), sheet("shirt", x, t, 0, offset=0.001),
                  sheet("vest", y, u, 1, offset=0.002)])  # fmt: skip
    assert np.allclose(radial(x), 0.15)
    assert radial(y).min() >= 0.15 + 0.001 + 0.002 + LAYER_CLEARANCE - 1e-9
    assert radial(z).min() >= radial(y).max() + 0.002 + 0.003 + LAYER_CLEARANCE - 1e-6


def test_layers_are_measured_out_from_the_body():
    # a box body off the origin: "out" is away from its surface, not from the garments' middle axis
    body = box_obstacle((0.3, 0.0, 1.1), (0.10, 0.08, 0.3))
    x, t, _ = tube(0.15, centre=(0.3, 0.0))
    y, u, _ = tube(0.13, centre=(0.3, 0.0))
    stack_layers([sheet("shirt", x, t, 0), sheet("coat", y, u, 1)], [body])
    inner = closest_on_triangles(x, *body)
    outer = closest_on_triangles(y, *body)
    assert np.linalg.norm(y - outer, axis=1).min() >= np.linalg.norm(x - inner, axis=1).min()
    assert radial(y, (0.3, 0.0)).min() >= 0.15


def test_closest_point_on_a_box():
    pts, tris = box_obstacle((0, 0, 0), (1, 2, 3))
    q = np.array([[5.0, 0.5, 0.5], [0.2, -9.0, 0.1], [4.0, 4.0, 4.0], [0.0, 0.0, 3.5]])
    got = closest_on_triangles(q, pts, tris)
    assert np.allclose(got, [[1, 0.5, 0.5], [0.2, -2, 0.1], [1, 2, 3], [0, 0, 3]])


def test_a_panel_can_sit_on_a_higher_layer_than_its_garment():
    sq = [(0.0, 0.0), (0.1, 0.0), (0.1, 0.1), (0.0, 0.1)]
    g = Garment("shirt", panels=[Panel("front", sq), Panel("pocket", sq, position=(0.0, 0.0, 0.01), layer=1)])
    gm = build_garment(g.panels, g.seams, 0.03)
    lay = vertex_layers(g, gm.vertex_panel)
    assert set(lay[gm.vertex_panel == 0]) == {0} and set(lay[gm.vertex_panel == 1]) == {1}


@pytest.mark.parametrize(
    "garment, msg",
    [
        (Garment("g", layer=1.5), "whole number"),
        (Garment("g", panels=[Panel("p", [(0, 0), (1, 0), (0, 1)], layer="top")]), "whole number"),
        (Garment("g", contact_offset=-0.001), "contact_offset"),
        (Garment("g", contact_offset=0.5), "contact_offset"),
    ],
)
def test_bad_layer_settings_are_refused(garment, msg):
    with pytest.raises(ValueError, match=msg):
        check_layers([garment])


def test_layers_survive_a_save():
    sq = [(0.0, 0.0), (0.1, 0.0), (0.1, 0.1), (0.0, 0.1)]
    s = Scene()
    s.garments.append(Garment("coat", panels=[Panel("p", sq, layer=2)], layer=1, contact_offset=0.002))
    back = Scene.from_dict(s.to_dict())
    g = back.garments[0]
    assert (g.layer, g.contact_offset, g.panels[0].layer) == (1, 0.002, 2)


# -- in the solvers -------------------------------------------------------------------------
def _tube_garment(name, r, layer=0, offset=0.0, z0=0.85, height=0.3, res=0.03):
    """One panel rolled round a vertical axis, its side edges (3 cm apart) sewn together."""
    from orrunfx.scene.scene import Seam

    w = np.pi * r - 0.015
    p = Panel(name, [(-w, 0.0), (w, 0.0), (w, height), (-w, height)], position=(0.0, -r, z0), rotation=(90, 0, 0),
              wrap_radius=r)  # fmt: skip
    return Garment(name, [p], [Seam(name, 1, name, 3)], resolution=res, sew_time=0.3, layer=layer,
                   contact_offset=offset)  # fmt: skip


def _body_scene(backend, coat_layer=1, shirt_offset=0.0):
    from orrunfx.scene.scene import MeshCollider

    s = Scene()
    s.settings.cloth_backend = backend
    s.settings.gravity = (0.0, 0.0, 0.0)
    pts, tris = box_obstacle((0.0, 0.0, 1.0), (0.10, 0.08, 0.35))
    s.add(MeshCollider("body", points=[tuple(map(float, x)) for x in pts], triangles=[tuple(map(int, x)) for x in tris]))
    s.garments.append(_tube_garment("shirt", 0.16, offset=shirt_offset))
    s.garments.append(_tube_garment("coat", 0.15, layer=coat_layer))  # placed inside the shirt
    return s


def _outside(c, inner, outer):
    """Signed distance of the outer vertices over the inner layer from its surface, + outward (from the axis).

    A vertex more than 1.5 cm from the inner layer (beyond its hem) is not over it and is left out.
    """
    xi, xo = c.positions(inner), c.positions(outer)
    q = closest_on_triangles(xo, xi, np.asarray(c.objects[inner]["triangles"]))
    over = np.linalg.norm(xo - q, axis=1) < 0.015
    out = q[:, :2] / np.linalg.norm(q[:, :2], axis=1)[:, None]
    return np.einsum("ij,ij->i", (xo - q)[over, :2], out[over])


def test_vbd_starts_the_outer_layer_outside():
    from orrunfx.core.simulation import Simulation

    sim = Simulation(_body_scene("vbd"))
    try:
        c = sim.solvers["cloth"]
        assert c.layer_push["coat"] > 0.01 and c.layer_push["shirt"] == 0.0
        assert _outside(c, "shirt", "coat").min() > LAYER_CLEARANCE * 0.9
    finally:
        sim.close()


@pytest.mark.zozo
@pytest.mark.slow
def test_zozo_keeps_a_coat_placed_inside_a_shirt_outside_it():
    from orrunfx.core.simulation import Simulation
    from orrunfx.solvers import cloth_zozo as Z

    if not Z.available()[0]:
        pytest.skip("ZOZO contact solver not installed (set ORRUNFX_ZOZO_ROOT)")
    sim = Simulation(_body_scene("zozo"))
    try:
        c = sim.solvers["cloth"]
        assert _outside(c, "shirt", "coat").min() > LAYER_CLEARANCE * 0.9
        sim.step(24)  # 1 s: the coat, pushed out past its cut size, pulls in onto the shirt and stops there
        out = _outside(c, "shirt", "coat")
        assert len(out) > 0.8 * c.objects["coat"]["count"]
        assert out.min() > 0.0, "never inside the shirt"
        assert np.median(out) < 0.004, "it settled onto the shirt"
    finally:
        sim.close()


@pytest.mark.zozo
@pytest.mark.slow
def test_zozo_contact_offset_keeps_layers_apart_by_their_thickness():
    from orrunfx.core.simulation import Simulation
    from orrunfx.solvers import cloth_zozo as Z

    if not Z.available()[0]:
        pytest.skip("ZOZO contact solver not installed (set ORRUNFX_ZOZO_ROOT)")
    gaps = []
    for offset in (0.0, 0.005):
        sim = Simulation(_body_scene("zozo", shirt_offset=offset))
        try:
            sim.step(24)
            gaps.append(float(np.median(_outside(sim.solvers["cloth"], "shirt", "coat"))))
        finally:
            sim.close()
    assert gaps[1] > gaps[0] + 0.004, gaps

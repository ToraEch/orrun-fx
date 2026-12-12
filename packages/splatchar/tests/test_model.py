# SPDX-License-Identifier: GPL-3.0-or-later
"""Field modeling: exact primitives, booleans that never break, sharp export, cages, surfels, commands."""

import numpy as np
import pytest

from splatchar import commands
from splatchar.model import sdf
from splatchar.model.cage import Cage, MeshField
from splatchar.model.contour import contour
from splatchar.model.recipe import Recipe, RecipeError
from splatchar.model.seed import quality, seed


def _mesh_volume(v, f):
    p = v[f]
    return float(np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() / 6.0)


def test_primitives_are_exact_distances():
    p = np.array([[0.2, 0.0, 0.0], [0.0, 0.0, 0.3], [0.0, 0.0, 0.0]])
    assert np.allclose(sdf.box(p, [0.2, 0.2, 0.2]), [0.1, 0.2, -0.1])
    assert np.allclose(sdf.sphere(p, 0.1), [0.1, 0.2, -0.1])
    assert np.allclose(sdf.cylinder(p, 0.1, 0.2), [0.1, 0.2, -0.1])
    sq = [[-0.1, -0.1], [0.1, -0.1], [0.1, 0.1], [-0.1, 0.1]]
    assert np.allclose(sdf.polygon2d(p[:, :2], sq), [0.1, -0.1, -0.1])
    # cone reduces to a cylinder when both radii match
    q = np.random.default_rng(0).normal(size=(200, 3)) * 0.2
    assert np.allclose(sdf.cone(q, 0.1, 0.1, 0.2), sdf.cylinder(q, 0.1, 0.2), atol=1e-12)


def test_blends_meet_the_hard_boolean_far_from_the_seam():
    a, b = np.array([0.5, -0.5]), np.array([-0.5, 0.5])
    for blend in ("smooth", "round", "chamfer"):
        assert np.allclose(sdf.union(a, b, blend, 0.05), np.minimum(a, b))
        assert np.allclose(sdf.intersect(a, b, blend, 0.05), np.maximum(a, b))


def test_sharp_export_keeps_rotated_box_edges_and_volume():
    r = Recipe()
    r.add("b", {"kind": "box", "size": [0.1, 0.06, 0.04], "transform": {"rotate": [20, 30, 10]}})
    lo, hi = r.bounds()
    vs, fs = contour(r.distance, r.gradient, lo, hi, 0.004, mode="sharp")
    vm, fm = contour(r.distance, r.gradient, lo, hi, 0.004, mode="smooth")
    assert abs(_mesh_volume(vs, fs) - 0.1 * 0.06 * 0.04) < 1e-8
    assert np.abs(r.distance(vs)).max() < 1e-4  # vertices on the true surface, corners included
    assert np.abs(r.distance(vm)).max() > 1e-3  # surface nets cut the corners off


def test_booleans_never_break_and_owner_finds_the_cutter():
    r = Recipe()
    r.add("plate", {"kind": "box", "size": [0.2, 0.2, 0.02]})
    r.add("hole", {"kind": "cylinder", "radius": 0.03, "height": 0.1})
    r.add("cut", {"kind": "subtract", "children": ["plate", "hole"], "blend": "chamfer", "radius": 0.003})
    d, owner = r.evaluate(np.array([[0.03, 0.0, 0.0], [0.09, 0.0, 0.0]]))
    assert d[0] >= 0 and d[1] < 0
    ids = r.shape_ids()
    assert ids[owner[0]] == "hole" and ids[owner[1]] == "plate"


def test_recipe_rejects_bad_nodes_and_undo_restores():
    r = Recipe()
    with pytest.raises(RecipeError):
        r.add("x", {"kind": "teapot"})
    with pytest.raises(RecipeError):
        r.add("u", {"kind": "union", "children": ["missing"]})
    r.add("a", {"kind": "sphere", "radius": 0.1})
    r.set("a", {"radius": 0.2})
    assert r.nodes["a"]["radius"] == 0.2
    r.undo()
    assert r.nodes["a"]["radius"] == 0.1


def test_cage_with_flipped_face_still_gives_a_clean_solid():
    c = Cage.cube((0.1, 0.1, 0.1))
    c.faces[3] = c.faces[3][::-1]  # a flipped face, as a modeler might leave it
    c = c.extrude([1], 0.05).crease_faces([1])
    sub = c.subdivide(2)
    assert not sub.open_edges()
    f = MeshField(*sub.triangles())
    assert f(np.array([[0.0, 0.0, 0.02]]))[0] < 0  # inside
    assert f(np.array([[0.0, 0.0, 0.5]]))[0] > 0  # outside
    assert sub.signed_volume() > 0


def test_mirror_cage_welds_the_seam():
    half = Cage(
        np.array(
            [[0, -1, -1], [1, -1, -1], [1, 1, -1], [0, 1, -1], [0, -1, 1], [1, -1, 1], [1, 1, 1], [0, 1, 1]], float
        )
        * 0.05,
        [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [1, 2, 6, 5]],
    )  # an open half box (no face on the x=0 plane)
    whole = half.mirror(0)
    assert not whole.open_edges()


def test_crease_surfels_do_not_overhang_and_cover():
    r = Recipe()
    r.add("b", {"kind": "box", "size": [0.1, 0.06, 0.04], "transform": {"rotate": [20, 30, 10]}})
    sp = 0.002
    plain = quality(r, seed(r, sp, crease=False), sp, n_check=20_000)
    sharp = quality(r, seed(r, sp, crease=True), sp, n_check=20_000)
    px = 0.1 / 1080
    assert plain["overhang_p99_m"] > 5 * px
    assert sharp["overhang_p99_m"] < 1 * px
    assert sharp["hole_fraction"] < 0.005


def test_commands_build_check_render_pick_export(tmp_path):
    P = str(tmp_path / "m.splatmodel.json")
    run = commands.run
    run("model_new", path=P)
    run("model_cage_new", path=P, id="body", size=[0.1, 0.1, 0.1], levels=1)
    faces = run("model_cage_faces", path=P, id="body")["faces"]
    top = max(faces, key=lambda f: f["normal"][2])["face"]
    run("model_cage_edit", path=P, id="body", op="extrude", faces=[top], distance=0.04)
    run("model_add", path=P, id="hole", node={"kind": "cylinder", "radius": 0.01, "height": 0.3})
    run(
        "model_add",
        path=P,
        id="cut",
        node={"kind": "subtract", "children": ["body", "hole"], "blend": "round", "radius": 0.002},
    )
    chk = run("model_check", path=P)
    assert chk["ok"], chk
    img = run("model_render", path=P, out=str(tmp_path / "m.png"), size=64)
    assert (tmp_path / "m.png").exists() and img["seconds"] >= 0
    hit = run("model_pick", path=P, x=20, y=20, view="top", size=64)
    assert hit["hit"] and hit["shape"] in ("body", "hole")
    mesh = run("model_export_mesh", path=P, out=str(tmp_path / "m.obj"))
    assert mesh["triangles"] > 100
    spl = run("model_to_splats", path=P, out=str(tmp_path / "m.ply"), spacing=0.006)
    assert spl["surfels"] > 100 and (tmp_path / "m.ply").read_bytes().startswith(b"ply")
    run("model_undo", path=P)
    assert run("model_info", path=P)["root"] == "body"


def test_render_and_pick_do_not_tunnel_through_chamfered_blends(tmp_path):
    # found by the blind agent test: round and chamfer blends overestimate distance by up to sqrt 2
    P = str(tmp_path / "b.splatmodel.json")
    run = commands.run
    run("model_new", path=P)
    run("model_add", path=P, id="tall", node={"kind": "box", "size": [0.2, 0.03, 0.05]})
    run("model_add", path=P, id="slab", node={"kind": "box", "size": [0.3, 0.1, 0.006]})
    node = {"kind": "intersect", "children": ["tall", "slab"], "blend": "chamfer", "radius": 0.0008}
    run("model_add", path=P, id="i", node=node, make_root=True)
    assert run("model_pick", path=P, x=64, y=64, view="top", size=128)["hit"]


def test_bad_parameters_are_rejected_before_saving(tmp_path):
    P = str(tmp_path / "b.splatmodel.json")
    run = commands.run
    run("model_new", path=P)
    run("model_add", path=P, id="t", node={"kind": "box", "size": [0.01, 0.01, 0.01]})
    with pytest.raises(RecipeError, match="axis"):
        run("model_add", path=P, id="r", node={"kind": "radial", "child": "t", "count": 8, "axis": "z"})
    with pytest.raises(RecipeError, match="radius"):
        run("model_add", path=P, id="s", node={"kind": "sphere", "radius": "big"})
    info = run("model_info", path=P)
    assert [n["id"] for n in info["nodes"]] == ["t"] and "node_reference" in info


def test_transform_on_an_operation_moves_its_result():
    r = Recipe()
    r.add("a", {"kind": "sphere", "radius": 0.1})
    r.add("b", {"kind": "box", "size": [0.1, 0.1, 0.1], "transform": {"translate": [0.1, 0, 0]}})
    r.add("u", {"kind": "union", "children": ["a", "b"], "transform": {"translate": [1.0, 0, 0]}})
    assert r.distance(np.array([[1.0, 0, 0]]))[0] < 0
    assert r.distance(np.array([[0.0, 0, 0]]))[0] > 0
    lo, hi = r.bounds()
    assert lo[0] > 0.8 and hi[0] < 1.25


def test_check_flags_walls_thinner_than_the_export_voxel(tmp_path):
    from splatchar.model.commands import model_check
    from splatchar.model.contour import contour

    r = Recipe()
    r.add("s", {"kind": "sphere", "radius": 0.1})
    r.add("sh", {"kind": "shell", "child": "s", "thickness": 0.001}, make_root=True)
    p = r.save(tmp_path / "thin.splatmodel.json")
    c = model_check(str(p))
    assert not c["ok"] and "under_resolved" in [i["code"] for i in c["issues"]]
    with pytest.raises(ValueError, match="coarser voxel"):
        contour(r.distance, r.gradient, *r.bounds(), voxel=1e-4)


def test_cutter_culling_keeps_the_surface_exact():
    r = Recipe()
    r.add("plate", {"kind": "box", "size": [0.3, 0.3, 0.02]})
    kids = ["plate"]
    for i in range(36):
        x, y = -0.125 + 0.05 * (i % 6), -0.125 + 0.05 * (i // 6)
        node = {"kind": "cylinder", "radius": 0.012, "height": 0.05, "transform": {"translate": [x, y, 0]}}
        r.add(f"h{i}", node, make_root=False)
        kids.append(f"h{i}")
    r.add("cut", {"kind": "subtract", "children": kids, "blend": "round", "radius": 0.002}, make_root=True)
    p = np.random.default_rng(3).uniform(-0.16, 0.16, (4000, 3)) * [1, 1, 0.15]
    fast, owner = r.evaluate(p)  # culled
    slow = np.concatenate([r.evaluate(p[i : i + 100])[0] for i in range(0, len(p), 100)])  # brute force
    assert np.array_equal(np.sign(fast), np.sign(slow))
    exact = slow >= -0.004  # culling margin is 2 * radius
    assert exact.mean() > 0.5 and np.allclose(fast[exact], slow[exact], atol=1e-12)
    assert np.all(fast >= slow - 1e-12)  # elsewhere only underestimates depth


def test_gpu_field_matches_cpu_field():
    from splatchar.model.gpu import GpuField
    from splatchar.model.view import render

    r = Recipe()
    r.add("plate", {"kind": "box", "size": [0.3, 0.2, 0.02], "round": 0.002})
    hole = {
        "kind": "cylinder",
        "radius": 0.03,
        "height": 0.05,
        "transform": {"translate": [0.08, 0.03, 0], "rotate": [10, 0, 20]},
    }
    r.add("hole", hole)
    r.add("t", {"kind": "torus", "major": 0.05, "minor": 0.01, "transform": {"translate": [-0.05, 0, 0.01]}})
    r.add("cap", {"kind": "capsule", "a": [-0.1, -0.08, 0], "b": [0.1, -0.08, 0.02], "radius": 0.01})
    r.add(
        "cone",
        {
            "kind": "cone",
            "radius1": 0.02,
            "radius2": 0.005,
            "height": 0.04,
            "transform": {"translate": [0.1, -0.05, 0.02]},
        },
    )
    r.add("u", {"kind": "union", "children": ["plate", "t", "cap"], "blend": "round", "radius": 0.004})
    cut = {"kind": "subtract", "children": ["u", "hole", "cone"], "blend": "chamfer", "radius": 0.003}
    r.add("c", {**cut, "transform": {"rotate": [0, 0, 15], "scale": 1.3}}, make_root=True)
    r.add("m", {"kind": "mirror", "child": "c", "axis": 0}, make_root=True)
    r.add("sh", {"kind": "shell", "child": "m", "thickness": 0.002}, make_root=True)
    r.add("ar", {"kind": "radial", "child": "sh", "count": 3, "axis": 2}, make_root=True)
    p = np.random.default_rng(0).uniform(-0.3, 0.3, (3000, 3)) * [1, 1, 0.3]
    cpu = np.concatenate([r.distance(p[i : i + 200]) for i in range(0, len(p), 200)])  # no culling
    g = GpuField(r, "cpu")
    assert np.abs(g.distance(p) - cpu).max() < 1e-6
    a = render(r, None, "top", 48)
    b = render(r, None, "top", 48, gpu=True)
    assert np.mean(np.abs(a - b) > 0.05) < 0.01  # same picture up to float32 edge pixels


def _top_px(r, x, y, size=256):
    from splatchar.model import view

    lo, hi = r.bounds()
    fwd, up, right, c, rad, ext = view.camera("top", lo, hi, size)
    v = np.array([x, y, 0.0]) - c
    return (v @ right / ext + 1) / 2 * size - 0.5, (-(v @ up) / ext + 1) / 2 * size - 0.5


def test_gestures_pull_bevel_cut_and_undo():
    from splatchar.model import gesture

    r = Recipe()
    r.add("plate", {"kind": "box", "size": [0.3, 0.2, 0.02]})
    r.add("pocket", {"kind": "box", "size": [0.06, 0.06, 0.02], "transform": {"translate": [-0.06, 0, 0.01]}})
    r.add("hole", {"kind": "cylinder", "radius": 0.03, "height": 0.05, "transform": {"translate": [0.08, 0.03, 0]}})
    r.add("cut", {"kind": "subtract", "children": ["plate", "pocket", "hole"]}, make_root=True)
    # pull the top face up 5 mm: the plate grows upward only
    out = gesture.pull(r, *_top_px(r, 0.0, -0.07), 0.005, view="top", size=256)
    assert out["shape"] == "plate" and r.nodes["plate"]["size"][2] == pytest.approx(0.025)
    assert r.distance(np.array([[0.0, -0.07, -0.0099]]))[0] < 0  # bottom stayed
    # pull the pocket floor up 4 mm: the cutter shrinks, the pocket gets shallower
    out = gesture.pull(r, *_top_px(r, -0.06, 0.0), 0.004, view="top", size=256)
    assert out["shape"] == "pocket" and out["cutter"]
    assert r.distance(np.array([[-0.06, 0.0, 0.0015]]))[0] < 0  # floor now at +2 mm
    # chamfer the hole's rim (a circle): an edge node that follows the plate's top and the hole's wall
    out = gesture.bevel(r, *_top_px(r, 0.11, 0.03), 0.003, "chamfer", view="top", size=256)
    assert out["edge"] == "rim" and out["follows_edits"] and out["convex"]
    rim = out["node"]
    assert r.distance(np.array([[0.11 + 0.0005, 0.03, 0.0145]]))[0] > 0  # rim corner removed
    assert r.distance(np.array([[0.11 + 0.004, 0.03, 0.0145]]))[0] < 0  # just past the chamfer: solid
    # round one straight outer edge: that edge only
    out = gesture.bevel(r, *_top_px(r, 0.15, -0.05), 0.004, "round", view="top", size=256)
    assert out["edge"] == "single" and out["length_m"] == pytest.approx(0.2, abs=0.002)
    assert r.distance(np.array([[0.1495, -0.05, 0.0145]]))[0] > 0  # this edge rounded
    assert r.distance(np.array([[-0.1495, -0.05, 0.0145]]))[0] < 0  # the opposite edge is still sharp
    # cut a slot along a stroke
    before = len(r.history)
    out = gesture.cut(r, [_top_px(r, -0.12, -0.08), _top_px(r, 0.0, -0.08)], 0.01, 0.004, view="top", size=256)
    assert len(r.history) == before + 1  # one undo step
    assert r.distance(np.array([[-0.06, -0.08, 0.014]]))[0] > 0  # inside the slot
    assert r.distance(np.array([[-0.06, -0.08, 0.009]]))[0] < 0  # below its floor
    r.undo()
    assert r.distance(np.array([[-0.06, -0.08, 0.014]]))[0] < 0
    # gestures write ordinary nodes: the bevel stays editable
    r.set(rim, {"radius": 0.006})
    assert r.distance(np.array([[0.11 + 0.002, 0.03, 0.0135]]))[0] > 0


def test_bevel_refuses_smooth_surface():
    from splatchar.model import gesture
    from splatchar.model.recipe import RecipeError

    r = Recipe()
    r.add("ball", {"kind": "sphere", "radius": 0.1})
    with pytest.raises(RecipeError, match="no sharp edge"):
        gesture.bevel(r, 128, 128, 0.01, view="top", size=256)


def test_bevel_and_fillet_follow_later_pulls():
    from splatchar.model import gesture

    r = Recipe()
    r.add("base", {"kind": "box", "size": [0.12, 0.08, 0.012]})
    r.add("wall", {"kind": "box", "size": [0.012, 0.08, 0.06], "transform": {"translate": [-0.054, 0, 0.03]}})
    r.add("bracket", {"kind": "union", "children": ["base", "wall"]}, make_root=True)
    frame = [list(r.bounds()[0]), list(r.bounds()[1])]
    kw = {"view": "three_quarter", "size": 512, "frame": frame}
    out = gesture.bevel(r, 137, 277, 0.006, "round", **kw)  # inside corner between base and wall
    assert out["follows_edits"] and not out["convex"]
    out = gesture.bevel(r, 137, 121, 0.004, "round", **kw)  # wall's top outer edge
    assert out["follows_edits"] and out["convex"]
    gesture.pull(r, 137, 220, 0.004, **kw)  # thicken the wall by 4 mm towards +x
    # the fillet moved with the wall face: material in the new corner, none left at the old one
    assert r.distance(np.array([[-0.0435, 0.0, 0.0075]]))[0] < 0
    assert r.distance(np.array([[-0.0445, 0.0, 0.0595]]))[0] > 0  # new top edge rounded
    assert r.distance(np.array([[-0.0482, 0.0, 0.0595]]))[0] < 0  # old edge position is solid, no void


def test_rim_bevel_and_fillet_follow_later_edits():
    from splatchar.model import gesture
    from splatchar.model.gpu import GpuField
    from splatchar.model.view import pick_pixel

    r = Recipe()
    r.add("plate", {"kind": "box", "size": [0.2, 0.2, 0.02]})
    r.add("post", {"kind": "cylinder", "radius": 0.03, "height": 0.08, "transform": {"translate": [0, 0, 0.04]}})
    r.add("u", {"kind": "union", "children": ["plate", "post"]}, make_root=True)
    out = gesture.bevel(r, *_top_px(r, 0.03, 0.0), 0.005, "round", view="top", size=256)  # post's top rim
    assert out["edge"] == "rim" and out["convex"]
    frame = [list(r.bounds()[0]), list(r.bounds()[1])]
    best = None  # the pixel nearest the post's foot, where it meets the plate
    for y in range(240, 340, 2):
        for x in range(260, 360, 2):
            h = pick_pixel(r, x, y, view="three_quarter", size=512, frame=frame)
            if h["hit"]:
                q = np.asarray(h["point"])
                miss = abs(np.hypot(q[0], q[1]) - 0.03) + abs(q[2] - 0.01)
                if best is None or miss < best[0]:
                    best = (miss, x, y)
    out = gesture.bevel(r, best[1], best[2], 0.006, "round", view="three_quarter", size=512, frame=frame)
    assert out["edge"] == "rim" and not out["convex"]
    assert r.distance(np.array([[0.0315, 0.0, 0.0115], [0.0, -0.0315, 0.0115]])).max() < 0  # fillet all round
    # make the post taller and fatter: the rounded rim and the fillet go with it
    r.nodes["post"].update(radius=0.04, height=0.12)
    r.nodes["post"]["transform"]["translate"] = [0, 0, 0.06]
    r._cache.clear()
    d = r.distance(np.array([[0.0395, 0, 0.1195], [0.0395, 0, 0.0795], [0.0415, 0, 0.0115], [0.0315, 0, 0.0115]]))
    assert d[0] > 0 and d[1] < 0  # new rim rounded, old rim height is plain wall
    assert d[2] < 0  # fillet at the new foot
    assert abs(d[3]) > 1e-3  # nothing left floating at the old one
    p = np.random.default_rng(1).uniform(r.bounds()[0], r.bounds()[1], (2000, 3))
    cpu = np.concatenate([r.distance(p[i : i + 200]) for i in range(0, len(p), 200)])
    assert np.abs(GpuField(r, "cpu").distance(p) - cpu).max() < 1e-6  # edges run on the GPU too


def test_mcp_tool_errors_reach_the_agent():
    from splatchar.mcp_server import _reporting

    def boom(path: str) -> dict:
        raise ValueError("nothing under that pixel")

    from mcp.server.mcpserver.exceptions import ToolError

    with pytest.raises(ToolError, match="nothing under that pixel"):
        _reporting(boom)("x")


def _closed_and_oriented(f: np.ndarray) -> bool:
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    directed = np.unique(e, axis=0)
    undirected, counts = np.unique(np.sort(e, 1), axis=0, return_counts=True)
    return len(directed) == len(e) and bool(np.all(counts == 2))


def _volume(v: np.ndarray, f: np.ndarray) -> float:
    p = v[f]
    return float(np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() / 6.0)


def test_gpu_dual_contouring_matches_cpu():
    from splatchar.model.contour import contour
    from splatchar.model.gpu import GpuField, contour_gpu

    r = Recipe()
    r.add("plate", {"kind": "box", "size": [0.3, 0.2, 0.02]})
    r.add("hole", {"kind": "cylinder", "radius": 0.03, "height": 0.05, "transform": {"translate": [0.08, 0.03, 0]}})
    r.add(
        "cut", {"kind": "subtract", "children": ["plate", "hole"], "blend": "chamfer", "radius": 0.004}, make_root=True
    )
    lo, hi = r.bounds()
    v, f = contour_gpu(GpuField(r, "cpu"), lo, hi, 0.006)
    v2, f2 = contour(r.distance, r.gradient, lo, hi, 0.006)
    assert _closed_and_oriented(f)
    assert len(f) == len(f2)
    assert _volume(v, f) == pytest.approx(_volume(v2, f2), rel=1e-4)
    assert np.abs(r.distance(v)).max() < np.abs(r.distance(v2)).max() + 1e-5


def test_loopcut_splits_a_box_so_one_half_pulls_alone(tmp_path):
    from splatchar.model import gesture
    from splatchar.model.recipe import RecipeError

    r = Recipe()
    bar = {"kind": "box", "size": [0.2, 0.04, 0.02], "transform": {"translate": [0.01, 0, 0], "rotate": [0, 0, 90]}}
    r.add("bar", bar, make_root=True)  # rotated: the bar runs along y
    frame = [list(r.bounds()[0]), list(r.bounds()[1])]
    kw = {"view": "top", "size": 256, "frame": frame}
    with pytest.raises(RecipeError, match="across the face"):
        gesture.loopcut(r, [_top_px(r, 0.0, 0.05)] * 2, **kw)
    before = r.distance(np.random.default_rng(0).uniform(-0.12, 0.12, (500, 3)))
    out = gesture.loopcut(r, [_top_px(r, 0.0, 0.05), _top_px(r, 0.02, 0.05)], **kw)  # stroke across the bar
    assert out["at_fraction"] == pytest.approx(0.75, abs=0.02) and len(out["parts"]) == 2
    after = r.distance(np.random.default_rng(0).uniform(-0.12, 0.12, (500, 3)))
    assert np.allclose(np.sign(before), np.sign(after))  # same solid, now in two pieces
    gesture.pull(r, *_top_px(r, 0.01, 0.08), 0.01, **kw)  # raise the far end's top only
    d = r.distance(np.array([[0.01, 0.08, 0.015], [0.01, 0.0, 0.015], [0.01, 0.08, -0.0095]]))
    assert d[0] < 0 and d[1] > 0 and d[2] < 0  # a step, the bottom untouched
    r.undo()
    r.undo()
    assert r.nodes["bar"]["kind"] == "box"
    gesture.loopcut(r, [_top_px(r, 0.0, 0.05), _top_px(r, 0.02, 0.05)], fraction=0.5, **kw)
    assert r.nodes["bar_a1"]["size"][0] == pytest.approx(0.1)

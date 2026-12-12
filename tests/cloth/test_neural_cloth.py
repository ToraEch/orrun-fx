# SPDX-License-Identifier: GPL-3.0-or-later
"""Orrun Drape (cloth/neural): graph, body points, features, numpy network, training, data samples."""

import json

import numpy as np
import pytest

from orrunfx.cloth.neural import data as D
from orrunfx.cloth.neural.features import EDGE_DIM, NODE_DIM, edge_features, node_features
from orrunfx.cloth.neural.graph import BEND, MESH, SEAM, BodyCloud, ClothGraph
from orrunfx.cloth.neural.model import Config, DrapeModel, cleanup, find_weights
from orrunfx.cloth.outfit import Outfit, dress
from orrunfx.scene.scene import AnimatedBox, Keyframe, Scene

SKIRT = {"name": "t", "pieces": [{"kind": "skirt", "length": "knee", "material": "cotton"}], "resolution": 0.07}


def _dressed(spec=SKIRT):
    s = Scene()
    dress(s, Outfit.from_dict(spec))
    g, x0 = ClothGraph.from_garment(s.garments[0])
    return s, g, x0, BodyCloud.from_boxes(s.animated_boxes)


def _synthetic(steps: int = 3) -> D.Sample:
    """A stand-in 'simulation': the layout eased into its cleaned-up (sewn, outside the body) shape."""
    _, g, x0, body = _dressed()
    goal = cleanup(g, body, x0 + [0.0, 0.0, -0.02], iterations=40)
    snaps = np.stack([x0 + (goal - x0) * (k / steps) for k in range(1, steps + 1)])
    return D.Sample(g, x0, snaps, np.arange(1, steps + 1) * 0.1, body, SKIRT, {"ok": True})


# -- graph ----------------------------------------------------------------------------------------
def test_graph_edges_come_in_both_directions_with_flat_rest_lengths():
    _, g, _, _ = _dressed()
    pairs = {tuple(e) for e in g.edges}
    assert all((b, a) in pairs for a, b in pairs)
    kinds = np.bincount(g.kind, minlength=3)
    assert kinds[MESH] > 0 and kinds[BEND] > 0 and kinds[SEAM] == 2 * len(np.unique(np.sort(g.seams, 1), axis=0))
    mesh = g.kind == MESH
    flat = np.linalg.norm(g.rest[g.edges[mesh, 0]] - g.rest[g.edges[mesh, 1]], axis=1)
    assert np.allclose(g.rest_len[mesh], flat) and (g.rest_len[g.kind == SEAM] == 0).all()
    assert g.seam_flag.sum() > 0 and g.border_flag.sum() >= g.seam_flag.sum() - 1


def test_bend_edges_join_the_far_corners_of_neighbouring_triangles():
    g = ClothGraph(np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]]), [[0, 1, 2], [0, 2, 3]], np.zeros((0, 2)), np.zeros((4, 4)))
    bend = {tuple(e) for e, k in zip(g.edges, g.kind, strict=True) if k == BEND}
    assert bend == {(1, 3), (3, 1)}
    assert g.border_flag.tolist() == [1, 1, 1, 1]


def test_concat_offsets_vertices_and_seams():
    _, g, _, _ = _dressed()
    both, offs = ClothGraph.concat([g, g])
    assert both.n == 2 * g.n and offs.tolist() == [0, g.n, 2 * g.n]
    assert (both.seams[len(g.seams) :] == g.seams + g.n).all()


# -- body -----------------------------------------------------------------------------------------
def test_box_body_points_face_outward_and_signed_distance_has_the_right_sign():
    box = AnimatedBox("b", (0.1, 0.2, 0.3), [Keyframe(0.0, (0.0, 0.0, 1.0), (0.0, 0.0, 30.0))])
    body = BodyCloud.from_boxes([box], spacing=0.02)
    centre = np.array([0.0, 0.0, 1.0])
    assert (np.einsum("ij,ij->i", body.points - centre, body.normals) > 0).all()
    _, _, sd = body.nearest(np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.5]]))
    assert sd[0] < 0 < sd[1]


def test_overlapping_boxes_keep_only_the_outer_skin():
    a = AnimatedBox("a", (0.2, 0.2, 0.2), [Keyframe(0.0, (0.0, 0.0, 0.0))])
    b = AnimatedBox("b", (0.2, 0.2, 0.2), [Keyframe(0.0, (0.2, 0.0, 0.0))])
    body = BodyCloud.from_boxes([a, b], spacing=0.05)
    inside_other = (np.abs(body.points[:, 0] - 0.1) < 0.099) & (np.abs(body.points[:, 1]) < 0.199) & (np.abs(body.points[:, 2]) < 0.199)
    assert not inside_other.any()


def test_mesh_body_normals_point_out_of_a_closed_mesh():
    from orrunfx.solvers.cloth_zozo import box_mesh

    v, f, _ = box_mesh((0.1, 0.1, 0.1))
    body = BodyCloud.from_mesh(v, f)
    assert (np.einsum("ij,ij->i", body.points, body.normals) > 0).all()


# -- features and the numpy network ----------------------------------------------------------------
def test_features_have_the_documented_shape_and_ignore_where_the_garment_stands():
    _, g, x0, body = _dressed()
    nf, ef = node_features(g, body, x0, None, 0.5), edge_features(g, x0)
    assert nf.shape == (g.n, NODE_DIM) and ef.shape == (len(g.edges), EDGE_DIM)
    assert np.isfinite(nf).all() and np.isfinite(ef).all()
    moved = BodyCloud(body.points + [1.0, 2.0, 0.0], body.normals)
    assert np.allclose(node_features(g, moved, x0 + [1.0, 2.0, 0.0], None, 0.5), nf, atol=1e-5)
    assert np.allclose(edge_features(g, x0 + [1.0, 2.0, 0.0]), ef, atol=1e-5)


def _random_model(cfg: Config, seed: int = 0) -> DrapeModel:
    rng = np.random.default_rng(seed)
    w = {"node_mean": np.zeros(NODE_DIM), "node_std": np.ones(NODE_DIM), "edge_mean": np.zeros(EDGE_DIM),
         "edge_std": np.ones(EDGE_DIM), "out_mean": np.zeros(3), "out_std": np.full(3, 1e-3)}  # fmt: skip
    for name, n_in, n_out, ln in cfg.mlp_names():
        dims = [n_in] + [cfg.hidden] * cfg.layers + [n_out]
        for i, (a, b) in enumerate(zip(dims[:-1], dims[1:], strict=True)):
            w[f"{name}.{i}.w"] = rng.normal(0, 1 / np.sqrt(a), (a, b))
            w[f"{name}.{i}.b"] = np.zeros(b)
        if ln:
            w[f"{name}.ln.g"], w[f"{name}.ln.b"] = np.ones(n_out), np.zeros(n_out)
    return DrapeModel(cfg, w, {"note": "random"})


def test_weights_file_round_trips_and_refuses_other_files(tmp_path):
    m = _random_model(Config(latent=8, hidden=8, passes=2, steps=3))
    path = tmp_path / "drape.npz"
    m.save(path)
    back = DrapeModel.load(path)
    assert back.config == m.config and back.meta == {"note": "random"}
    _, g, x0, body = _dressed()
    assert np.allclose(back.drape(g, body, x0, clean=False), m.drape(g, body, x0, clean=False))
    np.savez(tmp_path / "other.npz", a=np.zeros(3))
    with pytest.raises((ValueError, KeyError)):
        DrapeModel.load(tmp_path / "other.npz")
    with pytest.raises(ValueError, match="lacks"):
        DrapeModel(m.config, {"node_mean": np.zeros(NODE_DIM)})


def test_drape_returns_every_step_and_stays_finite():
    m = _random_model(Config(latent=8, hidden=8, passes=2, steps=3))
    _, g, x0, body = _dressed()
    x, traj = m.drape(g, body, x0, trajectory=True)
    assert len(traj) == 3 and x.shape == x0.shape and np.isfinite(x).all()


def test_cleanup_closes_seams_keeps_cloth_outside_and_limits_stretch():
    _, g, x0, body = _dressed()
    x = cleanup(g, body, x0, iterations=60)
    gap0 = np.linalg.norm(x0[g.seams[:, 0]] - x0[g.seams[:, 1]], axis=1).max()
    gap = np.linalg.norm(x[g.seams[:, 0]] - x[g.seams[:, 1]], axis=1).max()
    assert gap < 0.25 * gap0
    _, _, sd = body.nearest(x)
    assert sd.min() > 0.0
    # a garment already in place is barely touched
    again = cleanup(g, body, x, iterations=20)
    assert np.abs(again - x).max() < 0.25 * np.abs(x - x0).max()


def test_no_shipped_weights_unless_pointed_at(tmp_path, monkeypatch):
    monkeypatch.setenv("ORRUNFX_DRAPE_WEIGHTS", str(tmp_path / "missing.npz"))
    assert find_weights() in (None,) or find_weights().endswith("drape.npz")
    _random_model(Config(latent=8, hidden=8, passes=1)).save(tmp_path / "mine.npz")
    monkeypatch.setenv("ORRUNFX_DRAPE_WEIGHTS", str(tmp_path / "mine.npz"))
    assert find_weights() == str(tmp_path / "mine.npz")


# -- data -----------------------------------------------------------------------------------------
def test_random_outfits_are_valid_varied_and_repeatable():
    specs = [D.random_outfit(i) for i in range(120)]
    for s in specs:
        Outfit.from_dict(s)
    assert D.random_outfit(7) == D.random_outfit(7)
    assert {s["pieces"][0]["kind"] for s in specs} == set(D.KINDS)
    assert len({s["pieces"][0]["material"] for s in specs}) >= 6


def test_sample_files_round_trip_and_bad_samples_are_left_out(tmp_path):
    s = _synthetic()
    s.save(D.sample_path(str(tmp_path), 0))
    s.info = {"ok": False}
    s.save(D.sample_path(str(tmp_path), 1))
    assert [p.endswith("sample_000000.npz") for p in D.list_samples(str(tmp_path))] == [True]
    back = D.Sample.load(D.sample_path(str(tmp_path), 0))
    assert back.frames.shape == (4, s.graph.n, 3) and back.spec == SKIRT
    assert np.allclose(back.snapshots, s.snapshots, atol=1e-6) and (back.graph.edges == s.graph.edges).all()
    assert not list(tmp_path.glob("*.part.npz"))


# -- training (needs PyTorch: pip install -e .[train]) ------------------------------------------------
def test_torch_network_and_numpy_export_agree():
    pytest.importorskip("torch")
    import torch

    from orrunfx.cloth.neural.train import build_torch, export, statistics

    s = _synthetic()
    cfg = Config(latent=16, hidden=16, passes=3, steps=3)
    net = build_torch(cfg, statistics([s], 3, np.random.default_rng(0), count=4))
    m = export(net)
    nf, ef = node_features(s.graph, s.body, s.layout, None, 0.0), edge_features(s.graph, s.layout)
    e = torch.as_tensor(s.graph.edges)
    with torch.no_grad():
        t = net(torch.as_tensor(nf), torch.as_tensor(ef), e[:, 0], e[:, 1]).numpy() * m.w["out_std"] + m.w["out_mean"]
    assert np.allclose(m.forward(nf, ef, s.graph.edges[:, 0], s.graph.edges[:, 1]), t, atol=1e-4)


def test_training_learns_a_drape_and_writes_weights(tmp_path):
    pytest.importorskip("torch")
    from orrunfx.cloth.neural.train import TrainOptions, train

    folder = tmp_path / "data"
    folder.mkdir()
    s = _synthetic()
    for i in range(4):
        s.save(D.sample_path(str(folder), i))
    out = tmp_path / "drape.npz"
    lines = []
    meta = train(str(folder), str(out), Config(latent=24, hidden=24, passes=3),
                 TrainOptions(iterations=150, lr=3e-3, batch_vertices=1, noise=0.0, val_fraction=0.25, log_every=50,
                              checkpoint_every=100, device="cpu"), log=lines.append)  # fmt: skip
    hist = meta["history"]
    assert hist[-1]["loss"] < 0.5 * hist[0]["loss"], hist
    m = DrapeModel.load(out)
    assert m.config.steps == 3 and m.meta["trained_on"] == 3 and m.size_bytes < 1e6
    assert m.meta["validation"]["samples"] == 1
    x = m.drape(s.graph, s.body, s.layout, clean=False)
    start = np.linalg.norm(s.layout - s.snapshots[-1], axis=1).mean()
    assert np.linalg.norm(x - s.snapshots[-1], axis=1).mean() < 0.6 * start
    assert (tmp_path / "drape.npz.ckpt").exists()
    # a second run with the same arguments resumes from the checkpoint instead of starting over
    train(str(folder), str(out), Config(latent=24, hidden=24, passes=3),
          TrainOptions(iterations=150, batch_vertices=1, noise=0.0, val_fraction=0.25, log_every=50, device="cpu"),
          log=lines.append)  # fmt: skip
    assert any("resuming from iteration 100" in str(x) for x in lines)


def test_cli_info_reports_the_weights(tmp_path, capsys):
    from orrunfx.cloth.neural.cli import main

    _random_model(Config(latent=8, hidden=8, passes=1)).save(tmp_path / "w.npz")
    assert main(["info", str(tmp_path / "w.npz")]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["config"]["passes"] == 1 and out["note"] == "random"


# -- real simulations ------------------------------------------------------------------------------
@pytest.mark.slow
def test_a_vbd_simulation_becomes_a_sample():
    spec = {**SKIRT, "resolution": 0.08}
    s = D.simulate(spec, backend="vbd", seconds=0.25, steps=2)
    assert s.snapshots.shape == (2, s.graph.n, 3) and np.isfinite(s.snapshots).all()
    assert s.info["start_offset"] < 1e-6  # the solver starts from the same layout the network is given
    assert s.times.tolist() == pytest.approx([3 / 24, 6 / 24])


@pytest.mark.slow
def test_garments_sharing_one_simulation_are_stored_as_if_alone(tmp_path):
    other = {**SKIRT, "resolution": 0.08, "pieces": [{"kind": "cape", "length": "knee"}]}
    one = D.simulate({**SKIRT, "resolution": 0.08}, backend="vbd", seconds=0.25, steps=2)
    two = D.simulate_batch([{**SKIRT, "resolution": 0.08}, other], backend="vbd", seconds=0.25, steps=2)
    assert [s.info["batch"] for s in two] == [2, 2] and two[1].spec["pieces"][0]["kind"] == "cape"
    # the second mannequin stood 2.5 m along x, but its sample is stored at the origin like the first
    assert abs(two[1].layout[:, 0].mean()) < 0.3 and abs(two[1].body.points[:, 0].mean()) < 0.3
    assert np.allclose(two[0].layout, one.layout) and np.allclose(two[0].snapshots, one.snapshots, atol=2e-3)


def test_a_simulation_past_its_time_limit_is_dropped_and_logged(tmp_path, monkeypatch):
    calls = []

    def slow(specs, *a, **k):
        calls.append(len(specs))
        raise TimeoutError("stopped after 601 s")

    monkeypatch.setattr(D, "simulate_batch", slow)
    lines = []
    rep = D.generate(str(tmp_path), 0, 3, backend="vbd", batch=3, log=lines.append)
    assert calls == [3, 1, 1, 1]  # the batch, then each garment alone
    assert rep["made"] == 0 and [f["index"] for f in rep["failed"]] == [0, 1, 2]
    assert "retrying one at a time" in lines[0]


@pytest.mark.zozo
def test_a_zozo_simulation_becomes_a_sample(tmp_path):
    from orrunfx.solvers import cloth_zozo as Z

    if not Z.available()[0]:
        pytest.skip("ZOZO contact solver not installed (set ORRUNFX_ZOZO_ROOT)")
    rep = D.generate(str(tmp_path), 0, 2, seed=0, backend="zozo", seconds=1.0, steps=4, batch=2)
    assert rep["made"] == 2, rep
    s = D.Sample.load(D.sample_path(str(tmp_path), 0))
    assert np.isfinite(s.snapshots).all() and s.info["start_offset"] < 1e-4
    assert D.generate(str(tmp_path), 0, 2, seed=0, backend="zozo")["skipped"] == 2

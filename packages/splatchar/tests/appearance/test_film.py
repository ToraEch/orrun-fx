# SPDX-License-Identifier: GPL-3.0-or-later
"""The film renderer on CPU: G-buffers from the numpy surfel rasterizer (and from a stand-in
for gsplat built on it), shadows, subsurface scattering, pores, the skin colour cleanup and
the image metrics. Needs torch (CPU is enough)."""

import sys
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from splatchar.appearance import film as FM  # noqa: E402
from splatchar.appearance import image_metrics as IM  # noqa: E402
from splatchar.appearance import lighting as LT  # noqa: E402
from splatchar.appearance.camera import Camera, look_at  # noqa: E402


def fake_rasterization_2dgs(
    means, quats, scales, opacities, colors, viewmats, Ks, width, height, backgrounds=None, render_mode="RGB", **kw
):
    """gsplat.rasterization_2dgs's outputs from the numpy EWA rasterizer (expected depth stands
    in for median depth). Enough to run the code that calls gsplat on a CPU."""
    from splatchar.appearance.raster import rasterize_surfels
    from splatchar.splats import quat_to_matrix

    n = lambda t: t.detach().cpu().double().numpy()  # noqa: E731
    cam = Camera(n(Ks[0]), n(viewmats[0]), width, height)
    r = rasterize_surfels(cam, n(means), quat_to_matrix(n(quats)), n(scales), n(opacities))
    a = r.alpha()
    img = r.apply(n(colors[0])).reshape(height, width, -1)
    if backgrounds is not None:
        img = img + (1 - a)[..., None] * n(backgrounds[0])
    z = cam.to_camera(n(means))[:, 2]
    d = r.apply(z).reshape(height, width) / np.maximum(a, 1e-6)
    if render_mode == "ED":
        img = d[..., None]
    elif render_mode == "RGB+ED":
        img = np.concatenate([img, d[..., None]], -1)
    t = lambda x: torch.as_tensor(x, dtype=torch.float32)  # noqa: E731
    z3 = torch.zeros(1, height, width, 3)
    return t(img)[None], t(a)[None, ..., None], z3, z3, t(a)[None, ..., None] * 0, t(d)[None, ..., None], {}


@pytest.fixture()
def fake_gsplat(monkeypatch):
    mod = types.ModuleType("gsplat")
    mod.rasterization_2dgs = fake_rasterization_2dgs
    monkeypatch.setitem(sys.modules, "gsplat", mod)
    return mod


@pytest.fixture(scope="module")
def arm():
    from splatchar.appearance.render import splat_view
    from splatchar.appearance.stretch import densify
    from splatchar.splats import rest_world
    from splatchar.stub import stub_arm

    ch = stub_arm(rings=41, segments=24)
    s, _ = densify(ch.splats, np.full(len(ch.splats), 2))
    P = ch.body.points
    pos, _, _ = rest_world(P, s)
    sv = splat_view(P, None, s)
    alb = np.tile([0.55, 0.36, 0.28], (len(s), 1))
    feat = FM.splat_features(sv, alb, np.full(len(s), 0.5), np.full(len(s), FM.SKIN_F0), pos, np.ones(len(s)))
    mid = P.mean(0)
    cam = look_at(mid + [0.0, -0.25, 0.05], mid, 96, 72, 30.0)
    c = P.mean(0)
    r = float(np.linalg.norm(P - c, axis=1).max())
    return ch, s, sv, feat, cam, c, r


def small(**kw) -> FM.FilmSettings:
    base = dict(ssaa=1, shadow_res=192, env_dirs=6, env_res=64, sss_taps=9)
    base.update(kw)
    return FM.FilmSettings(**base)


def test_film_render_is_opaque_and_lit(arm):
    _, _, sv, feat, cam, c, r = arm
    st = small()
    lt = LT.light_stage([-0.5, -0.6, 0.6], 3.0, 0.05)
    sh = FM.make_shadows(FM.depth_fn_numpy(sv), lt, c, r, st, "cpu")
    img, a, bufs = FM.render_film(cam, FM.numpy_gbuffer(sv, feat, st), lt, sh, st, device="cpu", keep_buffers=True)
    inside = a > 0.999
    assert inside.mean() > 0.3
    assert np.isfinite(img).all()
    # the old renderer's see-through: gaps between surfels showed the background; the film
    # composite is fully opaque wherever there is skin
    from splatchar.appearance.raster import rasterize_surfels

    old_a = rasterize_surfels(cam, sv.means, sv.rotations, sv.scales, sv.opacity).alpha()
    assert ((old_a > 0.5) & (old_a < 0.98)).sum() > ((a > 0.5) & (a < 0.98) & ~(old_a < 0.5)).sum()
    # skin colour: red over green over blue, and lit (not black)
    m = img[inside].mean(0)
    assert m[0] > m[1] > m[2] > 0.02
    # a convex arm under one light: little self-occlusion, sun mostly unshadowed on the lit side
    assert bufs["ao"][inside].mean() > 0.75


def test_sss_softens_and_keeps_energy(arm):
    _, _, sv, feat, cam, c, r = arm
    lt = LT.light_stage([-0.9, -0.1, 0.4], 3.0, 0.02)  # grazing light: a sharp terminator
    out = {}
    for name, st in {"sss": small(env_dirs=0), "none": small(env_dirs=0, sss=False)}.items():
        img, a, _ = FM.render_film(cam, FM.numpy_gbuffer(sv, feat, st), lt, None, st, device="cpu")
        out[name] = (img, a > 0.999)
    (a_img, m), (b_img, _) = out["sss"], out["none"]
    # same light in total (scattering moves it, does not create it)
    assert abs(a_img[m].sum() / b_img[m].sum() - 1) < 0.05
    # red scatters furthest: the red channel is smoothed more than blue relative to no-SSS
    gy = lambda x, ch: np.abs(np.diff(x[..., ch], axis=1))[m[:, 1:] & m[:, :-1]].mean()  # noqa: E731
    assert gy(a_img, 0) / gy(b_img, 0) < gy(a_img, 2) / gy(b_img, 2) + 1e-6


def test_skin_profile_weights_and_kernel():
    w = np.array([g[1] for g in FM.SKIN_GAUSSIANS])
    assert np.allclose(w.sum(0), 1.0, atol=0.002)
    var = np.array([g[0] for g in FM.SKIN_GAUSSIANS])
    # mean radius per channel: red scatters further than green, green than blue
    mean_r = (w * np.sqrt(var)[:, None]).sum(0)
    assert mean_r[0] > mean_r[1] > mean_r[2]


def test_shadow_lookup_occluder():
    """A plate above a floor: the floor under the plate is in shadow, the rest is lit."""
    from types import SimpleNamespace

    g = np.linspace(-0.2, 0.2, 61)
    X, Y = np.meshgrid(g, g)
    floor = np.c_[X.ravel(), Y.ravel(), np.zeros(X.size)]
    gp = np.linspace(-0.05, 0.05, 16)
    XP, YP = np.meshgrid(gp, gp)
    plate = np.c_[XP.ravel(), YP.ravel(), np.full(XP.size, 0.1)]
    pts = np.vstack([floor, plate])
    sig = 0.006
    sv = SimpleNamespace(
        means=pts,
        rotations=np.tile(np.eye(3), (len(pts), 1, 1)),
        scales=np.tile([sig, sig, 0], (len(pts), 1)),
        opacity=np.ones(len(pts)),
    )
    cam = FM.light_camera([0, 0, 1.0], [0, 0, 0.05], 0.3, 128)
    dm = FM.DepthMap(cam, FM.depth_fn_numpy(sv)(cam, "cpu"))
    P = torch.tensor([[0.0, 0.0, 0.0], [0.15, 0.15, 0.0]])
    N = torch.tensor([[0, 0, 1.0], [0, 0, 1.0]])
    L = N.clone()
    vis = FM.shadow_lookup(dm, P, N, L, softness_m=0.003)
    assert vis[0] < 0.2 and vis[1] > 0.8


def test_pores_change_normals_only_up_close():
    st = FM.FilmSettings()
    rest = torch.rand(4096, 3) * 0.01
    h = FM.skin_height(rest, st)
    assert h.min() < -0.5 * st.pore_depth_m and h.abs().max() < 3 * (st.pore_depth_m + st.wrinkle_depth_m)
    # deterministic: same rest position, same height (rides with the skin)
    assert torch.equal(h, FM.skin_height(rest.clone(), st))


def test_gsplat_gbuffer_culls_back_and_far(arm, fake_gsplat):
    _, s, sv, feat, cam, c, r = arm
    st = small()
    gb = FM.gsplat_gbuffer(sv, feat, st)(cam, "cpu")
    inside = gb.alpha > FM.HIT_ALPHA
    # normals in the G-buffer face the camera
    V = torch.as_tensor(cam.center, dtype=torch.float32) - FM._ray_positions(cam, gb.depth, "cpu")
    nv = (gb.feat[..., FM.CH_NORMAL] * V).sum(-1)
    assert (nv[inside] > 0).float().mean() > 0.97
    # skin flag and albedo come through divided by coverage
    assert torch.allclose(gb.feat[..., FM.CH_SKIN][inside], torch.ones(1), atol=1e-3)
    sh = FM.make_shadows(FM.depth_fn_gsplat(sv), LT.studio(), c, r, st, "cpu")
    img, a, bufs = FM.render_film(
        cam, FM.gsplat_gbuffer(sv, feat, st), LT.studio(), sh, st, device="cpu", keep_buffers=True
    )
    assert np.isfinite(img).all() and (a > 0.999).mean() > 0.3
    inside = a > 0.999
    assert bufs["ao"][inside].mean() > 0.75  # depth maps from the gsplat path are not all "in shadow"
    assert img[inside].mean() > 0.05


def test_mesh_gbuffer_matches_splats_roughly(arm):
    ch, _, sv, feat, cam, c, r = arm
    from splatchar.appearance.raster import triangulate, vertex_normals

    b = ch.body
    tris = triangulate(b.face_counts, b.face_indices)
    vn = vertex_normals(b.points, tris)

    def mat(pos, tid):
        P = len(pos)
        return {
            "albedo": np.tile([0.55, 0.36, 0.28], (P, 1)),
            "roughness": np.full(P, 0.5),
            "f0": np.full(P, FM.SKIN_F0),
            "skin": np.ones(P),
            "rest": pos,
        }

    st = small(env_dirs=0)
    lt = LT.studio()
    pimg, pa, _ = FM.render_film(cam, FM.mesh_gbuffer(b.points, tris, vn, mat), lt, None, st, device="cpu")
    simg, sa, _ = FM.render_film(cam, FM.numpy_gbuffer(sv, feat, st), lt, None, st, device="cpu")
    m = (pa > 0.999) & (sa > 0.999)
    assert m.sum() > 500
    assert np.abs(pimg[m].mean(0) - simg[m].mean(0)).max() < 0.03


def test_aces_display_is_monotone_and_bounded():
    x = np.linspace(0, 20, 200)[:, None] * np.ones(3)
    y = FM.aces_filmic(x)
    assert (np.diff(y[:, 0]) >= -1e-9).all() and y.max() <= 1 and y.min() >= 0
    assert 0.35 < FM.aces_filmic(np.full((1, 3), 0.18))[0, 0] < 0.6  # mid grey lands mid-screen


def test_skin_cleanup_removes_colour_noise_keeps_brightness_detail():
    from splatchar.appearance.skin import clean_skin_albedo

    rng = np.random.default_rng(0)
    pts = rng.uniform(0, 0.1, (6000, 3))
    base = np.array([0.5, 0.33, 0.25])
    freckle = (np.sin(pts[:, 0] * 300) > 0.9)[:, None] * 0.6 + (1 - (np.sin(pts[:, 0] * 300) > 0.9)[:, None])
    truth = base * freckle
    noisy = np.clip(truth * np.exp(rng.normal(0, 0.25, (len(pts), 3))), 0, 1)
    noisy[:300] = [0.2, 0.3, 0.6]  # blue blotches (a view's background) are not skin
    clean, rep = clean_skin_albedo(noisy, pts)
    od = lambda a: -np.log(np.clip(a, 1e-3, 1))  # noqa: E731
    chroma = lambda a: od(a) - od(a).mean(1, keepdims=True)  # noqa: E731
    err_before = np.abs(chroma(noisy) - chroma(truth)).mean()
    err_after = np.abs(chroma(clean) - chroma(truth)).mean()
    assert err_after < 0.4 * err_before
    assert (clean[:300, 2] < clean[:300, 0]).mean() > 0.95  # blue blotches pulled back to skin (red > blue)
    # freckles (brightness) survive: darker where the pattern is
    f = freckle[:, 0] < 1
    assert clean[f].mean() < 0.85 * clean[~f].mean()
    assert rep["chroma_outliers"] > 0


def test_image_metrics():
    rng = np.random.default_rng(1)
    smooth = np.full((80, 80, 3), 0.5)
    noisy = np.clip(smooth + rng.normal(0, 0.05, smooth.shape), 0, 1)
    m = np.ones((80, 80), bool)
    assert IM.speckle(noisy, m) > 5 * IM.speckle(smooth, m)
    assert IM.ssim(smooth, smooth, m) > 0.999 and IM.ssim(noisy, smooth, m) < 0.9
    assert IM.clipped(np.ones((4, 4, 3)), np.ones((4, 4), bool)) == 1.0
    out = IM.compare(noisy, m, smooth)
    assert {"speckle", "chroma_noise", "clipped", "psnr_db", "ssim"} <= set(out)


def test_cycles_export_layout(tmp_path):
    from splatchar.appearance import cycles_ref as CR

    lt = LT.sunset()
    env = CR.env_blender(lt, 32, 64)
    # rows start at the bottom: the top row is sky (blue-ish), the bottom row dark ground
    assert env[-1].mean() > env[0].mean()
    cam = look_at([0, -1, 0], [0, 0, 0], 32, 24)
    V = np.array([[0, 0, 0], [0.1, 0, 0], [0, 0, 0.1]])
    CR.export_shot(tmp_path / "s.npz", V, np.array([[0, 1, 2]]), np.full((3, 3), 0.5), cam, lt, samples=4)
    d = np.load(tmp_path / "s.npz")
    assert d["sun_dirs"].shape == (1, 3) and tuple(d["size"]) == (32, 24)
    assert "error" in CR.render(tmp_path / "s.npz", tmp_path / "o", python="")


def test_cycles_export_carries_skin_detail(tmp_path):
    from splatchar.appearance import cycles_ref as CR

    cam = look_at([0, -1, 0], [0, 0, 0], 32, 24)
    V = np.array([[0, 0, 0], [0.1, 0, 0], [0, 0, 0.1]])
    st = FM.FilmSettings()
    CR.export_shot(tmp_path / "s.npz", V, np.array([[0, 1, 2]]), np.full((3, 3), 0.5), cam, LT.studio(), skin_detail=st)
    d = np.load(tmp_path / "s.npz")
    assert tuple(d["dual_lobe"]) == st.dual_lobe and d["pore"][0] == st.pore_cell_m
    assert d["rest"].shape == (3, 3) and int(d["passes"]) == 1


def test_specular_aa_widens_lobes_where_normals_spread(arm):
    """S1: a G-buffer whose composited normals disagree (short mean normal) or turn fast between
    pixels gets broader highlights; flat, agreeing normals are left alone."""
    import torch

    H, W = 8, 8
    N = torch.zeros(H, W, 3)
    N[..., 2] = 1.0
    nlen = torch.ones(H, W)
    assert FM.normal_variance(N, nlen, 1).abs().max() < 1e-6
    nlen[2:4] = 0.8  # the splats in these pixels point different ways
    v = FM.normal_variance(N, nlen, 1)
    assert v[2:4].min() > 0.2 and v[6:].max() < 1e-6
    r = torch.full((H, W), 0.5)
    assert (FM.widen(r, v)[2:4] > 0.6).all() and torch.allclose(FM.widen(r, torch.zeros_like(v)), r)
    # pores add slope where resolved: what the footprint fades is pushed into the lobe
    assert 1e-4 < FM.detail_slope_variance(FM.FilmSettings()) < 0.05


def test_light_metrics_name_wet_and_glassy():
    from splatchar.appearance import image_metrics as IM

    rng = np.random.default_rng(0)
    mask = np.ones((64, 64), bool)
    diffuse = np.full((64, 64, 3), 0.5)
    broad = np.full((64, 64, 3), 0.05)
    glints = broad * 0 + (rng.random((64, 64, 1)) > 0.97) * 1.5  # the same energy in sharp spots
    a, b = IM.light_metrics(broad, diffuse, mask), IM.light_metrics(glints, diffuse, mask)
    assert b["wet"] > 5 * a["wet"] and b["highlight_peak"] > 3 * a["highlight_peak"]
    assert abs(a["spec_share"] - 0.05 / 0.55) < 0.01


def test_multi_bounce_returns_light_to_occluded_skin():
    import torch

    v = torch.linspace(0, 1, 11)[:, None].expand(11, 3)
    out = FM.multi_bounce(v, torch.full((11, 3), 0.45))
    assert (out >= v - 1e-6).all() and torch.allclose(out[-1], torch.ones(3))
    assert out[8, 0] > v[8, 0] + 0.03  # 0.8 visible on skin-coloured surroundings gains light

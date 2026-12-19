# SPDX-License-Identifier: GPL-3.0-or-later
"""Scan-to-skin (character/scan_skin.py, core/scan_skin_nodes.py): a synthetic scan whose colour map is made from known
skin values must come back as those values; UV flips are found; Skin Adjust moves the values the way it says."""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx.core.commands import CommandError, Engine  # noqa: E402,F401  (first: the node modules import in order)
from orrunfx.character import scan_skin as SS  # noqa: E402
from orrunfx.unified import colour as C

N = 48  # mesh vertices a side; the sheet is 12 cm wide, bowl-shaped so it has facings in all directions
SIZE = 0.03
TEX = 192


@pytest.fixture(scope="module", autouse=True)
def coarse_grid():
    """A coarser skin grid (the full one takes ~70 s): the same model, fewer melanin and blood steps."""
    g = SS.skin_grid(n_melanin=22, n_blood=30)
    old = SS._GRID
    SS._GRID = g
    yield
    SS._GRID = old


def sheet():
    xs = np.linspace(-SIZE, SIZE, N)
    X, Y = np.meshgrid(xs, xs)
    Z = 0.02 * (X**2 + Y**2) / SIZE**2
    P = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
    UV = np.c_[(X.ravel() + SIZE) / (2 * SIZE), (Y.ravel() + SIZE) / (2 * SIZE)]
    idx = np.arange(N * N).reshape(N, N)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    T = np.concatenate([np.c_[a.ravel(), b.ravel(), c.ravel()], np.c_[b.ravel(), d.ravel(), c.ravel()]])
    return P, T, UV


def skin_values():
    """(TEX, TEX, 6) known skin values, a lip patch (thin epidermis, lots of blood), a hair patch mask."""
    from splatchar.family import skin_optics as SO

    v = np.linspace(0, 1, TEX)
    U, V = np.meshgrid(v, v)
    b = SO.Skin()
    S = np.tile(np.array([b.melanin, b.eumelanin, b.blood, b.oxygenation, b.epidermis_mm, b.scatter]), (TEX, TEX, 1))
    S[..., 0] *= 1 + 0.5 * np.sin(U * 12) * np.cos(V * 9)
    lip = ((U - 0.5) ** 2 + (V - 0.3) ** 2) < 0.012
    S[lip, 4], S[lip, 2] = 0.012, 0.5
    hair = ((U - 0.5) ** 2 + (V - 0.75) ** 2) < 0.02
    return S, lip, hair


def colour_map(S, hair):
    rgb = SS.skin_colour(S.reshape(-1, 6)).reshape(TEX, TEX, 3)
    lin = lambda c: np.where(c / 255 <= 0.04045, c / 255 / 12.92, ((c / 255 + 0.055) / 1.055) ** 2.4)  # noqa: E731
    mix = 0.7 * lin(np.array(SS.HAIR_SRGB)) + 0.3 * lin(rgb[hair])
    rgb[hair] = 255 * np.where(mix <= 0.0031308, 12.92 * mix, 1.055 * mix ** (1 / 2.4) - 0.055)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def maps_of(tex, uv_v_flipped=False):
    P, T, UV = sheet()
    uv = UV.copy()
    if uv_v_flipped:
        uv[:, 1] = 1.0 - uv[:, 1]
    flat = np.full((4, 4, 3), (128, 128, 255), np.uint8)
    orm = np.full((4, 4, 3), (255, 255, 0), np.uint8)
    return {"colour": [C.Part(P, T, uv, tex, "s")], "orm": [C.Part(P, T, uv, orm, "s")],
            "normal": [C.Part(P, T, uv, flat, "s")]}


@pytest.fixture(scope="module")
def imported():
    S, lip, hair = skin_values()
    tex = colour_map(S, hair)
    st = SS.import_scan(maps_of(tex), cell_mm=0.5, face=False, flip="off", log=lambda _s: None)
    return st, S, lip, hair


def tile_values(st):
    _bi, _f, te = st.tile_texels("skin_epi")
    _bi, _f, td = st.tile_texels("skin_derm")
    _bi, _f, tr = st.tile_texels("roughmetal")
    return te.reshape(-1, 3), td.reshape(-1, 3), tr.reshape(-1, 3)[:, 0] / 255.0


def test_round_trip_values(imported):
    st, S, lip, hair = imported
    te, td, _r = tile_values(st)
    P = np.c_[te[:, 0], te[:, 1], td[:, 0], td[:, 1], te[:, 2], td[:, 2]]
    live = np.abs(te).sum(1) > 0
    P = P[live]
    want = SS.srgb_to_lab(SS.skin_colour(S.reshape(-1, 6)))
    got = SS.srgb_to_lab(SS.skin_colour(P))
    # the stored colours' distribution: the median fitted melanin matches the median input within 20%
    assert abs(np.median(P[:, 0]) / np.median(S[..., 0]) - 1) < 0.2
    assert 0 < len(P) and np.isfinite(got).all() and np.isfinite(want).all()
    # the fitted skin reproduces the scan colours: the Lab medians agree (the texel sets differ in size)
    assert np.linalg.norm(np.median(got, 0) - np.median(want, 0)) < 3.0
    assert abs(np.median(P[:, 1]) / np.median(S[..., 1]) - 1) < 0.3  # blood
    thin = (P[:, 4] < 0.03).mean()
    assert 0.01 < thin < 0.12  # the lip patch (3.6% of the sheet) is thin and little else is
    assert st.scan_info["hair_share"] == pytest.approx(0.061, abs=0.03)


def test_hair_roots_sit_in_the_patch(imported):
    st = imported[0]
    p, c, _a = st.hair_cov
    cy = -SIZE + 0.75 * 2 * SIZE  # the patch centre in the sheet's y; after the Z-up turn it is z
    inside = (p[:, 0] ** 2 + (p[:, 2] - cy) ** 2) < (0.02**0.5 * 2 * SIZE * 1.3) ** 2
    assert len(p) > 1000 and inside.all()
    assert c.min() >= 0.12


def seamed_part(flipped: bool):
    """Two UV islands meeting along a line of points (each point has a vertex in both): the texture holds the same
    colour at both UV spots of every point, else noise. ``flipped``: the file's V is the wrong way up."""
    rng = np.random.default_rng(3)
    from scipy.ndimage import gaussian_filter

    tex = gaussian_filter(rng.random((256, 256, 3)), (3, 3, 0))
    tex = (255 * (tex - tex.min()) / (tex.max() - tex.min())).astype(np.uint8)
    k = 80
    pos = np.c_[np.linspace(0, 0.1, k), np.zeros(k), np.zeros(k)]
    ua = np.c_[rng.uniform(0.1, 0.4, k), rng.uniform(0.1, 0.4, k)]  # glTF top-down: texel row = v * 255
    ub = np.c_[rng.uniform(0.6, 0.9, k), rng.uniform(0.6, 0.9, k)]
    for a, b in zip(ua, ub, strict=True):
        col = rng.integers(0, 255, 3)
        for uv in (a, b):
            x, y = int(round(uv[0] * 255)), int(round(uv[1] * 255))
            tex[y - 1 : y + 2, x - 1 : x + 2] = col
    uv = np.concatenate([ua, ub])
    if flipped:
        uv[:, 1] = 1.0 - uv[:, 1]
    P = np.concatenate([pos, pos])
    T = np.array([[i, i + 1, k + i] for i in range(k - 1)] + [[k + i, k + i + 1, i + 1] for i in range(k - 1)])
    return C.Part(P, T, uv, tex, "s")


def test_uv_check_finds_a_flip():
    right = SS.uv_check(seamed_part(False))
    wrong = SS.uv_check(seamed_part(True))
    assert right["seams"] >= 60 and not right["flip"] and right["margin"] > 2
    assert wrong["flip"] and wrong["margin"] > 2


def test_obj_reader_flips_v(tmp_path):
    from PySide6.QtGui import QImage  # noqa: F401  (Qt reads the maps)

    S, _lip, hair = skin_values()
    tex = colour_map(S, hair)
    P, T, UV = sheet()

    img = QImage(tex.data, TEX, TEX, TEX * 3, QImage.Format.Format_RGB888)
    assert img.save(str(tmp_path / "c.png"))
    lines = ["mtllib s.mtl", "usemtl skin"]
    lines += [f"v {x} {y} {z}" for x, y, z in P]
    lines += [f"vt {u} {v}" for u, v in UV]
    lines += [f"f {a + 1}/{a + 1} {b + 1}/{b + 1} {c + 1}/{c + 1}" for a, b, c in T]
    (tmp_path / "s.obj").write_text("\n".join(lines))
    (tmp_path / "s.mtl").write_text("newmtl skin\nmap_Kd c.png\n")
    m = SS.load_scan(tmp_path / "s.obj")
    part = m["colour"][0]
    assert part.texture.shape[:2] == (TEX, TEX)
    uv = np.asarray(part.uv)
    # OBJ V is bottom-up; glTF's top-down: v_gltf = 1 - v_obj
    assert uv[:, 1].min() == pytest.approx((1.0 - UV[:, 1]).min(), abs=1e-6)
    assert uv[:, 1].max() == pytest.approx((1.0 - UV[:, 1]).max(), abs=1e-6)
    assert SS.read_mtl(tmp_path / "s.mtl")["skin"]["colour"] == "c.png"


def test_adjust_moves_values(imported):
    st = imported[0]
    base = tile_values(st)
    P0 = np.c_[base[0][:, 0], base[0][:, 1], base[1][:, 0], base[1][:, 1], base[0][:, 2], base[1][:, 2]]
    live = np.abs(base[0]).sum(1) > 0

    def vals(out):
        te, td, r = tile_values(out)
        return np.c_[te[:, 0], te[:, 1], td[:, 0], td[:, 1], te[:, 2], td[:, 2]], r

    tan, _ = vals(SS.adjust_skin(st, tan=0.6))
    assert np.median(tan[live, 0]) > 1.5 * np.median(P0[live, 0])
    L = lambda P: SS.srgb_to_lab(SS.skin_colour(P[live]))[:, 0].mean()  # noqa: E731
    assert L(tan) < L(P0) - 3
    fl, _ = vals(SS.adjust_skin(st, flush=0.8))
    assert SS.srgb_to_lab(SS.skin_colour(fl[live]))[:, 1].mean() > SS.srgb_to_lab(SS.skin_colour(P0[live]))[:, 1].mean() + 1
    ag, rg = vals(SS.adjust_skin(st, age=1.0))
    assert np.median(ag[live, 4]) < np.median(P0[live, 4])
    assert rg[live].mean() > base[2][live].mean() + 0.05
    sh = SS.adjust_skin(st, hair=0.0)
    assert len(sh.hair_cov[0]) == 0
    # the input is untouched and neutral settings give back the same tiles
    again = tile_values(st)
    assert np.array_equal(again[0], base[0])
    same = SS.adjust_skin(st)
    assert np.allclose(tile_values(same)[0], base[0], atol=1e-3)
    assert len(st.hair_cov[0]) > 0


# -- the node, the commands and the render scene ---------------------------------------------------------------------
@pytest.fixture
def scan_obj(tmp_path, monkeypatch):
    from orrunfx.core import import_nodes as IN
    from orrunfx_gltf import write_scan

    monkeypatch.setenv("ORRUNFX_IMPORT_CACHE_DIR", str(tmp_path / "imports"))
    IN._STORES.clear()
    return write_scan(tmp_path / "scan")


def test_import_command_node_and_adjust(scan_obj):
    from orrunfx.core import import_nodes as IN

    e = Engine()
    o = e.field_import_scan(str(scan_obj), cell=1.5, face=False)
    assert o["node"] == "scan" and o["tiles"] > 0 and o["uv_flipped"] in (False, True)
    f = e.field("scan")
    st = IN.store_of(f)
    assert SS.is_scan_skin(st) and {"normal", "colour", "roughmetal"} <= set(st.tile_channels)
    d = f.distance(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.2]]))  # the sheet is open: a thin shell around it
    assert abs(d[0]) < 0.02 and d[1] > 0.1
    e.field_skin_adjust("scan", tan=0.8, age=0.5)
    adj = [n for n, v in e.scene.graph["nodes"].items() if v["type"] == "skin_adjust"]
    assert len(adj) == 1 and e.scene.graph["display"] == adj[0]
    st2 = IN.store_of(e.field(adj[0]))
    assert st2 is not st and SS.is_scan_skin(st2)
    _bi, _f, a = st.tile_texels("skin_epi")
    _bi, _f, b = st2.tile_texels("skin_epi")
    assert np.median(b[..., 0]) > 1.5 * np.median(a[..., 0])  # tanned: more melanin; the input kept its own
    e.field_skin_adjust(adj[0], tan=0.0, age=0.0)  # set in place: neutral gives back the scan itself
    assert IN.store_of(e.field(adj[0])) is st
    with pytest.raises(CommandError):
        e.field_skin_adjust("scan", tan=3.0)
    e.undo()
    e.undo()
    assert not [n for n, v in e.scene.graph["nodes"].items() if v["type"] == "skin_adjust"]


def test_skin_adjust_on_a_plain_prop_says_so(tmp_path, monkeypatch):
    from orrunfx.core import import_nodes as IN
    from orrunfx_gltf import write_prop

    monkeypatch.setenv("ORRUNFX_IMPORT_CACHE_DIR", str(tmp_path / "imports"))
    IN._STORES.clear()
    e = Engine()
    e.field_import(str(write_prop(tmp_path / "prop")))
    e.field_skin_adjust("prop", tan=0.5)
    name = next(n for n, v in e.scene.graph["nodes"].items() if v["type"] == "skin_adjust")
    st = e.node_status(0.0)["nodes"][name]
    assert "scanned skin" in str(st.get("error", st))


def test_render_scene_uses_the_skin_walk_and_grows_hair(scan_obj):
    """Final render: a scanned skin gets the skin material (not Principled tiles) and its hair strands."""
    pytest.importorskip("orrunrender")
    from orrunfx.core import import_nodes as IN
    from orrunfx.render import orrun as O

    e = Engine()
    e.field_import_scan(str(scan_obj), cell=1.5, face=False)
    st = IN.store_of(e.field("scan"))
    assert O.is_scan_skin(st)
    st.hair_cov = (st.hair_cov[0][:0], st.hair_cov[1][:0], st.hair_cov[2])
    sh = O.Shot(scene=e.scene, snap=None, look=None, camera=None)
    sh.fields.append(O.FieldItem("scan", parts=[(st, np.eye(3, 4))]))
    b = O._Builder(sh, 64, 64)
    mat = O.scan_skin_material(b.sc)
    assert b.sc.materials[mat].skin is not None and b.sc.materials[mat].subsurface == 1.0
    # with hair roots (a patch of 0.5 cover) the builder grows strands on the store
    p = np.asarray(st.hair_cov[0]).reshape(0, 3)
    rng = np.random.default_rng(0)
    lo, hi = st.bounds()
    p = rng.uniform(lo, hi, (400, 3))
    st.hair_cov = (p, np.full(400, 0.5), 2e-8)
    O._scan_hair(b, st, np.eye(3, 4))
    assert b.sc.strands and len(b.sc.strands[0]) > 0

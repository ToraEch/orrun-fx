import numpy as np
import pytest

from orrunfx.audio.acoustics.geometry import AcousticScene, Endpoint, SceneError


def room():
    s = AcousticScene.box((0, 0, 0), (8, 6, 3), {"floor": "carpet", "ceiling": "plaster", "walls": "brick"})
    s.sources.append(Endpoint("actor", (2, 2, 1.6)))
    s.listeners.append(Endpoint("cam", (6, 4, 1.5), (-1, 0, 0)))
    return s


def test_box_measures_exactly():
    s = room()
    assert s.volume() == pytest.approx(144.0)
    assert s.areas().sum() == pytest.approx(2 * (8 * 6 + 8 * 3 + 6 * 3))
    assert s.open_edges() == 0
    by = dict(zip(s.labels, s.area_by_label(), strict=True))
    assert by["carpet"] == pytest.approx(48) and by["brick"] == pytest.approx(84)


def test_box_normals_point_inward():
    s = AcousticScene.box((0, 0, 0), (1, 1, 1))
    p = s.vertices[s.triangles]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    to_centre = 0.5 - p.mean(1)
    assert np.all(np.einsum("ij,ij->i", n, to_centre) > 0)


def test_open_box_has_open_edges():
    s = AcousticScene.box((0, 0, 0), (1, 1, 1))
    s.triangles, s.label_index = s.triangles[2:], s.label_index[2:]
    assert s.open_edges() == 4


def test_clean_drops_degenerate_triangles():
    s = AcousticScene.empty()
    s.add_mesh([(0, 0, 0), (1, 0, 0), (0, 1, 0), (2, 0, 0)], [(0, 1, 2), (0, 0, 1), (0, 1, 3)], "wood")
    assert s.clean() == {"degenerate": 2}
    assert len(s.triangles) == 1


@pytest.mark.parametrize("bad", [
    dict(vertices=[[0, 0, np.nan]] * 3, triangles=[[0, 1, 2]], labels=["a"], label_index=[0]),
    dict(vertices=[[0, 0, 0]] * 3, triangles=[[0, 1, 3]], labels=["a"], label_index=[0]),
    dict(vertices=[[0, 0, 0]] * 3, triangles=[[0, 1, 2]], labels=["a"], label_index=[1]),
    dict(vertices=[[0, 0, 0]] * 3, triangles=[[0, 1, 2]], labels=["a"], label_index=[0, 0]),
    dict(vertices=[[0, 0, 0]] * 3, triangles=[[-1, 1, 2]], labels=["a"], label_index=[0]),
])
def test_bad_scenes_are_refused(bad):
    with pytest.raises(SceneError):
        AcousticScene(**bad)


def test_endpoints_are_checked():
    with pytest.raises(SceneError):
        Endpoint("x", (0, 0, np.inf))
    with pytest.raises(SceneError):
        Endpoint("x", (0, 0, 0), ahead=(0, 0, 0))
    with pytest.raises(SceneError, match="unique"):
        AcousticScene(np.zeros((0, 3)), np.zeros((0, 3)), [], np.zeros(0), [Endpoint("a", (0, 0, 0))],
                      [Endpoint("a", (1, 0, 0))])


def test_save_load_round_trip(tmp_path):
    s = room()
    s.overrides["brick"] = "plaster"
    s.meta["shot"] = "sh010"
    s2 = AcousticScene.load(s.save(tmp_path / "set.npz"))
    assert np.array_equal(s.vertices, s2.vertices) and np.array_equal(s.triangles, s2.triangles)
    assert s2.labels == s.labels and s2.overrides == {"brick": "plaster"} and s2.meta["shot"] == "sh010"
    assert s2.endpoint("cam").ahead == (-1.0, 0.0, 0.0)


def test_load_refuses_other_files(tmp_path):
    p = tmp_path / "x.npz"
    np.savez(p, a=np.zeros(3))
    with pytest.raises(SceneError, match="not an acoustic scene"):
        AcousticScene.load(p)
    q = tmp_path / "y.npz"
    q.write_bytes(b"garbage")
    with pytest.raises(SceneError):
        AcousticScene.load(q)


def test_resolve_reports_fallbacks_and_overrides():
    s = AcousticScene.box((0, 0, 0), (1, 1, 1), "Material.001")
    assert s.resolve()[1][0]["how"] == "fallback"
    s.overrides["Material.001"] = "tile"
    mats, rep = s.resolve()
    assert mats[0].name == "tile" and rep[0]["how"] == "override"


def test_summary_is_complete():
    d = room().summary()
    assert d["closed"] and d["triangles"] == 12 and d["volume_m3"] == 144.0
    assert {m["label"] for m in d["materials"]} == {"carpet", "plaster", "brick"}


def test_box_refuses_inside_out():
    with pytest.raises(SceneError):
        AcousticScene.box((0, 0, 0), (1, -1, 1))


def test_unknown_endpoint_lists_the_names():
    with pytest.raises(SceneError, match="actor"):
        room().endpoint("ghost")

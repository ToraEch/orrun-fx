"""The acoustics tools through the Engine and through MCP, as an agent uses them."""

import asyncio
import json

import numpy as np
import pytest
from mcp.client import Client

from orrunfx.audio.acoustics import steam
from orrunfx.audio.cli import main as cli
from orrunfx.core.commands import CommandError, Engine
from orrunfx.mcp.server import create_server


def test_needs_a_scene_first():
    e = Engine()
    with pytest.raises(CommandError, match="no acoustic scene"):
        e.acoustics_estimate()
    assert e.acoustics_status()["scene"] is None


def test_build_place_estimate():
    e = Engine()
    e.acoustics_box([0, 0, 0], [8, 6, 3], {"floor": "wood_floor", "ceiling": "plaster", "walls": "brick"})
    e.acoustics_add_box([1, 1, 0], [2, 2, 1], "upholstery")
    e.acoustics_place("source", "actor", [2, 3, 1.6])
    r = e.acoustics_place("listener", "cam", [6, 3, 1.5], ahead=[-1, 0, 0])
    assert [x["name"] for x in r["listeners"]] == ["cam"]
    e.acoustics_place("listener", "cam", [5, 3, 1.5])  # moving keeps one
    assert len(e._acoustic_scene.listeners) == 1
    est = e.acoustics_estimate()
    assert est["closed"] and 0.3 < est["eyring_s"][1] < 3
    with pytest.raises(CommandError):
        e.acoustics_place("source", "cam", [1, 1, 1])  # name already a listener
    with pytest.raises(CommandError):
        e.acoustics_place("speaker", "x", [1, 1, 1])
    with pytest.raises(CommandError):
        e.acoustics_place("source", "bad", [1, 1, float("nan")])
    assert e.acoustics_remove("actor")["sources"] == []
    with pytest.raises(CommandError):
        e.acoustics_remove("actor")


def test_set_material_and_errors():
    e = Engine()
    e.acoustics_box([0, 0, 0], [4, 4, 3], "Material.007")
    rep = e.acoustics_set_material("Material.007", "tile")
    assert rep[0]["material"] == "tile" and rep[0]["how"] == "override"
    with pytest.raises(CommandError, match="no label"):
        e.acoustics_set_material("nope", "tile")
    with pytest.raises(CommandError, match="no acoustic material"):
        e.acoustics_set_material("Material.007", "unobtainium")
    assert "carpet" in e.acoustics_materials()["materials"]


def test_load_errors_are_command_errors(tmp_path):
    e = Engine()
    with pytest.raises(CommandError):
        e.acoustics_load(str(tmp_path / "missing.npz"))
    with pytest.raises(CommandError):
        e.acoustics_convolve(str(tmp_path / "a.wav"), str(tmp_path / "b.wav"), str(tmp_path / "c.wav"))
    with pytest.raises(CommandError, match="Blender|blend"):
        e.acoustics_export_blend(str(tmp_path / "x.blend"), str(tmp_path / "x.npz"))


def test_mcp_round_trip(tmp_path):
    async def run():
        async with Client(create_server(groups=["acoustics"])) as c:
            names = {t.name for t in (await c.list_tools()).tools}
            assert "acoustics_bake" in names and "step" not in names
            r = await c.call_tool("acoustics_box", {"lo": [0, 0, 0], "hi": [5, 4, 3], "material": "plaster"})
            assert not r.is_error
            await c.call_tool("acoustics_place", {"kind": "source", "name": "a", "position": [1, 1, 1.5]})
            await c.call_tool("acoustics_place", {"kind": "listener", "name": "b", "position": [4, 3, 1.5]})
            est = await c.call_tool("acoustics_estimate", {})
            assert not est.is_error
            bad = await c.call_tool("acoustics_estimate", {"listener": "ghost"})
            assert bad.is_error and "ghost" in bad.content[0].text
            if steam.available():
                out = await c.call_tool("acoustics_bake", {"out_dir": str(tmp_path / "irs"), "duration": 0.3,
                                                           "rays": 1024, "formats": ["mono", "stereo"]})
                assert not out.is_error, out.content[0].text
            return est

    asyncio.run(run())


@pytest.mark.steam
def test_bake_writes_wavs_and_report_then_places_a_line(tmp_path):
    from scipy.io import wavfile

    e = Engine()
    e.acoustics_box([0, 0, 0], [6, 5, 3], "plaster")
    e.acoustics_place("source", "actor one", [1.5, 1.5, 1.6])
    e.acoustics_place("listener", "cam/A", [4.5, 3.5, 1.5], ahead=[-1, 0, 0])
    rep = e.acoustics_bake(str(tmp_path / "irs"), duration=0.8, rays=4096)
    pair = rep["pairs"][0]
    assert set(pair["files"]) == {"mono", "stereo", "binaural", "ambix"}
    assert pair["files"]["mono"] == "actor_one__cam_A.mono.wav"
    saved = json.loads((tmp_path / "irs" / "report.json").read_text())
    assert saved["engine"]["steam_audio"] == steam.VERSION_STR and saved["pairs"][0]["metrics"]["broadband"]["t30_s"]
    sr, x = wavfile.read(tmp_path / "irs" / pair["files"]["ambix"])
    assert sr == 48000 and x.shape == (int(0.8 * 48000), 4) and x.dtype == np.float32
    # a dry click, placed in the room
    dry = np.zeros(4800, np.float32)
    dry[0] = 0.5
    wavfile.write(tmp_path / "dry.wav", 48000, dry)
    r = e.acoustics_convolve(str(tmp_path / "dry.wav"), str(tmp_path / "irs" / pair["files"]["stereo"]),
                             str(tmp_path / "wet.wav"), normalise=True)
    assert r["channels"] == 2 and not r["clipped"]
    sr, y = wavfile.read(tmp_path / "wet.wav")
    assert np.abs(y).max() == pytest.approx(0.89, rel=1e-3)
    wavfile.write(tmp_path / "dry44.wav", 44100, dry)
    with pytest.raises(CommandError, match="Hz"):
        e.acoustics_convolve(str(tmp_path / "dry44.wav"), str(tmp_path / "irs" / pair["files"]["stereo"]),
                             str(tmp_path / "x.wav"))


def test_cli(tmp_path, capsys):
    from orrunfx.audio.acoustics.geometry import AcousticScene, Endpoint

    s = AcousticScene.box((0, 0, 0), (5, 4, 3), "Wall_Mat")
    s.sources.append(Endpoint("a", (1, 1, 1.5)))
    s.listeners.append(Endpoint("b", (4, 3, 1.5)))
    s.save(tmp_path / "s.npz")
    assert cli(["estimate", str(tmp_path / "s.npz")]) == 0
    assert json.loads(capsys.readouterr().out)["closed"]
    assert cli(["materials"]) == 0
    capsys.readouterr()
    assert cli(["estimate", str(tmp_path / "missing.npz")]) == 2
    assert "orrunfx-audio" in capsys.readouterr().err
    if steam.available():
        assert cli(["bake", str(tmp_path / "s.npz"), str(tmp_path / "o"), "--duration", "0.3", "--rays", "1024",
                    "--formats", "mono", "--material", "Wall_Mat=brick"]) == 0
        out = json.loads(capsys.readouterr().out)
        assert out["materials"][0]["material"] == "brick" and out["materials"][0]["how"] == "override"
        assert cli(["bake", str(tmp_path / "s.npz"), str(tmp_path / "o"), "--material", "Wall_Mat=nope"]) == 2


def test_status_reports_install(monkeypatch, tmp_path):
    monkeypatch.setenv("ORRUNFX_PHONON", str(tmp_path / "nope.so"))
    assert Engine().acoustics_status()["installed"] is False

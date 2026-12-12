# SPDX-License-Identifier: GPL-3.0-or-later
"""Struck panels and crumpling sheets end to end: files, reports, physics of the blow, the gate, extremes."""

import json

import numpy as np
import pytest

from orrunfx.audio import wav
from orrunfx.audio.modal import crumple, materials, metal, shell

RATE = 48_000
STEEL = materials.acoustic("steel")


def centroid(x):
    spec, freq = np.abs(np.fft.rfft(x)), np.fft.rfftfreq(len(x), 1 / RATE)
    return float((spec * freq).sum() / spec.sum())


@pytest.fixture(scope="module")
def hull():
    return metal.Panel(0.8, 0.5, 0.003, "steel", edges="clamped", max_modes=48)


def test_refine_keeps_the_shape_the_vertex_numbers_and_the_pitches():
    mesh = shell.panel(0.4, 0.3, 4, radius=0.5)
    fine = shell.refine(mesh)
    assert len(fine.faces) == 4 * len(mesh.faces) and np.array_equal(fine.vertices[: len(mesh.vertices)], mesh.vertices)
    assert fine.area() == pytest.approx(mesh.area(), rel=1e-12)
    assert len(fine.boundary()) == 2 * len(mesh.boundary())
    assert fine.vertex_normals().sum(0) == pytest.approx(mesh.vertex_normals().sum(0))
    assert len(shell.refine(mesh, 2).faces) == 16 * len(mesh.faces)
    flat = shell.panel(0.4, 0.3, 8)
    a = shell.compute(shell.refine(flat), STEEL, 0.002, 3, edges="clamped").frequencies
    b = shell.compute(shell.panel(0.4, 0.3, 16), STEEL, 0.002, 3, edges="clamped").frequencies
    assert a == pytest.approx(b, rel=0.01)


def test_point_impedance_is_the_textbook_value():
    D = STEEL.youngs * 0.003**3 / (12 * (1 - STEEL.poisson**2))
    assert shell.point_impedance(STEEL, 0.003) == pytest.approx(8 * np.sqrt(D * STEEL.density * 0.003))
    assert shell.point_impedance(STEEL, 0.006) == pytest.approx(4 * shell.point_impedance(STEEL, 0.003))


def test_panel_picks_a_mesh_from_its_thickness_and_validates(hull):
    thin, thick = metal.Panel(1.0, 0.5, 0.0005).mesh(), metal.Panel(1.0, 0.5, 0.01).mesh()
    assert len(thin.vertices) > len(thick.vertices)  # short bending waves need a finer mesh
    assert metal.Panel(1.0, 0.5, 0.002, cells=10).mesh().faces.shape[0] == 2 * 10 * 5
    tall = metal.Panel(0.5, 1.0, 0.002, cells=10).mesh()
    assert np.ptp(tall.vertices[:, 1]) == pytest.approx(1.0) and len(tall.faces) == 100
    for bad in (dict(width=0), dict(thickness=0), dict(thickness=0.2), dict(material="cheese"), dict(edges="taped"),
                dict(max_modes=0), dict(cells=-1), dict(cells=999)):  # fmt: skip
        args = {"width": 1.0, "height": 0.5, "thickness": 0.002, **bad}
        with pytest.raises((ValueError, KeyError)):
            metal.Panel(**args).mesh()


def test_a_blow_never_gives_the_panel_more_energy_than_the_striker_had(hull):
    model = hull.model()
    for mass, speed in ((0.01, 5.0), (0.5, 4.0), (20.0, 2.0)):
        hit = metal.strike_hit(model, hull, metal.Strike(0.0, (0.1, 0.05), speed, mass))
        assert 0 < 0.5 * (hit.amplitudes**2).sum() <= 0.5 * mass * speed**2 * (1 + 1e-9)


def test_heavy_strikers_thump_and_light_ones_ping(hull):
    light, _ = metal.render_strikes(hull, [metal.Strike(0.0, (0.1, 0.05), 3.0, 0.005)], 1.0)
    heavy, _ = metal.render_strikes(hull, [metal.Strike(0.0, (0.1, 0.05), 3.0, 5.0)], 1.0)
    assert centroid(light) > 1.3 * centroid(heavy)
    assert np.abs(heavy).max() > np.abs(light).max()
    soft, _ = metal.render_strikes(hull, [metal.Strike(0.0, (0.1, 0.05), 3.0, 0.005, "rubber")], 1.0)
    assert centroid(soft) < centroid(light)  # a rubber mallet is duller than a steel one


def test_where_it_is_struck_matters_and_the_frame_is_dead(hull):
    centre, _ = metal.render_strikes(hull, [metal.Strike(0.0, (0.0, 0.0))], 0.5)
    edge, _ = metal.render_strikes(hull, [metal.Strike(0.0, (0.4, 0.25))], 0.5)  # right on the clamped corner
    assert np.abs(centre).max() > 0 and np.abs(edge).max() == 0
    off = metal.Strike(0.0, (0.5, 0.0))
    with pytest.raises(ValueError, match="off the panel"):
        metal.render_strikes(hull, [off])
    for bad in (dict(mass=0), dict(speed=-1), dict(radius=0), dict(time=-1), dict(restitution=2)):
        with pytest.raises(ValueError, match="strike"):
            metal.render_strikes(hull, [metal.Strike(**bad)])


def test_strikes_scale_with_speed_and_sit_at_their_times(hull):
    a, _ = metal.render_strikes(hull, [metal.Strike(0.25, (0.1, 0.05), 2.0)], 1.0)
    assert np.abs(a[: int(0.25 * RATE) - 1]).max() == 0 and np.abs(a[int(0.25 * RATE) : int(0.3 * RATE)]).max() > 0
    b, _ = metal.render_strikes(hull, [metal.Strike(0.25, (0.1, 0.05), 4.0)], 1.0)
    assert 1.5 < np.abs(b).max() / np.abs(a).max() < 2.5  # twice the speed, about twice the pressure
    auto, model = metal.render_strikes(hull, [metal.Strike(0.0, (0.1, 0.05))])  # rings out on its own
    assert 0.5 * RATE <= len(auto) <= 8.1 * RATE
    quiet, _ = metal.render_strikes(hull, [], 0.2)
    assert len(quiet) == int(0.2 * RATE) and np.abs(quiet).max() == 0


def test_curved_panel_strikes_land_by_arc_length():
    curved = metal.Panel(0.8, 0.5, 0.003, radius=0.6, edges="clamped", max_modes=16, cells=16)
    model = curved.model()
    hit = metal.strike_hit(model, curved, metal.Strike(0.0, (0.3, 0.0)))
    assert np.abs(hit.amplitudes).max() > 0
    x, _ = metal.render_strikes(curved, [metal.Strike(0.0, (0.3, 0.0))], 0.3)
    assert np.isfinite(x).all() and np.abs(x).max() > 0


def test_strike_panel_writes_files_and_a_report(tmp_path, hull):
    r = metal.strike_panel(hull, [metal.Strike(0.0, (0.1, 0.05)), metal.Strike(0.4, (-0.2, 0.1), 1.0)], tmp_path, 1.0,
                           room="room", bits=24)  # fmt: skip
    assert r["files"] == ["panel.wav", "panel_room.wav"] and r["modes"] == 48 and r["peak_pa"] > 0
    assert 20 <= r["lowest_hz"] < r["highest_hz"] <= 0.45 * RATE and r["mass_kg"] == pytest.approx(0.8 * 0.5 * 0.003 * 7850)
    dry, rate = wav.read(tmp_path / "panel.wav")
    wet, _ = wav.read(tmp_path / "panel_room.wav")
    assert rate == RATE and len(dry) == RATE and len(wet) > len(dry)
    assert max(np.abs(dry).max(), np.abs(wet).max()) == pytest.approx(10 ** (-1 / 20), rel=1e-3)  # shared gain
    assert json.loads((tmp_path / "panel_report.json").read_text())["strikes"][1]["speed"] == 1.0
    f = metal.strike_panel(hull, [metal.Strike()], tmp_path / "float", 0.5)
    assert f["gain"] == 1.0 and np.abs(wav.read(tmp_path / "float" / "panel.wav")[0]).max() == pytest.approx(f["peak_pa"], rel=1e-6)


def test_crumple_sheet_writes_files_events_and_a_report(tmp_path):
    mesh = shell.panel(0.4, 0.3, 12)
    frames = crumple.crush_frames(mesh, 1.0, 24, folds=6)
    r = metal.crumple_sheet(frames, mesh.faces, 24, "aluminium", 0.0003, tmp_path, tail=0.5, max_modes=32, room="booth")
    assert r["files"] == ["crumple.wav", "crumple_room.wav", "crumple_events.json"]
    assert r["snaps"] > 100 and r["plastic_work_j"] > 0 and r["vibration_j"] == pytest.approx(0.01 * r["plastic_work_j"], rel=0.2)
    assert r["seconds"] == pytest.approx(1.5) and r["peak_pa"] > 0 and r["brightness_hz"] > 2000
    events = crumple.CrumpleEvents.from_dict(json.loads((tmp_path / "crumple_events.json").read_text()))
    assert len(events) == r["snaps"] and events.vertex.max() < len(mesh.vertices)
    x, rate = wav.read(tmp_path / "crumple.wav")
    assert rate == RATE and len(x) == int(1.5 * RATE)
    # the mode mesh was refined beyond the animation mesh, so the sheet's ring reaches higher
    coarse = shell.compute(mesh, materials.acoustic("aluminium"), 0.0003, 32, spread=True)
    assert r["highest_hz"] > 1.5 * coarse.frequencies[-1]
    with pytest.raises(KeyError):
        metal.crumple_sheet(frames, mesh.faces, 24, "cheese", 0.0003, tmp_path)


def test_load_frames_reads_npz_and_explains_what_is_missing(tmp_path):
    mesh = shell.panel(0.2, 0.2, 2)
    frames = np.repeat(mesh.vertices[None], 3, axis=0)
    np.savez(tmp_path / "a.npz", frames=frames, faces=mesh.faces, fps=30.0)
    f, faces, fps = metal.load_frames(tmp_path / "a.npz")
    assert f.shape == frames.shape and np.array_equal(faces, mesh.faces) and fps == 30.0
    np.savez(tmp_path / "b.npz", frames=frames, faces=mesh.faces)
    assert metal.load_frames(tmp_path / "b.npz")[2] == 24.0
    np.savez(tmp_path / "c.npz", frames=frames)
    with pytest.raises(ValueError, match="faces"):
        metal.load_frames(tmp_path / "c.npz")


def test_the_metal_gate_renders_four_distinct_clips(tmp_path):
    report = metal.gate(tmp_path, room=None, quick=True)
    clips = report["clips"]
    assert list(clips) == ["hull_panel_struck", "loose_sheet_struck", "foil_crumpled", "steel_sheet_crushed"]
    for c in clips.values():
        assert c["peak_pa"] > 0 and np.isfinite(c["brightness_hz"])
    assert clips["foil_crumpled"]["snaps"] > 1000 and clips["steel_sheet_crushed"]["snaps"] > 1000
    assert clips["hull_panel_struck"]["peak_pa"] > 10 * clips["loose_sheet_struck"]["peak_pa"]
    assert clips["foil_crumpled"]["brightness_hz"] > 2 * clips["hull_panel_struck"]["brightness_hz"]
    seq, rate = wav.read(tmp_path / "sequence.wav")
    rows = (tmp_path / "sequence.csv").read_text().strip().splitlines()
    assert rate == RATE and len(rows) == 5 and rows[0] == "start_s,clip"
    for row in rows[1:]:  # every clip is audible where the list says it starts
        i = int(float(row.split(",")[0]) * RATE)
        assert np.abs(seq[i : i + RATE // 2]).max() > 0.5


def test_the_gate_command_line_refuses_unknown_arguments(tmp_path):
    with pytest.raises(SystemExit):
        metal.main(["--out", str(tmp_path), "--loud"])


# -- commands (MCP group "sound") ----------------------------------------------------------------


def engine():
    from orrunfx.core.commands import Engine
    from orrunfx.scene.scene import Scene

    return Engine(Scene())


def test_metal_commands_are_registered_for_agents():
    from orrunfx.agent import GROUPS
    from orrunfx.core.commands import COMMANDS

    for name in ("panel_modes", "strike_panel", "crumple_sound"):
        assert name in COMMANDS and name in GROUPS["sound"]


def test_panel_modes_command():
    r = engine().panel_modes(0.8, 0.5, 0.003, max_modes=8)
    assert r["material"] == "steel" and len(r["modes"]) == 8 and r["mass"] == pytest.approx(0.8 * 0.5 * 0.003 * 7850)
    hz = [m["hz"] for m in r["modes"]]
    assert hz == sorted(hz) and hz[0] > 20 and all(m["ring_seconds"] > 0 for m in r["modes"])
    curved = engine().panel_modes(0.8, 0.5, 0.003, radius=1.0, max_modes=8)
    assert curved["modes"][0]["hz"] > hz[0]
    free = engine().panel_modes(0.8, 0.5, 0.003, edges="free", max_modes=8)
    assert free["modes"][0]["hz"] < hz[0]


def test_strike_panel_command(tmp_path):
    r = engine().strike_panel(0.8, 0.5, 0.003, [{"time": 0.1, "at": [0.1, 0.0], "speed": 2.0, "mass": 0.2}],
                              out_dir=str(tmp_path), seconds=0.6, room="booth", max_modes=24)  # fmt: skip
    assert r["files"] == ["panel.wav", "panel_room.wav"] and r["peak_pa"] > 0 and r["seconds"] == pytest.approx(0.6)
    assert (tmp_path / "panel.wav").is_file() and (tmp_path / "panel_report.json").is_file()
    default = engine().strike_panel(0.4, 0.3, 0.002, max_modes=8, seconds=0.2)  # one strike, temp folder
    assert default["peak_pa"] > 0 and len(default["strikes"]) == 1


def test_crumple_sound_command(tmp_path):
    mesh = shell.panel(0.4, 0.3, 10)
    np.savez(tmp_path / "sheet.npz", frames=crumple.crush_frames(mesh, 0.5, 24, folds=4), faces=mesh.faces, fps=24.0)
    r = engine().crumple_sound(str(tmp_path / "sheet.npz"), "aluminium", 0.0003, str(tmp_path / "out"), tail=0.2)
    assert r["snaps"] > 50 and r["peak_pa"] > 0 and (tmp_path / "out" / "crumple_events.json").is_file()
    loud = engine().crumple_sound(str(tmp_path / "sheet.npz"), "aluminium", 0.0003, str(tmp_path / "loud"), tail=0.2,
                                  loudness=4.0)  # fmt: skip
    assert loud["vibration_j"] == pytest.approx(4 * r["vibration_j"], rel=0.25)


@pytest.mark.parametrize("call", [
    lambda e: e.panel_modes(0.0, 0.5, 0.003),
    lambda e: e.panel_modes(0.8, 0.5, 0.5),
    lambda e: e.panel_modes(0.8, 0.5, 0.003, material="cheese"),
    lambda e: e.panel_modes(0.8, 0.5, 0.003, edges="taped"),
    lambda e: e.panel_modes(0.8, 0.5, 0.003, radius=0.05),
    lambda e: e.panel_modes(0.8, 0.5, 0.003, max_modes=0),
    lambda e: e.strike_panel(0.8, 0.5, 0.003, room="cathedral"),
    lambda e: e.strike_panel(0.8, 0.5, 0.003, seconds=-1),
    lambda e: e.strike_panel(0.8, 0.5, 0.003, [{"at": [5.0, 0.0]}], max_modes=8),
    lambda e: e.strike_panel(0.8, 0.5, 0.003, [{"mass": -1}], max_modes=8),
    lambda e: e.strike_panel(0.8, 0.5, 0.003, [{"weight": 1}], max_modes=8),
    lambda e: e.strike_panel(0.8, 0.5, 0.003, [{"material": "cheese"}], max_modes=8),
    lambda e: e.crumple_sound("/no/such/file.npz"),
    lambda e: e.crumple_sound(material="cheese"),
    lambda e: e.crumple_sound(thickness=0.0),
    lambda e: e.crumple_sound(loudness=0.0),
    lambda e: e.crumple_sound(room="cathedral"),
    lambda e: e.crumple_sound(tail=-1.0),
])  # fmt: skip
def test_bad_metal_arguments_are_command_errors(call):
    from orrunfx.core.commands import CommandError

    with pytest.raises(CommandError):
        call(engine())


def test_crumple_sound_refuses_a_file_without_a_mesh(tmp_path):
    from orrunfx.core.commands import CommandError

    np.savez(tmp_path / "bad.npz", frames=np.zeros((2, 3, 3)))
    with pytest.raises(CommandError, match="faces"):
        engine().crumple_sound(str(tmp_path / "bad.npz"))
    (tmp_path / "junk.npz").write_bytes(b"not a zip")
    with pytest.raises(CommandError):
        engine().crumple_sound(str(tmp_path / "junk.npz"))

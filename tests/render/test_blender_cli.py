# SPDX-License-Identifier: GPL-3.0-or-later
"""orrunfx-blender: finding Blender and the command it runs (no Blender needed)."""

import subprocess
from pathlib import Path

import pytest

from orrunfx.render import blender


def test_env_and_path_come_first(tmp_path, monkeypatch):
    exe = tmp_path / "my-blender"
    exe.write_text("")
    monkeypatch.setattr(blender.shutil, "which", lambda name: "/usr/bin/blender")
    c = blender.candidates({"ORRUNFX_BLENDER": str(exe)}, "linux")
    assert c[:2] == [str(exe), "/usr/bin/blender"]
    assert blender.find_blender(env={"ORRUNFX_BLENDER": str(exe)}, platform="linux") == str(exe)


def test_windows_install_folders_newest_first(tmp_path, monkeypatch):
    monkeypatch.setattr(blender.shutil, "which", lambda name: None)
    for v in ("4.2", "5.3", "5.10"):
        d = tmp_path / "Blender Foundation" / f"Blender {v}"
        d.mkdir(parents=True)
        (d / "blender.exe").write_text("")
    c = blender.candidates({"ProgramFiles": str(tmp_path)}, "win32")
    assert [Path(p).parent.name for p in c[:3]] == ["Blender 5.10", "Blender 5.3", "Blender 4.2"]


def test_not_found_says_how_to_fix(monkeypatch):
    monkeypatch.setattr(blender, "candidates", lambda env=None, platform=None: ["/nope/blender"])
    with pytest.raises(FileNotFoundError, match="ORRUNFX_BLENDER"):
        blender.find_blender()
    with pytest.raises(FileNotFoundError):
        blender.find_blender("/also/missing")


def test_command_runs_the_scene_script(tmp_path):
    cache = tmp_path / "c.usda"
    cmd = blender.command("blender", str(cache), out="r/x_####", frames="1-4", samples=8, res="64x36",
                          device="CPU", blend=str(tmp_path / "s.blend"), no_render=True)  # fmt: skip
    assert cmd[:5] == ["blender", "--background", "--factory-startup", "--python", str(blender.SCENE_SCRIPT)]
    tail = cmd[cmd.index("--") + 1 :]
    assert tail[tail.index("--cache") + 1] == str(cache.resolve())
    assert tail[tail.index("--frames") + 1] == "1-4" and tail[-1] == "--no-render"
    assert blender.SCENE_SCRIPT.is_file()


def test_main_runs_blender_with_defaults(tmp_path, monkeypatch):
    cache = tmp_path / "shot.usda"
    cache.write_text("#usda 1.0\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(blender, "find_blender", lambda explicit=None: "blender")
    seen = []
    rc = blender.main([str(cache)], run=lambda cmd: seen.append(cmd) or subprocess.CompletedProcess(cmd, 0))
    assert rc == 0
    out = seen[0][seen[0].index("--out") + 1]
    assert out.endswith(str(Path("renders") / "shot_####")) and (tmp_path / "renders").is_dir()


def test_main_errors(tmp_path, monkeypatch, capsys):
    with pytest.raises(SystemExit):
        blender.main([str(tmp_path / "missing.usda")])
    cache = tmp_path / "c.usda"
    cache.write_text("")
    with pytest.raises(SystemExit):
        blender.main([str(cache), "--no-render"])  # nothing would be written
    monkeypatch.setattr(blender, "find_blender", lambda explicit=None: (_ for _ in ()).throw(FileNotFoundError("x")))
    assert blender.main([str(cache), "--out", str(tmp_path / "o_####")]) == 2
    assert "orrunfx-blender" in capsys.readouterr().err


def test_a_smoke_and_fire_folder_runs_the_pyro_script(tmp_path, monkeypatch):
    gas = tmp_path / "gas"
    gas.mkdir()
    monkeypatch.setattr(blender, "find_blender", lambda explicit=None: "blender")
    with pytest.raises(SystemExit):  # no pyro.json yet
        blender.main([str(gas)])
    (gas / "pyro.json").write_text("{}")
    monkeypatch.chdir(tmp_path)
    seen = []
    assert blender.main([str(gas)], run=lambda cmd: seen.append(cmd) or subprocess.CompletedProcess(cmd, 0)) == 0
    cmd = seen[0]
    assert cmd[cmd.index("--python") + 1] == str(blender.PYRO_SCRIPT) and blender.PYRO_SCRIPT.is_file()
    assert cmd[cmd.index("--dir") + 1] == str(gas.resolve()) and "--cache" not in cmd

"""Voice tools through the MCP engine and the orrunfx-audio CLI."""

import json

import numpy as np
import pytest
from scipy.io import wavfile

from orrunfx.agent import GROUPS
from orrunfx.audio.cli import main
from orrunfx.core.commands import COMMANDS, CommandError, Engine

from .conftest import SR, vowel


def test_registered():
    names = {"voice_fx", "voice_profiles", "voice_lines", "voice_design_reference", "voice_a2f_importer"}
    assert names <= set(COMMANDS) and names <= set(GROUPS["voice"])


def test_voice_fx(tmp_path):
    wavfile.write(tmp_path / "t.wav", SR, vowel(0.5).astype(np.float32))
    r = Engine().voice_fx(str(tmp_path / "t.wav"), str(tmp_path / "o.wav"), "small_creature")
    assert r["seconds"] == pytest.approx(0.5, abs=1e-3) and (tmp_path / "o.wav").is_file()


def test_voice_fx_errors_are_command_errors(tmp_path):
    e = Engine()
    with pytest.raises(CommandError):
        e.voice_fx(str(tmp_path / "missing.wav"), str(tmp_path / "o.wav"))
    wavfile.write(tmp_path / "t.wav", SR, vowel(0.2).astype(np.float32))
    with pytest.raises(CommandError, match="presets"):
        e.voice_fx(str(tmp_path / "t.wav"), str(tmp_path / "o.wav"), "dragon")


def test_profiles_and_actor_lines(tmp_path):
    v = tmp_path / "voices"
    v.mkdir()
    (v / "a.json").write_text(json.dumps({"name": "Hero", "kind": "actor", "fx": "radio"}))
    wavfile.write(tmp_path / "t.wav", SR, vowel(0.8).astype(np.float32))
    (tmp_path / "l.json").write_text(json.dumps([{"id": "l1", "character": "Hero", "start": 1, "take": "t.wav"}]))
    e = Engine()
    assert e.voice_profiles(str(v)) == [{"file": "a.json", "name": "Hero", "kind": "actor", "reference": None,
                                         "fx": "radio"}]
    r = e.voice_lines(str(tmp_path / "l.json"), str(v), str(tmp_path / "out"))
    assert r["timeline"] == "dialogue.otio" and r["lines"][0]["start"] == 1.0


def test_design_without_qwen_is_a_command_error(tmp_path, monkeypatch):
    import sys

    from orrunfx.audio.voice import tts

    monkeypatch.setitem(sys.modules, "qwen_tts", None)
    monkeypatch.setattr(tts, "_MODELS", {})
    with pytest.raises(CommandError, match="qwen-tts"):
        Engine().voice_design_reference("hello", "a deep voice", str(tmp_path / "r.wav"))


def test_a2f_importer_location():
    r = Engine().voice_a2f_importer()
    assert r["script"].endswith("a2f_import.py") and len(r["names"]) == 52


def test_cli(tmp_path, capsys):
    wavfile.write(tmp_path / "t.wav", SR, vowel(0.3).astype(np.float32))
    assert main(["voice-fx", str(tmp_path / "t.wav"), str(tmp_path / "o.wav"), "--chain", "growl"]) == 0
    assert "presets" in json.loads(capsys.readouterr().out)
    assert main(["voice-a2f"]) == 0
    assert len(json.loads(capsys.readouterr().out)["names"]) == 52
    assert main(["voice-profiles", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out) == []
    assert main(["voice-fx", str(tmp_path / "nope.wav"), str(tmp_path / "o.wav")]) == 2
    assert "orrunfx-audio" in capsys.readouterr().err

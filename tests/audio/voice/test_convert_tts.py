"""MeanVC subprocess wrapper (with a fake checkout) and Qwen3-TTS loading errors."""

import sys
import textwrap

import numpy as np
import pytest
from scipy.io import wavfile

from orrunfx.audio.voice import convert as CV
from orrunfx.audio.voice import tts


def fake_meanvc(root, fail=False, write=True):
    s = root / "src" / "infer"
    s.mkdir(parents=True)
    (s / "infer_ref.py").write_text(textwrap.dedent(f"""
        import argparse, shutil, sys, pathlib
        p = argparse.ArgumentParser()
        for a in ("--model-config", "--ckpt-path", "--vocoder-ckpt-path", "--source-path", "--reference-path",
                  "--output-dir", "--chunk-size", "--steps"):
            p.add_argument(a)
        a = p.parse_args()
        if {fail!r}:
            print("CUDA out of memory", file=sys.stderr); sys.exit(3)
        if {write!r}:
            shutil.copy(a.source_path, pathlib.Path(a.output_dir) / "converted_take.wav")
    """))
    return root


@pytest.fixture
def wavs(tmp_path):
    for n in ("take.wav", "ref.wav"):
        wavfile.write(tmp_path / n, 48000, np.zeros(4800, np.float32))
    return tmp_path


def test_missing_checkout_explains_setup(tmp_path, monkeypatch):
    monkeypatch.delenv("ORRUNFX_MEANVC_ROOT", raising=False)
    with pytest.raises(CV.ConvertError, match="ORRUNFX_MEANVC_ROOT"):
        CV.meanvc_root(str(tmp_path))


def test_command_points_at_the_200ms_model(tmp_path):
    cmd = CV.meanvc_command(tmp_path / "a.wav", tmp_path / "b.wav", tmp_path, tmp_path, steps=2, python="py")
    assert cmd[:2] == ["py", "src/infer/infer_ref.py"]
    assert cmd[cmd.index("--steps") + 1] == "2" and "src/ckpt/model_200ms.safetensors" in cmd


def test_convert_runs_the_checkout(wavs, tmp_path):
    root = fake_meanvc(tmp_path / "MeanVC")
    out = CV.convert(wavs / "take.wav", wavs / "ref.wav", wavs / "o" / "x.wav", root=str(root))
    assert out.is_file()


def test_convert_failure_reports_stderr(wavs, tmp_path):
    root = fake_meanvc(tmp_path / "MeanVC", fail=True)
    with pytest.raises(CV.ConvertError, match="out of memory"):
        CV.convert(wavs / "take.wav", wavs / "ref.wav", wavs / "x.wav", root=str(root))


def test_convert_with_no_output_fails(wavs, tmp_path):
    root = fake_meanvc(tmp_path / "MeanVC", write=False)
    with pytest.raises(CV.ConvertError, match="exit 0"):
        CV.convert(wavs / "take.wav", wavs / "ref.wav", wavs / "x.wav", root=str(root))


@pytest.mark.parametrize("steps", [0, 9])
def test_convert_step_limits(wavs, steps):
    with pytest.raises(CV.ConvertError, match="steps"):
        CV.convert(wavs / "take.wav", wavs / "ref.wav", wavs / "x.wav", steps=steps)


def test_convert_missing_take(wavs):
    with pytest.raises(CV.ConvertError, match="no such file"):
        CV.convert(wavs / "nope.wav", wavs / "ref.wav", wavs / "x.wav")


def test_tts_without_the_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "qwen_tts", None)
    monkeypatch.setattr(tts, "_MODELS", {})
    with pytest.raises(tts.TTSError, match="pip install qwen-tts"):
        tts.design("Hello there.", "a tired old man")


def test_tts_input_checks(tmp_path):
    with pytest.raises(tts.TTSError, match="description"):
        tts.design("Hello", "  ")
    with pytest.raises(tts.TTSError, match="reference clip"):
        tts.clone("Hello", tmp_path / "missing.wav", "hi")


def test_tts_with_a_stand_in_model(monkeypatch, tmp_path):
    class M:
        def generate_voice_design(self, text, language, instruct):
            return [np.ones(10)], 24000

        def generate_voice_clone(self, text, language, ref_audio, ref_text):
            return np.ones((1, 12)), 24000

    monkeypatch.setattr(tts, "_MODELS", {tts.DESIGN_MODEL: M(), tts.CLONE_MODEL: M()})
    x, sr = tts.design("a", "b")
    assert x.shape == (10,) and sr == 24000
    (tmp_path / "r.wav").write_bytes(b"")
    x, sr = tts.clone("a", tmp_path / "r.wav", "b")
    assert x.shape == (12,)

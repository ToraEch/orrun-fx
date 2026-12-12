"""Voice converters (Humaneness, MeanVC) as subprocesses with fake model folders, and Qwen3-TTS loading errors."""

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
            wav_dir = pathlib.Path(a.output_dir + "_wav")  # where MeanVC's infer_ref.py really writes audio
            wav_dir.mkdir(parents=True, exist_ok=True)
            pathlib.Path(a.output_dir).mkdir(parents=True, exist_ok=True)
            shutil.copy(a.source_path, wav_dir / "take.wav")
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
    out = CV.convert(wavs / "take.wav", wavs / "ref.wav", wavs / "o" / "x.wav", root=str(root), engine_name="meanvc")
    assert out.is_file()


def test_convert_failure_reports_stderr(wavs, tmp_path):
    root = fake_meanvc(tmp_path / "MeanVC", fail=True)
    with pytest.raises(CV.ConvertError, match="out of memory"):
        CV.convert(wavs / "take.wav", wavs / "ref.wav", wavs / "x.wav", root=str(root), engine_name="meanvc")


def test_convert_with_no_output_fails(wavs, tmp_path):
    root = fake_meanvc(tmp_path / "MeanVC", write=False)
    with pytest.raises(CV.ConvertError, match="exit 0"):
        CV.convert(wavs / "take.wav", wavs / "ref.wav", wavs / "x.wav", root=str(root), engine_name="meanvc")


@pytest.mark.parametrize("steps", [0, 9])
def test_convert_step_limits(wavs, steps):
    with pytest.raises(CV.ConvertError, match="steps"):
        CV.convert(wavs / "take.wav", wavs / "ref.wav", wavs / "x.wav", steps=steps, engine_name="meanvc")


def fake_humaneness(folder, fail=False, write=True):
    folder.mkdir(parents=True)
    (folder / "model.safetensors").write_bytes(b"x")
    (folder / "infer.py").write_text(textwrap.dedent(f"""
        import argparse, json, pathlib, sys
        import numpy as np
        from scipy.io import wavfile
        p = argparse.ArgumentParser()
        for a in ("--model-dir", "--source", "--target", "--output", "--seed", "--flow-steps"):
            p.add_argument(a)
        a = p.parse_args()
        if {fail!r}:
            print("RuntimeError: CUDA error", file=sys.stderr); sys.exit(2)
        sr_s, s = wavfile.read(a.source)
        sr_t, t = wavfile.read(a.target)
        pathlib.Path(a.output + ".json").write_text(json.dumps({{
            "source_shape": list(s.shape), "target_shape": list(t.shape), "sr_t": sr_t, "seed": a.seed,
            "steps": a.flow_steps, "model_dir": a.model_dir}}))
        if {write!r}:
            wavfile.write(a.output, 24000, np.zeros(int(len(s) / sr_s * 24000), np.float32))
    """))
    return folder


def humaneness_job(tmp_path, take_s=4.0, ref_s=14.0, channels=2, **kw):
    folder = fake_humaneness(tmp_path / "hvc", **kw)
    n = lambda s: np.zeros((int(s * 48000), channels), np.float32) if channels > 1 else np.zeros(int(s * 48000), np.float32)  # noqa: E731
    wavfile.write(tmp_path / "take.wav", 48000, n(take_s))
    wavfile.write(tmp_path / "ref.wav", 48000, n(ref_s))
    return folder


def test_humaneness_is_the_default_engine(monkeypatch):
    monkeypatch.delenv("ORRUNFX_VC_ENGINE", raising=False)
    assert CV.engine() == "humaneness"
    monkeypatch.setenv("ORRUNFX_VC_ENGINE", "MeanVC")
    assert CV.engine() == "meanvc"
    with pytest.raises(CV.ConvertError, match="unknown voice converter"):
        CV.engine("rvc")


def test_humaneness_runs_mono_with_the_reference_cut_to_10_s(tmp_path, monkeypatch):
    monkeypatch.setenv("ORRUNFX_HUMANENESS_PYTHON", sys.executable)
    folder = humaneness_job(tmp_path)
    out = CV.convert(tmp_path / "take.wav", tmp_path / "ref.wav", tmp_path / "o" / "x.wav", root=str(folder))
    sr, y = wavfile.read(out)
    assert sr == 24000 and abs(len(y) - 4 * 24000) < 10
    assert not list(tmp_path.rglob("*.wav.json"))  # the job's temp folder is cleaned up
    cmd = CV.humaneness_command(tmp_path / "s.wav", tmp_path / "t.wav", tmp_path / "o.wav", folder, python="py")
    assert cmd[:2] == ["py", str(folder / "infer.py")]
    assert cmd[cmd.index("--seed") + 1] == str(CV.HUMANENESS_SEED) and cmd[cmd.index("--flow-steps") + 1] == "10"


def test_humaneness_sees_mono_clips(tmp_path, monkeypatch):
    """Check what the converter is handed: mono source, reference no longer than 10 s."""
    import json

    monkeypatch.setenv("ORRUNFX_HUMANENESS_PYTHON", sys.executable)
    folder = humaneness_job(tmp_path, write=False)
    real = CV.subprocess.run
    seen = {}

    def spy(cmd, **kw):
        r = real(cmd, **kw)
        seen.update(json.loads(open(cmd[cmd.index("--output") + 1] + ".json").read()))
        return r

    monkeypatch.setattr(CV.subprocess, "run", spy)
    with pytest.raises(CV.ConvertError, match="exit 0"):
        CV.convert(tmp_path / "take.wav", tmp_path / "ref.wav", tmp_path / "x.wav", root=str(folder))
    assert seen["source_shape"] == [4 * 48000] and seen["target_shape"] == [10 * 48000]
    assert seen["seed"] == str(CV.HUMANENESS_SEED) and seen["steps"] == "10"


def test_humaneness_failure_reports_stderr(tmp_path, monkeypatch):
    monkeypatch.setenv("ORRUNFX_HUMANENESS_PYTHON", sys.executable)
    folder = humaneness_job(tmp_path, fail=True)
    with pytest.raises(CV.ConvertError, match="CUDA error"):
        CV.convert(tmp_path / "take.wav", tmp_path / "ref.wav", tmp_path / "x.wav", root=str(folder))


@pytest.mark.parametrize("take_s, ref_s, msg", [(0.5, 6, "at least 1"), (31, 6, "split the take"),
                                                (4, 0.5, "reference ref.wav is 0.5 s")])
def test_humaneness_length_limits(tmp_path, monkeypatch, take_s, ref_s, msg):
    monkeypatch.setenv("ORRUNFX_HUMANENESS_PYTHON", sys.executable)
    folder = humaneness_job(tmp_path, take_s=take_s, ref_s=ref_s, channels=1)
    with pytest.raises(CV.ConvertError, match=msg):
        CV.convert(tmp_path / "take.wav", tmp_path / "ref.wav", tmp_path / "x.wav", root=str(folder))


def test_humaneness_missing_says_how_to_install(tmp_path, monkeypatch):
    monkeypatch.delenv("ORRUNFX_HUMANENESS_DIR", raising=False)
    humaneness_job(tmp_path)
    with pytest.raises(CV.ConvertError, match="hf download laion/Humaneness-Voice-Converter"):
        CV.convert(tmp_path / "take.wav", tmp_path / "ref.wav", tmp_path / "x.wav", root=str(tmp_path / "nope"))
    with pytest.raises(CV.ConvertError, match="steps must be 1 to 50"):
        CV.convert(tmp_path / "take.wav", tmp_path / "ref.wav", tmp_path / "x.wav", root=str(tmp_path / "hvc"),
                   steps=0)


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


def test_tts_in_its_own_environment(tmp_path, monkeypatch):
    """ORRUNFX_TTS_PYTHON runs Qwen3-TTS as a subprocess (it can't share an environment with Stable Audio 3)."""
    fake = tmp_path / "fakepkgs" / "qwen_tts"
    fake.mkdir(parents=True)
    (fake / "__init__.py").write_text(textwrap.dedent("""
        import numpy as np
        class Qwen3TTSModel:
            @classmethod
            def from_pretrained(cls, name, **kw):
                return cls()
            def generate_voice_design(self, text, language, instruct):
                return [np.full(2400, 0.25, np.float32)], 24000
            def generate_voice_clone(self, text, language, ref_audio, ref_text):
                assert ref_audio.endswith("r.wav")
                return [np.full(1200, 0.5, np.float32)], 24000
    """))
    monkeypatch.setenv("ORRUNFX_TTS_PYTHON", sys.executable)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "fakepkgs"))
    x, sr = tts.design("Hello.", "a calm voice")
    assert sr == 24000 and x.shape == (2400,) and abs(float(x[0]) - 0.25) < 1e-3
    wavfile.write(tmp_path / "r.wav", 24000, np.zeros(100, np.float32))
    x, sr = tts.clone("Hello.", tmp_path / "r.wav", "hi")
    assert x.shape == (1200,)


def test_tts_subprocess_failure_is_reported(monkeypatch, tmp_path):
    monkeypatch.setenv("ORRUNFX_TTS_PYTHON", sys.executable)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))  # no qwen_tts there
    monkeypatch.setitem(sys.modules, "qwen_tts", None)
    with pytest.raises(tts.TTSError, match="failed in"):
        tts.design("Hello.", "a calm voice")

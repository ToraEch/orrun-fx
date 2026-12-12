"""Home-recorded dialogue cleanup: rumble, steady noise, harsh esses; timing kept; profiles and commands."""

import json

import numpy as np
import pytest
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

from orrunfx.audio.voice import cleanup as C
from orrunfx.audio.voice import lines as L
from orrunfx.audio.voice.cleanup import CleanupError
from orrunfx.audio.voice.lines import LineError, VoiceProfile
from orrunfx.core.commands import CommandError, Engine

from .conftest import SR, vowel

T = np.arange(2 * SR) / SR


def take(noise=0.01, seed=0):
    """Half a second of room, a second of voice, half a second of room, with fan hiss and a whine."""
    rng = np.random.default_rng(seed)
    x = np.concatenate([np.zeros(SR // 2), vowel(1.0), np.zeros(SR // 2)])
    n = noise * rng.standard_normal(len(x)) + noise / 2 * np.sin(2 * np.pi * 1200 * T[: len(x)])
    return x, n


def rms_db(y):
    return 20 * np.log10(np.sqrt(np.mean(np.square(y))) + 1e-12)


GAP = slice(2000, SR // 2 - 3000)
VOICE = slice(SR // 2 + 3000, SR + SR // 2 - 3000)


@pytest.mark.parametrize("db", [6, 12, 20])
def test_noise_in_the_gaps_goes_down_by_about_what_was_asked(db):
    x, n = take()
    y = C.clean(x + n, SR, {"denoise_db": db, "deess": 0, "highpass": 0})[0]
    drop = rms_db((x + n)[GAP]) - rms_db(y[GAP])
    assert 0.6 * db <= drop <= db + 1.5


def test_the_voice_is_left_alone():
    x, n = take()
    y = C.clean(x + n, SR, {"denoise_db": 12, "deess": 0, "highpass": 0})[0]
    assert rms_db(y[VOICE]) == pytest.approx(rms_db((x + n)[VOICE]), abs=0.5)
    err = rms_db(y[VOICE] - x[VOICE]) - rms_db(x[VOICE])
    assert err < -20  # the cleaned voice is still within 20 dB of the clean original
    assert np.corrcoef(y[VOICE], x[VOICE])[0, 1] > 0.99


def test_measure_reports_better_snr():
    x, n = take()
    before, after = C.measure(x + n, SR), C.measure(C.clean(x + n, SR), SR)
    assert after["snr_db"] > before["snr_db"] + 8
    assert after["speech_dbfs"] == pytest.approx(before["speech_dbfs"], abs=0.5)
    assert C.measure(np.zeros(100), SR) == {"noise_dbfs": None, "speech_dbfs": None, "snr_db": None}


def test_a_room_tone_recording_measures_the_noise(tmp_path):
    """A take with no gaps at all: the noise has to come from a separate room tone recording."""
    rng = np.random.default_rng(3)
    voice = vowel(2.0)
    n = 0.01 * rng.standard_normal(len(voice))
    room = 0.01 * np.random.default_rng(4).standard_normal(SR)
    with_rt = C.clean(voice + n, SR, {"deess": 0, "highpass": 0, "room_tone": "rt.wav"}, base=_write(room, tmp_path))[0]
    f = np.fft.rfftfreq(len(voice), 1 / SR)
    band = (f > 6000) & (f < 15000)  # above the vowel: only hiss lives here
    e = lambda y: np.sum(np.abs(np.fft.rfft(y))[band] ** 2)  # noqa: E731
    assert e(with_rt) < 0.3 * e(voice + n)
    vb = (f > 300) & (f < 3000)
    assert np.sum(np.abs(np.fft.rfft(with_rt))[vb] ** 2) > 0.9 * np.sum(np.abs(np.fft.rfft(voice))[vb] ** 2)


def _write(room, d):
    wavfile.write(d / "rt.wav", 44100, np.interp(np.arange(0, len(room), SR / 44100), np.arange(len(room)),
                                                 room).astype(np.float32))
    return d


def test_highpass_takes_out_rumble_only():
    x, _ = take(0)
    rumble = 0.2 * np.sin(2 * np.pi * 25 * T[: len(x)])
    y = C.clean(x + rumble, SR, {"denoise_db": 0, "deess": 0, "highpass": 70})[0]
    assert rms_db(y[GAP]) < rms_db(rumble[GAP]) - 30
    assert rms_db(y[VOICE]) == pytest.approx(rms_db(x[VOICE]), abs=1.0)


def test_deess_turns_down_sharp_esses_not_vowels():
    rng = np.random.default_rng(7)
    s = sosfilt(butter(4, [5500, 9000], btype="band", fs=SR, output="sos"), rng.standard_normal(SR // 4))
    s = 0.5 * s / np.abs(s).max()
    v = vowel(0.5)
    x = np.concatenate([v, s, v])
    y = C.clean(x, SR, {"denoise_db": 0, "highpass": 0, "deess": 0.8})[0]
    ess = slice(len(v) + 1500, len(v) + len(s) - 1500)
    assert rms_db(y[ess]) < rms_db(x[ess]) - 4
    vow = slice(1500, len(v) - 1500)
    assert rms_db(y[vow]) == pytest.approx(rms_db(x[vow]), abs=0.3)
    off = C.clean(x, SR, {"denoise_db": 0, "highpass": 0, "deess": 0})[0]
    assert np.allclose(off, x)


def test_timing_and_shape_are_kept():
    x, n = take()
    stereo = np.stack([x + n, 0.5 * (x + n)])
    y = C.clean(stereo, SR)
    assert y.shape == stereo.shape and np.isfinite(y).all()
    on = lambda z: int(np.argmax(np.abs(z) > 0.1))  # noqa: E731
    assert abs(on(y[0]) - on(x)) < 48  # under a millisecond
    assert C.clean(np.zeros((1, 0)), SR).shape == (1, 0)
    assert C.clean(np.zeros(10), SR).shape == (1, 10)  # too short to filter: comes back unharmed
    silent = C.clean(np.zeros(SR), SR)
    assert np.allclose(silent, 0)


def test_off_means_untouched():
    x, n = take()
    assert np.array_equal(C.clean(x + n, SR, False)[0], x + n)
    assert np.array_equal(C.clean(x + n, SR, None)[0], x + n)


@pytest.mark.parametrize("spec, msg", [
    ("yes", "true, false or an object"),
    ({"denoise": 3}, "unknown keys"),
    ({"highpass": 10}, "highpass"),
    ({"highpass": 500}, "highpass"),
    ({"denoise_db": 40}, "denoise_db"),
    ({"deess": -1}, "deess"),
    ({"deess": "lots"}, "numbers"),
])
def test_bad_settings(spec, msg):
    with pytest.raises(CleanupError, match=msg):
        C.settings(spec)


def test_missing_or_short_room_tone(tmp_path):
    with pytest.raises(CleanupError, match="no room tone"):
        C.clean(vowel(0.3), SR, {"room_tone": "nope.wav"}, base=tmp_path)
    wavfile.write(tmp_path / "rt.wav", SR, np.zeros(1000, np.float32))
    with pytest.raises(CleanupError, match="too short"):
        C.clean(vowel(0.3), SR, {"room_tone": "rt.wav"}, base=tmp_path)


# -- in voice profiles and the line sheet ----------------------------------------------------------------------------
def test_profile_cleanup_runs_before_conversion(tmp_path):
    x, n = take()
    wavfile.write(tmp_path / "t.wav", SR, (x + n).astype(np.float32))
    seen = []

    def conv(src, ref, out):
        sr, y = wavfile.read(src)
        seen.append((src.name, C.measure(y.astype(np.float64), sr)["snr_db"]))
        wavfile.write(out, sr, y)
        return out

    (tmp_path / "ref.wav").write_bytes((tmp_path / "t.wav").read_bytes())
    v = VoiceProfile("Beast", "creature", reference="ref.wav", cleanup=True, folder=tmp_path)
    v.check()
    work = tmp_path / "w"
    work.mkdir()
    L.process_line(L.Line("a1", "Beast", 0.0, str(tmp_path / "t.wav")), v, work, converter=conv)
    assert seen[0][0] == "a1.clean.wav" and seen[0][1] > C.measure(x + n, SR)["snr_db"] + 8


def test_profile_cleanup_setting_checked(tmp_path):
    p = tmp_path / "hero.json"
    p.write_text(json.dumps({"name": "Hero", "kind": "actor", "cleanup": {"denoise_db": 99}}))
    with pytest.raises(LineError, match="Hero: cleanup: denoise_db"):
        VoiceProfile.load(p)
    p.write_text(json.dumps({"name": "Hero", "kind": "actor", "cleanup": {"denoise_db": 9}}))
    assert VoiceProfile.load(p).cleanup == {"denoise_db": 9}


def test_voice_clean_command(tmp_path):
    x, n = take()
    wavfile.write(tmp_path / "t.wav", SR, (x + n).astype(np.float32))
    r = Engine().voice_clean(str(tmp_path / "t.wav"), str(tmp_path / "c.wav"), denoise_db=15)
    assert r["after"]["snr_db"] > r["before"]["snr_db"] + 8
    sr, y = wavfile.read(tmp_path / "c.wav")
    assert sr == SR and len(y) == len(x)
    with pytest.raises(CommandError, match="no such file"):
        Engine().voice_clean(str(tmp_path / "none.wav"), str(tmp_path / "c2.wav"))

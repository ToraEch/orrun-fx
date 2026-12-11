# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
import pytest

from orrunfx.audio import wav


@pytest.mark.parametrize("bits,tol", [("float", 1e-7), (24, 2 / 2**23), (16, 2 / 2**15)])
@pytest.mark.parametrize("channels", [1, 2, 6])
def test_round_trip(tmp_path, bits, tol, channels):
    rng = np.random.default_rng(1)
    x = rng.uniform(-0.99, 0.99, (1001, channels))
    p = wav.write(tmp_path / "a.wav", x, 48_000, bits)
    y, rate = wav.read(p)
    assert rate == 48_000 and y.shape == x.shape
    assert np.abs(y - x).max() < tol


def test_mono_is_one_channel_and_float_does_not_clip(tmp_path):
    x = np.linspace(-5, 5, 11)
    y, _ = wav.read(wav.write(tmp_path / "m.wav", x))
    assert y.shape == (11, 1) and y.max() == pytest.approx(5.0)


def test_pcm_clips_instead_of_wrapping(tmp_path):
    y, _ = wav.read(wav.write(tmp_path / "c.wav", [2.0, -2.0], bits=24))
    assert y[:, 0].tolist() == pytest.approx([1.0, -1.0])


def test_scipy_reads_our_files(tmp_path):
    from scipy.io import wavfile

    for bits in ("float", 16):
        p = wav.write(tmp_path / f"s{bits}.wav", np.zeros(7) + 0.5, 44_100, bits)
        rate, data = wavfile.read(p)
        assert rate == 44_100 and len(data) == 7


@pytest.mark.parametrize("bad", [[np.nan], [np.inf], np.zeros((2, 2, 2))])
def test_rejects_bad_samples(tmp_path, bad):
    with pytest.raises(ValueError):
        wav.write(tmp_path / "x.wav", bad)


def test_rejects_bad_settings_and_files(tmp_path):
    with pytest.raises(ValueError):
        wav.write(tmp_path / "x.wav", [0.0], rate=0)
    with pytest.raises(ValueError):
        wav.write(tmp_path / "x.wav", [0.0], bits=8)
    (tmp_path / "junk.wav").write_bytes(b"not a wav at all")
    with pytest.raises(ValueError):
        wav.read(tmp_path / "junk.wav")


def test_write_is_atomic_and_leaves_no_temp(tmp_path):
    wav.write(tmp_path / "a.wav", [0.1, 0.2, 0.3], bits=24)  # odd data size: padded chunk
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.wav"]
    y, _ = wav.read(tmp_path / "a.wav")
    assert len(y) == 3

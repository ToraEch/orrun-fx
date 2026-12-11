# SPDX-License-Identifier: GPL-3.0-or-later
"""The ObjectFolder Real tuning pipeline on a small synthetic archive laid out like the real one."""

import io
import json
import tarfile
import wave

import numpy as np
import pytest

from orrunfx.audio.modal import materials, objectfolder

RATE = 48_000


def wav_bytes(x):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    return buf.getvalue()


def struck(mat, f0s, seed):
    m = materials.acoustic(mat)
    t = np.arange(RATE) / RATE
    rng = np.random.default_rng(seed)
    x = np.zeros_like(t)
    for k, f in enumerate(f0s):
        w = 2 * np.pi * f
        x += (
            (0.5 / (k + 1))
            * np.exp(-m.damping_ratio(w) * w * t)
            * np.sin(w * t + rng.random())
        )
    x = np.concatenate([np.zeros(RATE // 20), x]) * 0.5
    return x + 1e-5 * rng.standard_normal(len(x))


def archive(objects):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for obj, mat, freqs in objects:
            for pt in range(3):
                for name, data in ((f"{obj}/audio/{pt}/mic.wav", wav_bytes(struck(mat, freqs, 10 * obj + pt))),
                                   (f"{obj}/audio/{pt}/cam/depth/0.5.png", b"\x89PNG not audio"),
                                   (f"{obj}/audio/{pt}/Force.wav", wav_bytes(np.zeros(100)))):  # fmt: skip
                    info = tarfile.TarInfo(name)
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))
    buf.seek(0)
    return buf


def test_object_list_covers_all_100_with_library_materials():
    assert sorted(objectfolder.OBJECT_MATERIAL) == list(range(1, 101))
    assert set(objectfolder.OBJECT_MATERIAL.values()) <= set(materials.MATERIALS)
    assert (
        objectfolder.OBJECT_MATERIAL[37] == "steel"
        and objectfolder.OBJECT_MATERIAL[5] == "wood"
    )


def test_extract_streams_only_microphone_recordings_and_fit_recovers_the_damping(
    tmp_path,
):
    # objects 6 (glass) and 5 (wood), struck with the library's own damping
    stream = archive(
        [
            (6, "glass", [700.0, 1900.0, 3700.0, 6100.0]),
            (5, "wood", [400.0, 1100.0, 2300.0, 4200.0]),
        ]
    )
    rows = objectfolder.extract(stream, per_object=2)
    assert {r["object"] for r in rows} == {5, 6} and {r["point"] for r in rows} <= {
        0,
        1,
    }
    result = objectfolder.fit(rows)
    for mat in ("glass", "wood"):
        assert result[mat]["recordings"] == 2 and result[mat]["partials"] >= 4
        assert result[mat]["library_decay_ratio"] == pytest.approx(1.0, rel=0.25)
    # the command line writes and reads the same rows
    path = tmp_path / "rows.json"
    path.write_text(json.dumps(rows))
    assert objectfolder.main(["fit", str(path), "--notices"]) == 0


def test_read_wav_refuses_other_widths():
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(RATE)
        w.writeframes(b"\x80" * 10)
    with pytest.raises(ValueError):
        objectfolder.read_wav(buf.getvalue())


def test_extract_stops_at_its_time_limit_and_keeps_what_it_read():
    stream = archive([(6, "glass", [700.0, 1900.0]), (5, "wood", [400.0, 1100.0])])
    ticks = iter(range(0, 10_000, 10))  # every look at the clock is 10 s later
    rows = objectfolder.extract(stream, per_object=3, max_seconds=35, clock=lambda: next(ticks))
    assert 0 < len({(r["object"], r["point"]) for r in rows}) < 6

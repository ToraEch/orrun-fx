"""Blind listening pack for ear tuning: shuffled letters, one gain per guess, picks turned into values."""

import json

import numpy as np
import pytest

from orrunfx.audio import wav
from orrunfx.audio.modal import bridge, crumple, listening
from orrunfx.audio.modal.bubbles import EntrainmentSettings


@pytest.fixture(scope="module")
def packed(tmp_path_factory):
    out = tmp_path_factory.mktemp("pack")
    return out, listening.pack(out, quick=True)


def test_every_guess_has_shuffled_letters_and_its_current_value(packed):
    out, key = packed
    assert set(key) == {g.name for g in listening.GUESSES}
    for g in listening.GUESSES:
        k = key[g.name]
        assert sorted(k["letters"].values(), key=str) == sorted(g.values, key=str)
        assert k["current"] in g.values
        for letter in k["letters"]:
            assert (out / g.name / f"{letter}.wav").is_file()
    # the defaults the pack calls current are the library's
    assert key["crumple_loudness"]["current"] == crumple.CrumpleSettings().acoustic_fraction
    assert key["snap_range"]["current"] == crumple.CrumpleSettings().energy_range
    assert key["snap_exponent"]["current"] == crumple.CrumpleSettings().exponent
    assert key["bubble_rate"]["current"] == EntrainmentSettings().rate
    # with this many guesses, some letter A is not the current value: the order really is shuffled
    assert any(k["letters"]["A"] != k["current"] for k in key.values())
    assert json.loads((out / "key.json").read_text()) == json.loads(json.dumps(key))
    text = (out / "README.md").read_text()
    assert all(g.name in text for g in listening.GUESSES) and "hull_strike_level" in text


def test_clips_of_one_guess_share_one_gain(packed):
    out, key = packed
    for name, k in key.items():
        peaks = {L: float(np.abs(wav.read(out / name / f"{L}.wav")[0]).max()) for L in k["letters"]}
        assert max(peaks.values()) == pytest.approx(10 ** (-1 / 20), abs=2e-3)  # the loudest is at -1 dBFS
        # the others keep their true level relative to it (room tails make it approximate)
        by_value = dict(zip(listening.GUESSES[[g.name for g in listening.GUESSES].index(name)].values, k["peaks_pa"]))
        loud = max(by_value.values())
        for L, v in k["letters"].items():
            if by_value[v] > 0:
                assert peaks[L] / max(peaks.values()) == pytest.approx(by_value[v] / loud, rel=0.5, abs=0.02)


def test_more_acoustic_work_is_louder_and_more_bubbles_are_more_bubbles(packed):
    _, key = packed
    loud = dict(zip(listening.GUESSES[0].values, key["crumple_loudness"]["peaks_pa"]))
    assert loud[0.003] < loud[0.01] < loud[0.03]
    w1, _ = bridge.liquid_sound(listening.folding_pool(), settings=EntrainmentSettings(rate=1000.0))
    w4, _ = bridge.liquid_sound(listening.folding_pool(), settings=EntrainmentSettings(rate=4000.0))
    assert 2.5 < len(w4) / max(len(w1), 1) < 5.5


def test_answer_turns_letters_into_values(packed):
    _, key = packed
    k = key["snap_range"]
    current_letter = next(L for L, v in k["letters"].items() if v == k["current"])
    other = next(L for L in k["letters"] if L != current_letter)
    e = key["snap_exponent"]
    same = next(L for L, v in e["letters"].items() if v == e["current"])
    got = listening.answer(key, {"snap_range": other.lower(), "crumple_loudness": "none",
                                 "snap_exponent": same})  # fmt: skip
    assert got["snap_range"] == {"setting": k["setting"], "value": k["letters"][other], "changed": True}
    assert got["crumple_loudness"]["changed"] is False
    assert got["snap_exponent"]["changed"] is False
    with pytest.raises(ValueError, match="pick one of"):
        listening.answer(key, {"snap_range": "Z"})
    with pytest.raises(KeyError):
        listening.answer(key, {"made_up": "A"})


def test_cli(tmp_path, capsys):
    assert listening.main(["pack", str(tmp_path), "--quick", "--only", "loose_sheet_two_sided"]) == 0
    made = {p.name for p in tmp_path.iterdir() if p.is_dir()} & {g.name for g in listening.GUESSES}
    assert made == {"loose_sheet_two_sided"}
    capsys.readouterr()
    assert listening.main(["answer", str(tmp_path), "loose_sheet_two_sided=A"]) == 0
    assert '"loose_sheet_two_sided"' in capsys.readouterr().out
    assert listening.main(["answer", str(tmp_path), "loose_sheet_two_sided=Q"]) == 2
    assert listening.main(["answer", str(tmp_path / "missing"), "x=A"]) == 2


def test_texture_counts_clicks_and_tells_crackle_from_rustle():
    from orrunfx.audio.modal import texture

    rate = 48_000
    rng = np.random.default_rng(0)
    rustle = rng.normal(0, 0.01, 2 * rate)
    times = np.sort(rng.uniform(0.05, 1.95, 80))
    crackle = rustle.copy()
    for t in times:
        i = int(t * rate)
        crackle[i : i + 24] += rng.choice([-1, 1]) * 0.5 * np.hanning(24)
    got = texture.clicks(crackle, rate)
    assert 60 <= len(got) <= 85  # a few land within the minimum gap of another
    assert np.min(np.abs(got[:, None] - times[None, :]), axis=1).max() < 0.002
    a, b = texture.analyse(crackle, rate), texture.analyse(rustle, rate)
    assert a["clicks"] > 10 * max(b["clicks"], 1)
    assert a["click_energy_share"] > 0.3 > b["click_energy_share"]
    assert set(a["octave_db"]) == {str(c) for c in texture.BANDS} and max(a["octave_db"].values()) == 0

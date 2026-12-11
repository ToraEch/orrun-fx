# SPDX-License-Identifier: GPL-3.0-or-later
"""Phase 2: contact damping, driven modes (friction), the contact click, the floor, the room."""

import numpy as np
import pytest

from orrunfx.audio import wav
from orrunfx.audio.events import EventList
from orrunfx.audio.modal import materials, model, reference, room, synth, tetmesh
from orrunfx.audio.modal.render import SoundSettings, simulate_and_render
from orrunfx.scene.scene import RigidBox, Scene, Settings

RATE = 48_000
STEEL = materials.acoustic("steel")
FAST = dict(floor_cells=6, floor_modes=12, max_modes=24)


@pytest.fixture(scope="module")
def bar():
    return model.compute(tetmesh.box((0.15, 0.015, 0.015), cells=(20, 2, 2)), STEEL, max_modes=12)


def one_mode(m, k=0):
    return model.ModalModel(m.material, m.frequencies[k : k + 1], m.damping[k : k + 1], m.shapes[:, k : k + 1],
                            m.surface_points, m.surface_normals, m.mass, m.centroid, m.size)  # fmt: skip


# -- contact damping ---------------------------------------------------------------


def test_contact_decay_marks_only_the_touching_samples():
    d = synth.contact_decay([(0.01, 0.02), (0.5, 9.0)], 4800, RATE, 100.0)
    k = np.float32(np.exp(-100.0 / RATE))
    assert np.all(d[:480] == 1) and np.all(d[480:960] == k) and np.all(d[960:] == 1)
    assert np.all(synth.contact_decay([(0, 1)], 100, RATE, 0.0) == 1)


def test_ring_dies_faster_while_in_contact_and_rings_on_in_flight(bar):
    m = one_mode(bar)
    n = RATE // 2
    hit = [synth.Hit(0.0, np.array([1.0]))]
    free = synth.ring(m, hit, n, RATE)
    held = synth.ring(m, hit, n, RATE, decay=synth.contact_decay([(0.1, 0.2)], n, RATE, 50.0))

    def level(x, t0):
        i = int(t0 * RATE)
        return np.abs(x[i : i + 480]).max()

    assert level(held, 0.05) == pytest.approx(level(free, 0.05), rel=1e-4)  # before the contact: identical
    assert level(held, 0.3) / level(free, 0.3) == pytest.approx(np.exp(-50.0 * 0.1), rel=0.02)  # lost exactly 0.1 s x 50/s
    with pytest.raises(ValueError):
        synth.ring(m, hit, n, RATE, decay=np.ones(10, dtype=np.float32))


# -- driven modes --------------------------------------------------------------------


def test_one_sample_of_force_is_an_impulse(bar):
    n, i = 4800, 100
    f = np.zeros(n, dtype=np.float32)
    f[i] = 3.0
    gains = synth.excitation(bar, bar.surface_points[4], (0, 0, 1), 1.0)
    driven = synth.ring(bar, [], n, RATE, drives=[synth.Drive(f, gains)])
    struck = synth.ring(bar, [synth.Hit(i / RATE, gains * 3.0 / RATE)], n, RATE)
    assert np.abs(driven - struck).max() <= 1e-4 * np.abs(struck).max()
    with pytest.raises(ValueError):
        synth.ring(bar, [], n, RATE, drives=[synth.Drive(np.ones(10, dtype=np.float32), gains)])


def test_steady_force_at_resonance_reaches_the_textbook_amplitude(bar):
    m = one_mode(bar)
    w, xi = m.omega[0], m.damping[0]
    n = int(RATE * min(6.0 / (xi * w), 4.0))
    t = np.arange(n) / RATE
    out = synth.ring(m, [], n, RATE, drives=[synth.Drive(np.sin(w * t).astype(np.float32), np.array([1.0]))])
    weight = synth.radiation_weights(m)[0]
    # a unit modal force at resonance: displacement amplitude 1 / (2 xi w^2)
    assert np.abs(out[-RATE // 50 :]).max() / weight == pytest.approx(1.0 / (2 * xi * w * w), rel=0.03)


# -- friction ------------------------------------------------------------------------------


def test_surface_profile_is_unit_rms_and_smoothing_makes_it_rumble():
    rough, smooth = synth.surface_profile(0), synth.surface_profile(0, smooth=0.004)
    assert rough.std() == pytest.approx(1.0, rel=1e-3) and smooth.std() == pytest.approx(1.0, rel=1e-3)

    def centroid(h):
        p = np.abs(np.fft.rfft(h)) ** 2
        return (p * np.arange(len(p))).sum() / p.sum()

    assert centroid(smooth) < 0.3 * centroid(rough)
    assert not np.array_equal(synth.surface_profile(0), synth.surface_profile(1))


def test_friction_force_follows_the_track():
    n = RATE
    f = synth.friction_force([0.2, 0.6], [1.0, 1.0], [10.0, 10.0], n, RATE, roughness=0.1)
    assert not f[: int(0.2 * RATE)].any() and not f[int(0.6 * RATE) + 1 :].any()
    assert f.std() > 0 and abs(f[int(0.2 * RATE)]) < 1e-6  # fades in from nothing
    mid = slice(int(0.3 * RATE), int(0.5 * RATE))
    assert f[mid].std() == pytest.approx(1.0, rel=0.5)  # roughness x force x a unit-rms surface
    double = synth.friction_force([0.2, 0.6], [1.0, 1.0], [20.0, 20.0], n, RATE, roughness=0.1)
    assert np.allclose(double, 2 * f, atol=1e-6)

    def centroid(x):
        p = np.abs(np.fft.rfft(x)) ** 2
        return (p * np.fft.rfftfreq(len(x), 1 / RATE)).sum() / p.sum()

    fast = synth.friction_force([0.2, 0.6], [4.0, 4.0], [10.0, 10.0], n, RATE)
    assert centroid(fast[mid]) > 1.5 * centroid(f[mid])  # dragging faster sounds higher
    assert not synth.friction_force([], [], [], n).any()
    assert not synth.friction_force([5.0, 6.0], [1, 1], [1, 1], n).any()  # after the clip ends


# -- click -----------------------------------------------------------------------------------


def test_click_is_a_short_balanced_pulse_at_the_hit():
    i0, p = synth.click(1.0, 0.5, 0.03, 2e-4, RATE, 0.1)
    assert i0 == int(0.1 * RATE) and 4 <= len(p) < 100 and np.abs(p).max() > 0
    assert abs(p.sum()) < 0.05 * np.abs(p).sum()  # push then pull: no net pressure
    _, p2 = synth.click(2.0, 0.5, 0.03, 2e-4, RATE, 0.1)
    assert np.allclose(p2, 2 * p, rtol=1e-5)
    assert len(synth.click(0.0, 0.5, 0.03, 2e-4, RATE, 0.1)[1]) == 0
    assert len(synth.click(1.0, 0.0, 0.03, 2e-4, RATE, 0.1)[1]) == 0
    i0, p = synth.click(1.0, 0.5, 0.03, 2e-4, 4810, 0.1)  # runs off the end of the clip: cut, not wrapped
    assert i0 + len(p) <= 4810


def test_click_is_for_stiff_bodies_and_fades_for_bendy_ones():
    args = (1.0, 0.5, 0.03, 2e-4, RATE, 0.1)
    full = np.abs(synth.click(*args)[1]).max()
    stiff = np.abs(synth.click(*args, lowest_hz=1e6)[1]).max()
    bendy = np.abs(synth.click(*args, lowest_hz=50.0)[1]).max()
    assert stiff == pytest.approx(full, rel=1e-3) and bendy < 1e-3 * full


# -- room ------------------------------------------------------------------------------------------


def test_room_keeps_the_direct_sound_and_adds_a_tail_of_the_right_length():
    for name, (rt60, *_rest) in room.ROOMS.items():
        ir = room.impulse_response(name, RATE)
        assert ir[0] == pytest.approx(1.0, abs=0.2) and np.all(np.isfinite(ir))
        tail = ir[int(0.05 * RATE) :] if rt60 > 0.3 else ir[int(0.02 * RATE) :]
        e = np.cumsum(tail[::-1] ** 2)[::-1]
        db = 10 * np.log10(e / e[0] + 1e-30)
        i5, i25 = np.argmax(db <= -5), np.argmax(db <= -25)
        assert 3.0 * (i25 - i5) / RATE == pytest.approx(rt60, rel=0.35), name
    dry = np.zeros(1000)
    dry[10] = 1.0
    wet = room.add_room(dry, "booth", RATE)
    assert len(wet) > len(dry) and wet[10] == pytest.approx(room.impulse_response("booth", RATE)[0])
    assert np.array_equal(room.impulse_response("room"), room.impulse_response("room"))  # same every time
    with pytest.raises(KeyError):
        room.impulse_response("cathedral")
    assert np.allclose(room.add_room(dry, ir=np.array([2.0])), 2 * dry)


# -- end to end ------------------------------------------------------------------------------------


def drop_scene(material="steel", he=(0.15, 0.015, 0.015)):
    s = Scene(settings=Settings(device="cpu"))
    s.rigid_boxes.append(RigidBox("thing", (0, 0, 0.3), he, density=materials.acoustic(material).density))
    return s


def test_floor_gets_its_own_stem_and_can_be_switched_off(tmp_path):
    r = simulate_and_render(drop_scene(), 0.6, tmp_path / "a", {"thing": "steel"}, SoundSettings(**FAST))
    assert set(r["peak_pa"]) == {"thing", "ground"} and r["peak_pa"]["ground"] > 0
    assert r["modes"]["ground"]["count"] > 0 and (tmp_path / "a" / "ground.wav").exists()
    ev = EventList.from_json(tmp_path / "a" / "events.json")
    assert ev.contacts["thing"] and ev.contacts["thing"][0][0] == pytest.approx(ev.events[0].time, abs=0.005)
    r = simulate_and_render(drop_scene(), 0.6, tmp_path / "b", {"thing": "steel"}, SoundSettings(floor=False, **FAST))
    assert set(r["peak_pa"]) == {"thing"}


def test_resting_on_the_floor_quiets_an_object(tmp_path):
    kw = dict(floor=False, click=False, max_modes=24)
    simulate_and_render(drop_scene(), 1.0, tmp_path / "held", {"thing": "steel"}, SoundSettings(**kw))
    simulate_and_render(drop_scene(), 1.0, tmp_path / "free", {"thing": "steel"}, SoundSettings(contact_damping=0.0, **kw))
    held = reference.describe(wav.read(tmp_path / "held" / "thing.wav")[0][:, 0], RATE)
    free = reference.describe(wav.read(tmp_path / "free" / "thing.wav")[0][:, 0], RATE)
    assert held["t60"] < 0.5 * free["t60"]


def test_wood_knocks_and_steel_rings(tmp_path):
    out = {}
    for mat in ("wood", "steel"):
        s = SoundSettings(floor=False, click=False, contact_damping=0.0, max_modes=24)
        simulate_and_render(drop_scene(mat), 1.0, tmp_path / mat, {"thing": mat}, s)
        out[mat] = reference.describe(wav.read(tmp_path / mat / "thing.wav")[0][:, 0], RATE)
    assert out["wood"]["t60"] < 0.3 * out["steel"]["t60"]
    assert out["wood"]["partials"][0][0] < out["steel"]["partials"][0][0]  # and wood is the lower voice


def test_dragging_makes_sound_only_while_it_slides(tmp_path):
    def scene():
        s = Scene(settings=Settings(device="cpu"))
        s.rigid_boxes.append(RigidBox("plate", (0, 0, 0.0105), (0.1, 0.1, 0.01), density=7850.0, velocity=(2.0, 0, 0)))
        return s

    r = simulate_and_render(scene(), 1.0, tmp_path / "on", {"plate": "steel"}, SoundSettings(click=False, **FAST))
    assert r["slides"] == 1
    ev = EventList.from_json(tmp_path / "on" / "events.json")
    sl = ev.of_kind("slide")[0]
    assert sl.track and len(sl.track) > 20
    t, v, f = np.array(sl.track).T
    assert np.all(np.diff(t) > 0) and v[0] > v[-1] >= 0
    assert np.median(f) == pytest.approx(7850 * 0.2 * 0.2 * 0.02 * 9.81, rel=0.25)  # the plate's weight
    x = wav.read(tmp_path / "on" / "plate.wav")[0][:, 0]
    during = np.abs(x[int((sl.time + 0.05) * RATE) : int((sl.end - 0.05) * RATE)]).max()
    after = np.abs(x[int((sl.end + 0.3) * RATE) :]).max()
    assert during > 0 and after < 0.05 * during
    r = simulate_and_render(scene(), 1.0, tmp_path / "off", {"plate": "steel"},
                            SoundSettings(click=False, friction=False, **FAST))  # fmt: skip
    assert r["peak_pa"]["plate"] < 0.5 * during  # only the plate settling at the start is left


def test_room_option_writes_a_wetter_longer_mix(tmp_path):
    r = simulate_and_render(drop_scene(), 0.6, tmp_path, {"thing": "steel"}, SoundSettings(room="workshop", **FAST))
    dry, _ = wav.read(r["files"]["mix"])
    wet, _ = wav.read(r["files"]["mix_room"])
    assert len(wet) > len(dry) and np.abs(wet[len(dry) :]).max() > 0


def test_render_sound_command_takes_the_new_options(tmp_path):
    from orrunfx.core.commands import CommandError, Engine

    e = Engine(drop_scene())
    r = e.render_sound(0.5, str(tmp_path), materials={"thing": "steel"}, floor_material="wood", room="booth", max_modes=16)
    assert "mix_room" in r["files"] and "ground" in r["files"] and r["settings"]["static_material"] == "wood"
    for bad in (dict(room="cathedral"), dict(floor_material="unobtainium")):
        with pytest.raises(CommandError):
            e.render_sound(0.5, str(tmp_path), **bad)

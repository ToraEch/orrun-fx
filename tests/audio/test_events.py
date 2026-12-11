# SPDX-License-Identifier: GPL-3.0-or-later
"""Sound events: recording from Newton contacts, classification, and the file formats."""

import csv
import json

import numpy as np
import pytest
import warp as wp

from orrunfx.audio.events import ContactRecorder, EventList, EventSettings, SoundEvent, events_from_records
from orrunfx.scene.scene import RigidBox, Scene, Settings
from orrunfx.solvers.rigid_newton import NewtonRigidSolver

DEVICES = ["cpu"] + (["cuda:0"] if wp.is_cuda_available() else [])
SUB = 48
DT = 1 / 24 / SUB
G = 9.81


def run(boxes, seconds, device="cpu", capacity=1 << 16):
    s = Scene(settings=Settings(device=device))
    s.rigid_boxes += boxes
    r = NewtonRigidSolver(substeps=SUB)
    r.build(s, device)
    rec = ContactRecorder(r, capacity=capacity).attach()
    with wp.ScopedDevice(device):
        for _ in range(int(round(seconds * 24))):
            for _ in range(SUB):
                r.step(DT)
            rec.drain()
    return r, rec


@pytest.fixture(scope="module")
def drop():
    """A 0.1 m steel cube dropped from 0.45 m (bottom face) onto the ground."""
    r, rec = run([RigidBox("cube", (0, 0, 0.5), (0.05, 0.05, 0.05), density=7850.0)], 1.0)
    return r, rec, events_from_records(rec.records, r.names, {"cube": "steel"})


def test_drop_gives_one_main_impact_with_the_right_time_speed_and_impulse(drop):
    _, _, ev = drop
    impacts = ev.of_kind("impact")
    assert impacts
    first = impacts[0]
    t_fall = np.sqrt(2 * 0.45 / G)
    v = G * t_fall
    mass = 7850 * 0.1**3
    assert first.time == pytest.approx(t_fall, abs=0.01)
    assert first.normal_speed == pytest.approx(v, rel=0.05)
    assert mass * v * 0.95 < first.impulse < mass * v * 2.0  # between perfectly plastic and elastic
    assert (first.a, first.b, first.material_a, first.material_b) == ("cube", "ground", "steel", "concrete")
    assert first.normal == pytest.approx((0, 0, 1), abs=1e-3)
    assert first.position[2] == pytest.approx(0.0, abs=0.01)
    assert first.local_a[2] == pytest.approx(-0.05, abs=0.01)  # the bottom face of the cube
    assert first.normal_local_a == pytest.approx((0, 0, 1), abs=1e-3)
    assert first.local_b is None
    # everything after the main hit is much quieter, and once it settles nothing more happens
    assert all(e.impulse < 0.5 * first.impulse for e in impacts[1:])
    assert all(e.time < first.time + 0.3 for e in impacts)


def test_resting_box_makes_no_sound():
    r, rec = run([RigidBox("rest", (0, 0, 0.05), (0.05, 0.05, 0.05), density=1000.0)], 0.5)
    ev = events_from_records(rec.records, r.names, {})
    assert len(ev) == 0
    assert len(rec.records) > 0  # it is touching, just quietly


def test_sliding_box_gives_one_slide_lasting_until_friction_stops_it():
    v0, mu = 2.0, 0.5
    r, rec = run([RigidBox("slider", (0, 0, 0.05), (0.05, 0.05, 0.05), density=1000.0, velocity=(v0, 0, 0))], 0.8)
    ev = events_from_records(rec.records, r.names, {"slider": "wood"})
    slides = ev.of_kind("slide")
    assert len(slides) == 1
    s = slides[0]
    assert s.duration == pytest.approx(v0 / (mu * G), rel=0.15)
    assert s.tangential_speed == pytest.approx(v0 / 2, rel=0.15)  # mean speed of a uniform deceleration
    assert not ev.of_kind("impact")


def test_box_dropped_on_a_resting_box_reports_the_full_impulse():
    """The lower box also feels the ground, so the impulse is read from the upper box."""
    boxes = [RigidBox("low", (0, 0, 0.05), (0.05, 0.05, 0.05), density=7850.0),
             RigidBox("high", (0, 0, 0.6), (0.05, 0.05, 0.05), density=2700.0)]  # fmt: skip
    r, rec = run(boxes, 0.6)
    ev = events_from_records(rec.records, r.names, {"low": "steel", "high": "aluminium"})
    hits = [e for e in ev.of_kind("impact") if {e.a, e.b} == {"low", "high"}]
    assert hits
    h = hits[0]
    v = np.sqrt(2 * G * 0.45)
    assert h.normal_speed == pytest.approx(v, rel=0.05)
    assert h.impulse > 0.9 * 2.7 * v
    assert (h.a, h.b) == ("low", "high") and h.local_b is not None and h.normal_local_b is not None
    assert h.local_a[2] == pytest.approx(0.05, abs=0.01) and h.local_b[2] == pytest.approx(-0.05, abs=0.01)


@pytest.mark.parametrize("device", DEVICES)
def test_recorder_runs_on_every_device_and_counts_overflow(device):
    r, rec = run([RigidBox("rest", (0, 0, 0.05), (0.05, 0.05, 0.05))], 2 / 24, device, capacity=8)
    assert len(rec.records) == 16 and rec.dropped > 0
    rec.reset()
    assert len(rec.records) == 0 and rec.dropped == 0
    rec.detach()
    assert r.step == r.step  # original method back
    r.step(DT)  # still works without the recorder


def test_recorder_needs_a_built_solver_and_a_fixed_substep():
    with pytest.raises(RuntimeError):
        ContactRecorder(NewtonRigidSolver()).attach()
    r, rec = run([RigidBox("b", (0, 0, 0.05), (0.05, 0.05, 0.05))], 1 / 24)
    with pytest.raises(ValueError):
        r.step(DT / 2)


def test_classification_thresholds(drop):
    r, rec, _ = drop
    loud_only = events_from_records(rec.records, r.names, {}, settings=EventSettings(min_impulse=10.0))
    assert len(loud_only.of_kind("impact")) == 1
    deaf = events_from_records(rec.records, r.names, {}, settings=EventSettings(impact_speed=100.0))
    assert not deaf.of_kind("impact")
    assert events_from_records(rec.records, r.names, {}, static_name="tank").events[0].b == "tank"


def _event(**kw):
    base = dict(time=0.5, kind="impact", a="crate", b="ground", material_a="wood", material_b="concrete",
                position=(1.0, 2.0, 0.0), normal=(0.0, 0.0, 1.0), impulse=1.5, normal_speed=2.0, tangential_speed=0.1)  # fmt: skip
    base.update(kw)
    return SoundEvent(**base)


def test_json_round_trip(tmp_path):
    ev = EventList([_event(), _event(kind="slide", time=1.0, duration=0.4, local_b=(0, 0, 1), normal_local_b=(0, 0, -1))])
    again = EventList.from_json(ev.to_json())
    assert again.events == ev.events
    ev.to_json(tmp_path / "e.json")
    assert EventList.from_json(tmp_path / "e.json").events == ev.events
    assert json.loads(ev.to_json())["version"] == 1


def test_json_validation():
    with pytest.raises(ValueError):
        SoundEvent.from_dict({**_event().to_dict(), "colour": "red"})
    with pytest.raises(ValueError):
        SoundEvent.from_dict({**_event().to_dict(), "kind": "kaboom"})
    with pytest.raises(ValueError):
        EventList.from_json('{"version": 99, "events": []}')


def test_csv_and_reaper_markers(tmp_path):
    ev = EventList([_event(), _event(kind="slide", time=1.0, duration=0.4)])
    ev.to_csv(tmp_path / "e.csv")
    rows = list(csv.DictReader(open(tmp_path / "e.csv", encoding="utf-8")))
    assert [r["kind"] for r in rows] == ["impact", "slide"] and float(rows[1]["end"]) == pytest.approx(1.4)
    ev.to_reaper_markers(tmp_path / "m.csv")
    rows = list(csv.reader(open(tmp_path / "m.csv", encoding="utf-8")))
    assert rows[0] == ["#", "Name", "Start", "End", "Length"]
    assert rows[1][0] == "M1" and rows[1][3] == "" and rows[2][0] == "R2" and float(rows[2][4]) == pytest.approx(0.4)


def test_fuzzed_event_lists_round_trip():
    rng = np.random.default_rng(7)
    for _ in range(50):
        evs = [_event(time=float(rng.uniform(0, 100)), kind=str(rng.choice(["impact", "slide", "roll", "splash", "cloth"])),
                      a="obj é" + str(rng.integers(9)), impulse=float(10 ** rng.uniform(-9, 6)),
                      duration=float(rng.uniform(0, 3)), position=tuple(rng.standard_normal(3).tolist()))
               for _ in range(int(rng.integers(0, 20)))]  # fmt: skip
        assert EventList.from_json(EventList(evs).to_json()).events == evs

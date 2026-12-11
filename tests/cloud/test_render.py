# SPDX-License-Identifier: GPL-3.0-or-later
import datetime as dt
from pathlib import Path

import pytest

from orrunfx.cloud.render import Chunk, frame_numbers, job_name, parse_frames, render_pod_spec, split_frames


@pytest.mark.parametrize("text,expected", [("1-240", (1, 240)), (" 17 ", (17, 17)), ("0 - 9", (0, 9))])
def test_parse_frames(text, expected):
    assert parse_frames(text) == expected


@pytest.mark.parametrize("text", ["", "a-b", "10-1", "1-2-3"])
def test_parse_frames_rejects(text):
    with pytest.raises(ValueError):
        parse_frames(text)


def test_split_covers_every_frame_once():
    chunks = split_frames(1, 10, 3)
    assert chunks == [Chunk(1, 4), Chunk(5, 7), Chunk(8, 10)]
    frames = [f for c in chunks for f in range(c.start, c.end + 1)]
    assert frames == list(range(1, 11))


def test_split_never_makes_empty_chunks():
    assert split_frames(5, 6, 8) == [Chunk(5, 5), Chunk(6, 6)]
    with pytest.raises(ValueError):
        split_frames(1, 2, 0)


def test_job_name_is_safe():
    now = dt.datetime(2026, 12, 11, 10, 15, 0)
    assert job_name(Path("Shot 010 (v3).blend"), now) == "shot-010-v3-20261211-101500"


def test_render_pod_spec():
    now = dt.datetime(2026, 12, 11, 10, 0, tzinfo=dt.timezone.utc)
    spec = render_pod_spec(job="j", chunk=Chunk(1, 60), volume_id="vol1", datacenter="US-IL-1",
                           minutes=120, now=now)
    assert spec["mounts"] == {"network": [{"volumeId": "vol1", "path": "/workspace"}]}
    assert spec["dataCenterIds"] == ["US-IL-1"]
    assert spec["env"]["FRAME_START"] == "1" and spec["env"]["FRAME_END"] == "60"
    assert spec["stopAt"] == "2026-12-11T12:00:00Z"
    assert spec["restarts"]["terminateOnExit"] is True
    assert "--cycles-device OPTIX" in spec["cmd"][0]


def test_frame_numbers():
    keys = ["jobs/j/frames/frame_0001.exr", "jobs/j/frames/frame_0012.png", "jobs/j/frames/notes.txt"]
    assert frame_numbers(keys) == {1, 12}

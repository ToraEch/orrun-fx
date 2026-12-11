# SPDX-License-Identifier: GPL-3.0-or-later
import datetime as dt
import json

import pytest

from orrunfx.cloud import runpod
from orrunfx.cloud.runpod import RunPodClient, RunPodError


class FakeTransport:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, method, url, headers, body):
        self.calls.append((method, url, headers, json.loads(body) if body else None))
        status, payload = self.responses.pop(0)
        return status, (json.dumps(payload).encode() if payload is not None else b"")


NOW = dt.datetime(2026, 12, 11, 10, 0, tzinfo=dt.timezone.utc)


def test_runner_spec_is_ephemeral_and_self_limiting():
    spec = runpod.runner_pod_spec(repo="o/r", label="runpod-1-1", token="SECRET-123", minutes=45, now=NOW)
    assert spec["gpu"] == {"id": "NVIDIA GeForce RTX 4090", "count": 1}
    assert spec["stopAt"] == "2026-12-11T10:45:00Z"
    assert spec["restarts"] == {"policy": "NEVER", "terminateOnExit": True}
    assert spec["env"] == {"GH_REPO": "o/r", "GH_RUNNER_LABEL": "runpod-1-1", "GH_RUNNER_TOKEN": "SECRET-123"}
    script = spec["cmd"][0]
    assert "--ephemeral" in script and "unset GH_RUNNER_TOKEN" in script
    assert "SECRET-123" not in script  # token only travels as an env var


@pytest.mark.parametrize("minutes", [0, 4, 1441])
def test_runner_spec_rejects_bad_deadline(minutes):
    with pytest.raises(ValueError):
        runpod.runner_pod_spec(repo="o/r", label="l", token="t", minutes=minutes)


def test_create_and_get_pod_send_auth_and_json():
    t = FakeTransport((201, {"id": "abc", "status": "PROVISIONING"}), (200, {"id": "abc", "status": "RUNNING"}))
    c = RunPodClient("KEY", transport=t)
    assert c.create_pod({"name": "x"})["id"] == "abc"
    assert c.get_pod("abc")["status"] == "RUNNING"
    method, url, headers, body = t.calls[0]
    assert (method, url, body) == ("POST", "https://api.runpod.io/v2/pods", {"name": "x"})
    assert headers["Authorization"] == "Bearer KEY"
    assert t.calls[1][:2] == ("GET", "https://api.runpod.io/v2/pods/abc")


@pytest.mark.parametrize("status,expected", [(204, True), (404, False), (409, False)])
def test_terminate_is_idempotent(status, expected):
    t = FakeTransport((status, None))
    assert RunPodClient("K", transport=t).terminate_pod("abc") is expected
    assert t.calls[0][3] == {"action": "terminate"}


def test_http_error_raises_with_detail():
    t = FakeTransport((401, {"error": "bad key"}))
    with pytest.raises(RunPodError, match="401.*bad key"):
        RunPodClient("K", transport=t).create_pod({})


def test_github_runner_online():
    runners = {"runners": [{"name": "runpod-1-1", "status": "offline"}, {"name": "runpod-2-1", "status": "online"}]}
    assert runpod.github_runner_online("o/r", "runpod-2-1", "pat", FakeTransport((200, runners)))
    assert not runpod.github_runner_online("o/r", "runpod-1-1", "pat", FakeTransport((200, runners)))
    with pytest.raises(RunPodError):
        runpod.github_runner_online("o/r", "x", "pat", FakeTransport((403, {})))


def test_wait_for_times_out_and_succeeds():
    clock = iter(range(100)).__next__
    assert not runpod.wait_for(lambda: False, timeout_s=3, sleep=lambda s: None, clock=clock)
    answers = iter([False, False, True])
    assert runpod.wait_for(lambda: next(answers), timeout_s=60, sleep=lambda s: None, clock=lambda: 0)


def test_cli_start_and_terminate(monkeypatch, capsys):
    monkeypatch.setenv("RUNPOD_API_KEY", "K")
    t = FakeTransport((201, {"id": "pod9"}), (204, None))
    monkeypatch.setattr(runpod, "RunPodClient", lambda key: RunPodClient(key, transport=t))
    assert runpod.main(["start-runner", "--repo", "o/r", "--label", "l", "--token", "tok"]) == 0
    assert capsys.readouterr().out.strip() == "pod9"
    assert runpod.main(["terminate", "pod9"]) == 0


def test_cli_requires_api_key(monkeypatch):
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        runpod.main(["terminate", "x"])


def _runners(*rs):
    return (200, {"runners": list(rs)})


def test_local_runner_free_checks_label_online_and_busy():
    free = {"name": "obelisk", "status": "online", "busy": False, "labels": [{"name": "self-hosted"}, {"name": "local-gpu"}]}
    busy = dict(free, busy=True)
    offline = dict(free, status="offline")
    other = dict(free, labels=[{"name": "self-hosted"}])
    assert runpod.local_runner_free("o/r", "local-gpu", "p", FakeTransport(_runners(free)))
    for r in (busy, offline, other):
        assert not runpod.local_runner_free("o/r", "local-gpu", "p", FakeTransport(_runners(r)))


@pytest.mark.parametrize("local,cloud,gpus,expected", [
    (True, True, 1, "local"),
    (True, False, 1, "local"),
    (False, True, 1, "cloud"),
    (True, True, 2, "cloud"),
    (False, False, 1, "none"),
    (True, False, 4, "none"),
])
def test_pick_target_prefers_local(local, cloud, gpus, expected):
    assert runpod.pick_target(local_free=local, cloud_ready=cloud, gpus_needed=gpus) == expected


def test_cli_pick(monkeypatch, capsys):
    monkeypatch.setenv("GH_RUNNER_PAT", "p")
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    monkeypatch.setattr(runpod, "local_runner_free", lambda repo, label, pat: False)
    assert runpod.main(["pick", "--repo", "o/r"]) == 0
    assert capsys.readouterr().out.strip() == "none"
    monkeypatch.setattr(runpod, "local_runner_free", lambda repo, label, pat: True)
    runpod.main(["pick", "--repo", "o/r"])
    assert capsys.readouterr().out.strip() == "local"

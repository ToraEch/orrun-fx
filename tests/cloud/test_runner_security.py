"""orrun-fx is public and Tora's PC runs self-hosted runners: a stranger's pull request must never run there.

Two layers: the PC's own job guard (packaging/runners/job-guard.ps1, outside any pull request's reach), and
workflows that only route same-repo work to the PC.
"""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = sorted((ROOT / ".github" / "workflows").glob("*.yml"))
GUARD = ROOT / "packaging" / "runners" / "job-guard.ps1"
SETUP = ROOT / "packaging" / "runners" / "setup-runner-services.ps1"
SAME_REPO = "github.event.pull_request.head.repo.full_name == github.repository"
PC_MARKERS = ("self-hosted", "pc-ci", "local-gpu", "pick-ci", "runpod pick ")


def _on(path):
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data.get("on", data.get(True)) or {}


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_no_pull_request_target(path):
    # pull_request_target runs with secrets on a fork's PR; together with a checkout of its code it is the
    # classic way in. Nothing here needs it.
    assert "pull_request_target" not in _on(path), path.name
    assert "workflow_run" not in _on(path), path.name


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_pc_routing_only_for_same_repo_pull_requests(path):
    text = path.read_text(encoding="utf-8")
    if "pull_request" not in _on(path) or not any(m in text for m in PC_MARKERS):
        return
    assert SAME_REPO in text, f"{path.name} can send pull-request jobs to the PC without a fork check"


def test_tests_workflow_keeps_forks_on_github_runners():
    data = yaml.safe_load((ROOT / ".github/workflows/tests.yml").read_text(encoding="utf-8"))
    where = data["jobs"]["where"]
    pick = next(st for st in where["steps"] if st.get("id") == "pick")
    assert SAME_REPO in pick["if"]
    # a skipped pick (fork PR) falls back to GitHub's Windows runner
    assert where["outputs"]["windows"] == "${{ steps.pick.outputs.windows || '\"windows-latest\"' }}"


def test_setup_installs_the_job_guard_where_jobs_cannot_edit_it():
    s = SETUP.read_text(encoding="utf-8")
    assert '$guard = Join-Path $wdDir "job-guard.ps1"' in s  # $wdDir: admin-only Program Files folder
    assert "ACTIONS_RUNNER_HOOK_JOB_STARTED=$guard" in s
    assert "Restart-Service (ServiceName $r)" in s
    assert s.index("icacls $wdDir") < s.index("Copy-Item -Force")


def test_guard_allows_only_orrun_fx_and_known_events():
    g = GUARD.read_text(encoding="utf-8")
    assert '$AllowedRepository = "ToraEch/orrun-fx"' in g
    assert re.search(r'@\("push", "schedule", "workflow_dispatch"\)', g)
    assert "pull_request.head.repo.full_name" in g


PWSH = shutil.which("pwsh") or shutil.which("powershell")


@pytest.mark.skipif(PWSH is None, reason="PowerShell runs this on GitHub's Windows and Linux runners")
@pytest.mark.parametrize("event, repo, head, allowed", [
    ("push", "ToraEch/orrun-fx", None, True),
    ("schedule", "ToraEch/orrun-fx", None, True),
    ("workflow_dispatch", "ToraEch/orrun-fx", None, True),
    ("pull_request", "ToraEch/orrun-fx", "ToraEch/orrun-fx", True),
    ("pull_request", "ToraEch/orrun-fx", "stranger/orrun-fx", False),
    ("pull_request", "ToraEch/orrun-fx", None, False),  # fork deleted
    ("pull_request_target", "ToraEch/orrun-fx", "ToraEch/orrun-fx", False),
    ("issue_comment", "ToraEch/orrun-fx", None, False),
    ("push", "stranger/orrun-fx", None, False),
])
def test_guard_decisions(tmp_path, event, repo, head, allowed):
    payload = {"pull_request": {"head": {"repo": {"full_name": head} if head else None}}}
    ev = tmp_path / "event.json"
    ev.write_text(json.dumps(payload), encoding="utf-8")
    r = subprocess.run([PWSH, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(GUARD),
                        "-EventName", event, "-EventPath", str(ev), "-Repository", repo],
                       capture_output=True, text=True, timeout=60)
    assert (r.returncode == 0) == allowed, r.stdout + r.stderr
    if not allowed:
        assert "Refused" in r.stdout


@pytest.mark.skipif(PWSH is None, reason="PowerShell runs this on GitHub's Windows and Linux runners")
def test_guard_refuses_a_missing_event_file(tmp_path):
    r = subprocess.run([PWSH, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(GUARD),
                        "-EventName", "pull_request", "-EventPath", str(tmp_path / "none.json"),
                        "-Repository", "ToraEch/orrun-fx"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 1


def test_windows_tests_cannot_hold_the_pc_runner_for_hours():
    data = yaml.safe_load((ROOT / ".github/workflows/tests.yml").read_text(encoding="utf-8"))
    assert data["jobs"]["test-windows"]["timeout-minutes"] <= 60

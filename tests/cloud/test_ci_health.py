"""Self-healing CI: rules that keep threads (and Tora) from nursing runs, and the CI doctor's decisions.

See docs/TESTING.md "Self-healing CI" and src/orrunfx/cloud/ci_doctor.py.
"""
import datetime as dt
import json
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import yaml

from orrunfx.cloud import ci_doctor as d

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = sorted((ROOT / ".github" / "workflows").glob("*.yml"))
NOW = dt.datetime(2026, 12, 12, 6, 0, tzinfo=dt.timezone.utc)


def _iso(minutes_ago: float) -> str:
    return (NOW - dt.timedelta(minutes=minutes_ago)).isoformat().replace("+00:00", "Z")


# ------------------------------------------------------------------------------------------- workflow rules
@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_every_job_has_a_timeout(path):
    # GitHub's default is 6 hours: a hung job held the PC's runner for 45+ minutes before anyone noticed
    jobs = yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"]
    missing = [name for name, job in jobs.items() if "timeout-minutes" not in job]
    assert not missing, f"{path.name}: jobs without timeout-minutes: {missing}"


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_ci_python_is_pinned_to_versions_with_wheels(path):
    # Python 3.14 on the PC had no wheels for some dependencies (OpenTimelineIO) and source builds broke on
    # Windows' path limit. CI uses 3.12/3.13 only, from setup-python or uv, never the machine's own Python.
    text = path.read_text(encoding="utf-8")
    for v in re.findall(r"python-version:\s*\"?([^\"\n]+)\"?", text) + re.findall(r"--python\s+\"?(\$\{\{[^}]*\}\}|\d[\d.]*)", text):
        assert v.strip() in ("3.12", "3.13") or "matrix.python" in v, f"{path.name}: Python {v}"
    for v in re.findall(r"python:\s*(\[[^\]]*\])", text):
        assert set(yaml.safe_load(v)) <= {"3.12", "3.13"}, f"{path.name}: matrix {v}"


def test_pr_test_jobs_rerun_once_and_time_out_hung_tests():
    jobs = yaml.safe_load((ROOT / ".github/workflows/tests.yml").read_text(encoding="utf-8"))["jobs"]
    for name in ("test", "test-windows"):
        assert "--reruns 1" in jobs[name]["env"]["PYTEST_CI"] and "--timeout=" in jobs[name]["env"]["PYTEST_CI"]
        runs = [s["run"] for s in jobs[name]["steps"] if "pytest" in s.get("run", "")]
        assert runs and all("$PYTEST_CI" in r for r in runs), name
        assert jobs[name]["env"]["ORRUNFX_QUARANTINE"] == "${{ needs.where.outputs.quarantine }}"
        assert "schedule" in jobs[name]["env"]["ORRUNFX_STRICT_TIMING"]  # speed limits fail only nightly
    # the PC's Windows CPU job must not open CUDA contexts beside the GPU runner's job (PR 43's 45-minute hang)
    win = [s for s in jobs["test-windows"]["steps"] if "pytest" in s.get("run", "")]
    assert all("self-hosted" in s["env"]["CUDA_VISIBLE_DEVICES"] for s in win)


def test_apt_installs_retry():
    for path in WORKFLOWS:
        for line in path.read_text(encoding="utf-8").splitlines():
            if "apt-get install" in line:
                assert "Acquire::Retries" in line, f"{path.name}: {line.strip()}"


def test_doctor_runs_on_githubs_runners_without_relying_on_cron():
    # GitHub's cron never fired in this repo (0 scheduled runs by December 12, 2026), so the doctor also runs
    # on every merge and is woken by every finished tests run. Still no workflow_run (runner security).
    data = yaml.safe_load((ROOT / ".github/workflows/ci-doctor.yml").read_text(encoding="utf-8"))
    on = data.get("on", data.get(True))
    assert set(on) == {"schedule", "workflow_dispatch", "push"} and on["push"]["branches"] == ["main"]
    assert data["jobs"]["tick"]["runs-on"] == "ubuntu-latest"
    assert data["permissions"]["actions"] == "write"
    assert data["concurrency"]["cancel-in-progress"] is False  # ticks queue, never pile up
    report = next(st for st in data["jobs"]["tick"]["steps"] if st.get("name") == "Daily CI health report")
    assert "if" not in report and "--if-stale 23" in report["run"]  # daily even when cron never fires
    tests = yaml.safe_load((ROOT / ".github/workflows/tests.yml").read_text(encoding="utf-8"))
    wake = tests["jobs"]["doctor"]
    assert wake["if"].startswith("always()") and wake["permissions"] == {"actions": "write"}
    assert set(wake["needs"]) == set(tests["jobs"]) - {"doctor"}
    assert "ci-doctor.yml/dispatches" in wake["steps"][0]["run"]


def test_every_nightly_the_doctor_may_start_accepts_a_hand_start():
    for name, (file, inputs) in d.NIGHTLIES.items():
        data = yaml.safe_load((ROOT / ".github/workflows" / file).read_text(encoding="utf-8"))
        on = data.get("on", data.get(True))
        assert data["name"] == name and "schedule" in on and "workflow_dispatch" in on, file
        assert set(inputs) <= set((on["workflow_dispatch"] or {}).get("inputs") or {}), file


WALL_CLOCK_ASSERT = re.compile(r"assert\b[^\n]*(time\.time\(\)|perf_counter\(\)|monotonic\(\)|_timed\()")


def test_no_wall_clock_asserts_in_tests():
    # Shared runners slow a job by 2-5x at random: a time limit belongs in check_speed/assert_fast
    # (orrunfx_testing), which fail only on the nightly run. Loops that wait for something with a deadline
    # (`assert time.time() < end, "timed out"`) are hang guards, not speed checks, and are allowed.
    bad = []
    for p in (ROOT / "tests").rglob("*.py"):
        for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if WALL_CLOCK_ASSERT.search(line) and not re.search(r"<\s*(end|deadline)\b", line):
                bad.append(f"{p.relative_to(ROOT)}:{n}: {line.strip()}")
    assert not bad, "\n".join(bad)


def test_check_speed_warns_on_prs_and_fails_when_strict(monkeypatch):
    import orrunfx_testing as t

    monkeypatch.setattr(t, "STRICT_TIMING", False)
    with pytest.warns(UserWarning, match="fails only nightly"):
        t.assert_fast(2.0, 1.0, "x")
    monkeypatch.setattr(t, "STRICT_TIMING", True)
    with pytest.raises(AssertionError, match="took 2.00 s"):
        t.assert_fast(2.0, 1.0, "x")
    t.assert_fast(0.5, 1.0)


def test_a_test_that_passes_on_its_rerun_is_reported_and_a_quarantined_one_skipped(tmp_path):
    pytest.importorskip("pytest_rerunfailures")
    (tmp_path / "test_x.py").write_text(textwrap.dedent(f"""
        from pathlib import Path
        def test_flaky():
            p = Path({str(tmp_path / 'count')!r})
            n = int(p.read_text()) if p.exists() else 0
            p.write_text(str(n + 1))
            assert n >= 1
        def test_quarantined():
            assert False
    """))
    env = {**os.environ, "GITHUB_ACTIONS": "true", "PYTHONPATH": os.pathsep.join([str(ROOT / "tests"), str(ROOT / "src")]),
           "ORRUNFX_QUARANTINE": "test_x.py::test_quarantined\n"}
    env.pop("ORRUNFX_NIGHTLY", None)
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "conftest", "-p", "no:randomly", "--reruns", "1",
                          "-p", "no:cacheprovider", "--rootdir", str(tmp_path), str(tmp_path)],
                         capture_output=True, text=True, env=env, cwd=tmp_path, timeout=300)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "::warning title=flaky test::test_x.py::test_flaky" in out.stdout
    assert "1 skipped" in out.stdout


# ------------------------------------------------------------------------------------------- doctor decisions
def _job(conclusion="failure", failed_step=None, **kw):
    steps = [{"name": "Set up job", "conclusion": "success"}]
    if failed_step:
        steps.append({"name": failed_step, "conclusion": "failure"})
    return {"id": kw.pop("id", 1), "name": "ubuntu-latest / Python 3.13", "conclusion": conclusion, "steps": steps, **kw}


@pytest.mark.parametrize("step,log,cause", [
    ("Qt system libraries", "E: Failed to fetch ... 403 Forbidden", "infra"),
    ("Install", "", "infra"),
    ("Run docker/build-push-action@v6", "", "infra"),
    ("Tests, UI tests and phase-1 gate (CPU, in parallel)", "FAILED tests/x.py::t", "tests"),
    ("Tests, UI tests and phase-1 gate (CPU, in parallel)", "##[error]Process completed with exit code 137.", "infra"),
    ("Full test suite (CPU + CUDA)", "", "tests"),
    (None, "The runner has received a shutdown signal.", "infra"),
])
def test_failure_cause(step, log, cause):
    assert d.failure_cause(_job(failed_step=step), log) == cause


def test_retry_only_outside_causes_once_on_the_newest_run():
    run = {"name": "tests", "conclusion": "failure", "run_attempt": 1}
    apt = _job(failed_step="Qt system libraries")
    real = _job(id=2, failed_step="Tests, UI tests and phase-1 gate (CPU, in parallel)")
    assert d.should_retry(run, [apt], {}, newer_run_exists=False)
    assert not d.should_retry(run, [apt, real], {}, newer_run_exists=False)  # a real failure: no retry
    assert not d.should_retry({**run, "run_attempt": 2}, [apt], {}, newer_run_exists=False)  # once only
    assert not d.should_retry(run, [apt], {}, newer_run_exists=True)  # a newer commit already runs
    assert not d.should_retry({**run, "name": "sound-reference"}, [apt], {}, newer_run_exists=False)
    assert d.rerun_path({"id": 5, "name": "gpu-tests"}).endswith("/rerun")  # pod label carries the attempt
    assert d.rerun_path({"id": 5, "name": "tests"}).endswith("/rerun-failed-jobs")


def test_overdue_is_relative_to_the_usual_time():
    job = {"status": "in_progress", "started_at": _iso(40)}
    assert d.is_overdue(job, 12.0, NOW)  # usual 12 min -> limit 32
    assert not d.is_overdue(job, 27.0, NOW)  # usual 27 min -> limit 67.5
    assert not d.is_overdue({**job, "status": "queued"}, 1.0, NOW)
    assert d.overdue_limit(None) == d.OVERDUE_DEFAULT


def test_flaky_annotations_and_quarantine_issues():
    anns = [{"title": "flaky test", "message": "tests/physics/test_physics_sanity.py::test_x[tiniest box]"},
            {"title": "something else", "message": "tests/a.py::b"}]
    assert d.flaky_ids(anns) == {"tests/physics/test_physics_sanity.py::test_x[tiniest box]"}
    issues = [{"title": "Flaky test: tests/a.py::b", "state": "open"}, {"title": "Other", "state": "open"},
              {"title": "Flaky test: tests/c.py::d", "state": "open", "pull_request": {}}]
    assert d.quarantine_from_issues(issues) == ["tests/a.py::b"]


def test_health_report_counts():
    runs = [
        {"id": 1, "name": "tests", "status": "completed", "conclusion": "success", "run_attempt": 1, "event": "pull_request",
         "created_at": _iso(100), "run_started_at": _iso(100), "updated_at": _iso(80)},
        {"id": 2, "name": "tests", "status": "completed", "conclusion": "success", "run_attempt": 2, "event": "push",
         "created_at": _iso(90), "run_started_at": _iso(60), "updated_at": _iso(40)},
        {"id": 3, "name": "tests", "status": "completed", "conclusion": "failure", "run_attempt": 1, "event": "pull_request",
         "created_at": _iso(50), "run_started_at": _iso(50), "updated_at": _iso(30)},
        {"id": 4, "name": "tests", "status": "completed", "conclusion": "success", "run_attempt": 1, "event": "push",
         "created_at": _iso(60 * 30), "run_started_at": _iso(60 * 30), "updated_at": _iso(60 * 29)},  # outside window
    ]
    jobs = [
        {"id": 10, "run_id": 1, "name": "j", "conclusion": "success", "created_at": _iso(100), "started_at": _iso(99), "completed_at": _iso(89), "runner_name": "r"},
        {"id": 11, "run_id": 3, "name": "j", "conclusion": "failure", "created_at": _iso(50), "started_at": _iso(45), "completed_at": _iso(35),
         "runner_name": "r", "steps": [{"name": "Tests", "conclusion": "failure"}]},
        {"id": 12, "run_id": 2, "name": "j", "conclusion": "cancelled", "created_at": _iso(90), "started_at": _iso(89), "completed_at": _iso(40), "runner_name": "r"},
    ]
    h = d.health(runs, jobs, 24, NOW)
    assert (h["runs"], h["green_first_try"], h["green_after_retry"], h["failed"]) == (3, 1, 1, 1)
    assert h["failed_jobs_by_cause"] == {"tests": 1} and h["stuck_jobs"] == 1
    assert h["pr_tests_minutes_p50"] == 20.0
    md = d.report_markdown(h, ["tests/a.py::b"], None)
    assert "Green first try: 1" in md and "`tests/a.py::b`" in md and "Main: green" in md


class FakeGitHub:
    """Canned API answers keyed by path prefix; records writes (dry run)."""

    def __init__(self, answers):
        self.answers = answers
        self.writes = []

    def __call__(self, method, url, headers, body):
        path = url.split("/repos/o/r/", 1)[1]
        if method != "GET":
            self.writes.append((method, path, json.loads(body) if body else None))
            return 201, b"{}"
        for prefix, value in self.answers.items():
            if path.startswith(prefix):
                return 200, value.encode() if isinstance(value, str) else json.dumps(value).encode()
        return 200, b"[]"


def test_tick_cancels_stuck_retries_infra_and_quarantines_flaky():
    runs = [
        {"id": 1, "name": "tests", "status": "in_progress", "conclusion": None, "run_attempt": 1, "head_branch": "a",
         "event": "pull_request", "created_at": _iso(70), "updated_at": _iso(1), "html_url": "u1", "head_sha": "s1"},
        {"id": 2, "name": "tests", "status": "completed", "conclusion": "failure", "run_attempt": 1, "head_branch": "b",
         "event": "pull_request", "created_at": _iso(40), "updated_at": _iso(20), "html_url": "u2", "head_sha": "s2"},
        {"id": 3, "name": "tests", "status": "completed", "conclusion": "success", "run_attempt": 1, "head_branch": "main",
         "event": "push", "created_at": _iso(50), "updated_at": _iso(30), "html_url": "u3", "head_sha": "s3"},
    ]
    stuck = {"id": 11, "name": "windows-latest / Python 3.13", "status": "in_progress", "started_at": _iso(65)}
    ok = {"id": 31, "name": "windows-latest / Python 3.13", "conclusion": "success", "started_at": _iso(50), "completed_at": _iso(35)}
    apt = _job(id=21, failed_step="Qt system libraries")
    fake = FakeGitHub({
        "actions/runs?": {"workflow_runs": runs},
        "actions/runs/1/jobs": {"jobs": [stuck]},
        "actions/runs/2/jobs": {"jobs": [apt]},
        "actions/runs/3/jobs": {"jobs": [ok]},
        "actions/runs/1": {"status": "completed"},
        "actions/jobs/": "E: 403 Forbidden",
        "commits/s2/check-runs": {"check_runs": []},
        "commits/s3/check-runs": {"check_runs": [{"id": 77, "name": "ubuntu-latest / Python 3.13", "output": {"annotations_count": 1}}]},
        "check-runs/77/annotations": [{"title": "flaky test", "message": "tests/x.py::test_y"}],
        "issues?": [],
    })
    gh = d.GitHub("o/r", token="t", transport=fake)
    notes = d.tick(gh, now=NOW, wait_cancel_s=0)
    writes = [(m, p) for m, p, _ in fake.writes]
    assert ("POST", "actions/runs/1/cancel") in writes and ("POST", "actions/runs/1/rerun-failed-jobs") in writes
    assert ("POST", "actions/runs/2/rerun-failed-jobs") in writes
    issue = next(b for m, p, b in fake.writes if p == "issues")
    assert issue["title"] == "Flaky test: tests/x.py::test_y" and issue["labels"] == ["flaky"]
    assert any(n.startswith("watchdog") for n in notes) and any(n.startswith("retry") for n in notes)


# ------------------------------------------------------------------------------------- red main, any workflow
def _run(id, name, conclusion, minutes_ago, event="push", branch="main", **kw):
    return {"id": id, "name": name, "workflow_id": kw.pop("workflow_id", hash(name) % 10000), "status": "completed",
            "conclusion": conclusion, "event": event, "head_branch": branch, "created_at": _iso(minutes_ago),
            "updated_at": _iso(minutes_ago - 1), "html_url": f"u{id}", "head_sha": f"sha{id}", "run_attempt": 1, **kw}


def test_red_on_main_sees_every_workflow_including_files_that_never_start():
    bad_file = ".github/workflows/components-clean-install.yml"  # an invalid file is listed under its path
    runs = [
        _run(1, bad_file, "failure", 5),
        _run(2, "tests", "cancelled", 6),  # superseded: says nothing
        _run(3, "tests", "success", 30),
        _run(4, "tests", "failure", 60),  # older than the green one
        _run(5, "gpu-tests", "failure", 10, event="pull_request", branch="x"),  # a PR: not main
        _run(6, "look-test", "failure", 10, event="workflow_dispatch"),  # hand-run experiment
        _run(7, "ui-stress", "failure", 12),
        _run(8, "mutation", "failure", 13, event="workflow_dispatch"),  # a nightly the doctor started
        _run(9, "gpu-image", "failure", 14),  # just re-run by the doctor
        _run(10, "windows-app", "startup_failure", 15),
        _run(11, "components-clean-install", "success", 20, event="workflow_dispatch", workflow_id=55),  # fixed, run by hand
        _run(12, ".github/workflows/components-clean-install.yml", "failure", 40, workflow_id=55),
        _run(13, "sound-reference", "failure", 20, event="workflow_dispatch"),  # a red hand run: an experiment
    ]
    red = d.red_on_main(runs, skip_ids=[9])
    assert [r["id"] for r in red] == [1, 7, 8, 10]


def test_red_summary_says_why():
    never = d.red_summary(_run(1, ".github/workflows/x.yml", "failure", 5), [], {})
    assert "never started" in never and "x.yml" in never
    job = _job(id=5, failed_step="Stress")
    job["name"] = "ubuntu-latest stress"
    s = d.red_summary(_run(2, "ui-stress", "failure", 5), [job], {5: "FAILED tests/stress/test_ui_monkey.py::test_monkey[5105] - x"})
    assert "`ubuntu-latest stress` failed in step `Stress` (tests)" in s and "test_monkey[5105]" in s


def test_missed_nightlies():
    last = {"tests": _iso(60 * 25), "gpu-tests": _iso(60 * 27), "ui-stress": None}
    assert d.missed_nightlies(last, NOW) == ["gpu-tests", "ui-stress"]


def _wf_runs(created):
    return {"workflow_runs": [{"created_at": created}]}


def test_tick_opens_one_issue_for_any_red_workflow_and_starts_missed_nightlies():
    runs = [_run(1, ".github/workflows/components-clean-install.yml", "failure", 5),
            _run(2, "tests", "success", 10)]
    fresh = _wf_runs(_iso(60))
    fake = FakeGitHub({
        "actions/runs?": {"workflow_runs": runs},
        "actions/runs/1/jobs": {"jobs": []},
        "actions/runs/2/jobs": {"jobs": []},
        "actions/workflows/tests.yml/runs": fresh,
        "actions/workflows/ui-stress.yml/runs": fresh,
        "actions/workflows/mutation.yml/runs": fresh,
        "actions/workflows/gpu-tests.yml/runs": {"workflow_runs": []},  # never ran: start it
        "commits/": {"check_runs": []},
        "issues?": [],
    })
    notes = d.tick(d.GitHub("o/r", token="t", transport=fake), now=NOW, wait_cancel_s=0)
    issue = next(b for m, p, b in fake.writes if p == "issues")
    assert issue["title"] == d.BROKEN_ISSUE and issue["labels"] == ["ci-broken"]
    assert "components-clean-install.yml" in issue["body"] and "never started" in issue["body"]
    dispatches = [(p, b) for m, p, b in fake.writes if p.endswith("/dispatches")]
    assert dispatches == [("actions/workflows/gpu-tests.yml/dispatches", {"ref": "main", "inputs": {"nightly": "true"}})]
    assert any(n.startswith("broken:") for n in notes) and any(n.startswith("nightly: gpu-tests") for n in notes)


def test_tick_closes_the_issue_when_every_workflow_is_green():
    runs = [_run(1, "components-clean-install", "success", 5), _run(2, ".github/workflows/components-clean-install.yml",
            "failure", 50, workflow_id=hash("components-clean-install") % 10000), _run(3, "tests", "success", 10)]
    fresh = _wf_runs(_iso(60))
    fake = FakeGitHub({
        "actions/runs?": {"workflow_runs": runs},
        "actions/workflows/": fresh,
        "actions/runs/": {"jobs": []},
        "commits/": {"check_runs": []},
        "issues?state=open&labels=ci-broken": [{"number": 74, "title": d.BROKEN_ISSUE, "body": "old"}],
        "issues?": [],
    })
    d.tick(d.GitHub("o/r", token="t", transport=fake), now=NOW, wait_cancel_s=0)
    assert ("PATCH", "issues/74", {"state": "closed"}) in fake.writes
    assert not any(p.endswith("/dispatches") for m, p, b in fake.writes)


def test_health_report_runs_once_a_day_without_cron():
    fake = FakeGitHub({"issues?": [{"number": 1, "updated_at": _iso(60 * 5)}]})
    gh = d.GitHub("o/r", token="t", transport=fake)
    assert not d.health_report_due(gh, 23, now=NOW) and d.health_report_due(gh, 4, now=NOW)
    assert d.health_report_due(d.GitHub("o/r", token="t", transport=FakeGitHub({"issues?": []})), 23, now=NOW)


def test_log_redirects_to_another_host_drop_the_token():
    import urllib.request
    h = d._NoAuthOffHost()
    req = urllib.request.Request("https://api.github.com/repos/o/r/actions/jobs/1/logs",
                                 headers={"Authorization": "Bearer secret", "Accept": "x"})
    off = h.redirect_request(req, None, 302, "Found", {}, "https://blob.example.net/log?sig=1")
    assert "Authorization" not in off.headers and off.headers.get("Accept") == "x"
    same = h.redirect_request(req, None, 302, "Found", {}, "https://api.github.com/other")
    assert same.headers.get("Authorization") == "Bearer secret"

# SPDX-License-Identifier: GPL-3.0-or-later
"""CI doctor: keeps orrun-fx's GitHub Actions moving without a person (or a Claude thread) nursing it.

Run every 15 minutes by .github/workflows/ci-doctor.yml (schedule only: no workflow_run, see
tests/cloud/test_runner_security.py). Standard library only. Each tick it:

``watchdog``  cancels a run whose job has been going far past its usual time (2.5x its median successful
              duration, at least 20 minutes more), then re-runs it once. Per-job ``timeout-minutes`` and the
              per-test pytest-timeout are the first line; this catches the rest (e.g. a runner that stops
              talking but never fails).
``retry``     re-runs, once, the failed jobs of a run that failed for an outside reason: a runner that was
              lost, a package mirror (apt 403), a download, a pod that did not start, a crash (exit 137/139/134).
              A failing test is not retried here: pytest already reran it once inside the job
              (pytest-rerunfailures), so a test failure that is still red is a real failure.
``flaky``     reads the "flaky test" warnings that tests/conftest.py writes when a test failed and then passed
              on its rerun, and opens one issue per test (label ``flaky``). An open ``flaky`` issue quarantines
              the test: the tests workflow passes its id to pytest, which skips it on pull requests and still
              runs it nightly. Closing the issue ends the quarantine.
``broken``    if the newest finished ``tests`` run on main failed in its tests, opens (or updates) one
              ``ci-broken`` issue naming the failing tests, so exactly one thread owns the fix (CLAUDE.md).
``report``    a short CI health report for the last N hours, in the job summary and in the pinned
              "CI health" issue (updated in place, once a day).

Usage::

    python -m orrunfx.cloud.ci_doctor tick --repo OWNER/NAME [--dry-run]
    python -m orrunfx.cloud.ci_doctor report --repo OWNER/NAME [--hours 24] [--issue]

Environment: ``GITHUB_TOKEN`` with actions: write, issues: write, checks: read.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from typing import Any, Callable, Iterable

GITHUB_API = "https://api.github.com"
# Workflows the doctor looks after. sound-reference and look-test are long by design and started by hand.
WATCHED = ("tests", "windows-app", "ui-stress", "gpu-tests", "components", "gpu-image", "mutation")
RETRYABLE = ("tests", "windows-app", "ui-stress", "gpu-tests", "components", "gpu-image")
# Workflows whose runner label includes the attempt number (a fresh pod per attempt): re-run them whole,
# or the test job would wait for a pod that the skipped start job never made.
RERUN_WHOLE = ("gpu-tests", "look-test")
OVERDUE_FACTOR = 2.5
OVERDUE_MIN_EXTRA = 20.0  # minutes over the median before a job counts as stuck
OVERDUE_DEFAULT = 90.0  # minutes, for a job with no successful history yet
FLAKY_TITLE = "flaky test"  # annotation title written by tests/conftest.py
FLAKY_ISSUE = "Flaky test: "
BROKEN_ISSUE = "CI broken on main"
HEALTH_ISSUE = "CI health"
CRASH_EXIT = re.compile(r"exit code (137|139|134|143|-1073741819|3221225477)\b")
LOST_RUNNER = re.compile(r"runner has received a shutdown signal|lost communication with the server|"
                         r"The operation was canceled|runner .* did not connect|No space left on device", re.I)
# Steps that set the machine up rather than test our code: their failure is the outside world's fault.
INFRA_STEP = re.compile(r"set up|checkout|setup-python|setup-uv|install|system librar|apt|fetch|download|cache|"
                        r"start|wait-runner|runner|pod|curl|docker|login|nvidia-smi|python \d", re.I)

Transport = Callable[[str, str, dict, "bytes | None"], tuple[int, bytes]]


def _parse(ts: str | None) -> _dt.datetime | None:
    return _dt.datetime.fromisoformat(ts.replace("Z", "+00:00")) if ts else None


def minutes(a: str | None, b: str | None) -> float | None:
    s, e = _parse(a), _parse(b)
    return None if s is None or e is None else (e - s).total_seconds() / 60


# ---------------------------------------------------------------------------------------------- decisions
def job_key(workflow: str, job_name: str) -> str:
    """Matrix jobs keep their full name ("windows-latest / Python 3.13"): each has its own usual time."""
    return f"{workflow} :: {job_name}"


def usual_minutes(history: Iterable[tuple[str, float]]) -> dict[str, float]:
    """Median successful duration per job key."""
    by: dict[str, list[float]] = defaultdict(list)
    for key, m in history:
        by[key].append(m)
    return {k: statistics.median(v) for k, v in by.items() if v}


def overdue_limit(usual: float | None) -> float:
    if usual is None:
        return OVERDUE_DEFAULT
    return max(usual * OVERDUE_FACTOR, usual + OVERDUE_MIN_EXTRA)


def is_overdue(job: dict, usual: float | None, now: _dt.datetime) -> bool:
    if job.get("status") != "in_progress" or not job.get("started_at"):
        return False
    ran = (now - _parse(job["started_at"])).total_seconds() / 60
    return ran > overdue_limit(usual)


def failure_cause(job: dict, log_tail: str = "") -> str:
    """'infra' (retry it), 'tests' (a real failure, already rerun once by pytest) or 'other'."""
    failed = [s["name"] for s in job.get("steps") or [] if s.get("conclusion") == "failure"]
    if CRASH_EXIT.search(log_tail) or LOST_RUNNER.search(log_tail):
        return "infra"
    if not failed:
        return "infra"  # the job died outside any step: runner lost, cancelled by the platform
    if all(INFRA_STEP.search(n) and not re.search(r"\btests?\b|gate", n, re.I) for n in failed):
        return "infra"
    if re.search(r"test|gate|stress", failed[0], re.I):
        return "tests"
    return "other"


def should_retry(run: dict, jobs: list[dict], logs: dict[int, str], newer_run_exists: bool) -> bool:
    """One automatic re-run, only for outside causes, only on the newest run of its branch."""
    if run.get("name") not in RETRYABLE or run.get("conclusion") not in ("failure", "cancelled"):
        return False
    if run.get("run_attempt", 1) > 1 or newer_run_exists:
        return False
    bad = [j for j in jobs if j.get("conclusion") in ("failure", "cancelled")]
    if not bad:
        return False
    if run["conclusion"] == "cancelled":
        # a superseded run (newer commit) is cancelled on purpose; only the watchdog's own cancels come back
        return False
    return all(failure_cause(j, logs.get(j["id"], "")) == "infra" for j in bad if j.get("conclusion") == "failure")


FLAKY_RE = re.compile(r"^(tests/\S+::.+)$")


def flaky_ids(annotations: Iterable[dict]) -> set[str]:
    out = set()
    for a in annotations:
        if (a.get("title") or "").lower() == FLAKY_TITLE:
            m = FLAKY_RE.match((a.get("message") or "").strip().splitlines()[0] if a.get("message") else "")
            if m:
                out.add(m.group(1))
    return out


def quarantine_from_issues(issues: Iterable[dict]) -> list[str]:
    """Open `flaky` issues -> test ids to skip on pull requests (nightly still runs them)."""
    ids = []
    for i in issues:
        if i.get("state", "open") == "open" and i.get("title", "").startswith(FLAKY_ISSUE) and "pull_request" not in i:
            ids.append(i["title"][len(FLAKY_ISSUE):].strip())
    return sorted(set(ids))


def failed_tests(log: str) -> list[str]:
    return sorted(set(re.findall(r"FAILED (tests/\S+)", log)))


# ---------------------------------------------------------------------------------------------- report
def health(runs: list[dict], jobs: list[dict], hours: float, now: _dt.datetime, logs: dict[int, str] | None = None) -> dict:
    """Numbers for the CI health report. `jobs` carry `run_id`; `logs` (optional) are failed jobs' log tails."""
    logs = logs or {}
    since = now - _dt.timedelta(hours=hours)
    rs = [r for r in runs if r.get("name") in WATCHED and _parse(r["created_at"]) >= since]
    ids = {r["id"] for r in rs}
    js = [j for j in jobs if j.get("run_id") in ids]
    runs_by = {r["id"]: r for r in rs}
    done = [r for r in rs if r.get("status") == "completed" and r.get("conclusion") not in ("skipped", None)]
    ok = [r for r in done if r["conclusion"] == "success"]
    causes = Counter()
    for j in js:
        if j.get("conclusion") == "failure":
            causes[failure_cause(j, logs.get(j["id"], ""))] += 1
    # a cancelled job that ran longer than its timeout-ish limit was stuck (superseded runs stop early)
    usual = usual_minutes((job_key(runs_by[j["run_id"]]["name"], j["name"]), m) for j in js
                          if j.get("conclusion") == "success" and (m := minutes(j.get("started_at"), j.get("completed_at"))))
    stuck = 0
    for j in js:
        m = minutes(j.get("started_at"), j.get("completed_at"))
        if j.get("conclusion") == "cancelled" and j.get("runner_name") and m and m > overdue_limit(usual.get(job_key(runs_by[j["run_id"]]["name"], j["name"]))):
            stuck += 1
    queue = sorted(q for j in js if (q := minutes(j.get("created_at"), j.get("started_at"))) is not None and q >= 0)
    pr_tests = sorted(m for r in ok if r["name"] == "tests" and r.get("event") == "pull_request"
                      and (m := minutes(r.get("run_started_at"), r.get("updated_at"))) is not None)
    pct = lambda xs, p: round(xs[min(len(xs) - 1, int(len(xs) * p))], 1) if xs else None  # noqa: E731
    return {
        "hours": hours,
        "runs": len(done),
        "green_first_try": sum(1 for r in ok if r.get("run_attempt", 1) == 1),
        "green_after_retry": sum(1 for r in ok if r.get("run_attempt", 1) > 1),
        "failed": sum(1 for r in done if r["conclusion"] == "failure"),
        "failed_jobs_by_cause": dict(causes),
        "stuck_jobs": stuck,
        "queue_minutes_p50": pct(queue, 0.5),
        "queue_minutes_p90": pct(queue, 0.9),
        "pr_tests_minutes_p50": pct(pr_tests, 0.5),
        "pr_tests_minutes_p90": pct(pr_tests, 0.9),
    }


def report_markdown(h: dict, quarantined: list[str], broken: dict | None) -> str:
    c = h["failed_jobs_by_cause"]
    lines = [
        f"**CI health, last {h['hours']:g} h** ({h['runs']} finished runs)",
        "",
        f"- Green first try: {h['green_first_try']}; green after the doctor's retry: {h['green_after_retry']}; failed: {h['failed']}",
        f"- Failed jobs: {c.get('tests', 0)} real test failures, {c.get('infra', 0)} outside causes (retried once), "
        f"{c.get('other', 0)} other",
        f"- Stuck jobs cancelled: {h['stuck_jobs']}",
        f"- Queue wait: median {h['queue_minutes_p50']} min, p90 {h['queue_minutes_p90']} min",
        f"- PR `tests` run: median {h['pr_tests_minutes_p50']} min, p90 {h['pr_tests_minutes_p90']} min",
        f"- Quarantined flaky tests (skipped on PRs, still run nightly): {len(quarantined)}"
        + ("".join(f"\n  - `{t}`" for t in quarantined) if quarantined else ""),
        f"- Main: {'BROKEN, see ' + broken['html_url'] if broken else 'green'}",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------- GitHub I/O
def _urllib_transport(method: str, url: str, headers: dict, body: bytes | None) -> tuple[int, bytes]:
    req = urllib.request.Request(url, data=body, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


class GitHub:
    def __init__(self, repo: str, token: str | None = None, transport: Transport = _urllib_transport, dry_run=False):
        self.repo, self.token, self.transport, self.dry_run = repo, token or os.environ.get("GITHUB_TOKEN", ""), transport, dry_run
        self.actions: list[str] = []

    def call(self, method: str, path: str, data: dict | None = None, raw: bool = False) -> Any:
        url = path if path.startswith("http") else f"{GITHUB_API}/repos/{self.repo}/{path}"
        if method != "GET" and self.dry_run:
            self.actions.append(f"{method} {path}")
            return {}
        headers = {"Accept": "application/vnd.github+json", "User-Agent": "orrunfx-ci-doctor",
                   "X-GitHub-Api-Version": "2022-11-28"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        body = json.dumps(data).encode() if data is not None else None
        status, out = self.transport(method, url, headers, body)
        if method != "GET":
            self.actions.append(f"{method} {path} -> {status}")
        if status >= 400:
            raise RuntimeError(f"{method} {path}: HTTP {status} {out[:200]!r}")
        if raw:
            return out.decode("utf-8", "replace")
        return json.loads(out) if out else {}

    def runs(self, pages: int = 3, **q) -> list[dict]:
        out = []
        extra = "".join(f"&{k}={v}" for k, v in q.items())
        for p in range(1, pages + 1):
            got = self.call("GET", f"actions/runs?per_page=100&page={p}{extra}")["workflow_runs"]
            out += got
            if len(got) < 100:
                break
        return out

    def jobs(self, run_id: int) -> list[dict]:
        return self.call("GET", f"actions/runs/{run_id}/jobs?per_page=100&filter=latest")["jobs"]

    def log_tail(self, job_id: int, chars: int = 20000) -> str:
        try:
            return self.call("GET", f"actions/jobs/{job_id}/logs", raw=True)[-chars:]
        except RuntimeError:
            return ""

    def issues(self, label: str) -> list[dict]:
        return self.call("GET", f"issues?state=open&labels={label}&per_page=100")

    def ensure_label(self, name: str, color: str, desc: str) -> None:
        try:
            self.call("POST", "labels", {"name": name, "color": color, "description": desc})
        except RuntimeError:
            pass  # 422: it exists


# ---------------------------------------------------------------------------------------------- tick
def _newer_exists(run: dict, runs: list[dict]) -> bool:
    return any(r["name"] == run["name"] and r.get("head_branch") == run.get("head_branch")
               and r.get("event") == run.get("event") and r["created_at"] > run["created_at"] for r in runs)


def rerun_path(run: dict) -> str:
    return f"actions/runs/{run['id']}/" + ("rerun" if run.get("name") in RERUN_WHOLE else "rerun-failed-jobs")


def tick(gh: GitHub, now: _dt.datetime | None = None, wait_cancel_s: float = 180) -> list[str]:
    now = now or _dt.datetime.now(_dt.timezone.utc)
    notes: list[str] = []
    runs = [r for r in gh.runs() if r["name"] in WATCHED]
    # usual times from recent successful runs (latest 40 successes, any branch)
    history = []
    for r in [r for r in runs if r.get("conclusion") == "success"][:40]:
        for j in gh.jobs(r["id"]):
            m = minutes(j.get("started_at"), j.get("completed_at"))
            if j.get("conclusion") == "success" and m is not None:
                history.append((job_key(r["name"], j["name"]), m))
    usual = usual_minutes(history)

    # watchdog
    for r in [r for r in runs if r["status"] == "in_progress"]:
        for j in gh.jobs(r["id"]):
            u = usual.get(job_key(r["name"], j["name"]))
            if is_overdue(j, u, now):
                ran = minutes(j["started_at"], now.isoformat())
                notes.append(f"watchdog: {r['name']} / {j['name']} ran {ran:.0f} min (usual {u or 0:.0f}); "
                             f"cancelled and re-run: {r['html_url']}")
                gh.call("POST", f"actions/runs/{r['id']}/cancel")
                if r.get("run_attempt", 1) > 1:
                    notes[-1] = notes[-1].replace("cancelled and re-run", "cancelled (already a retry, not re-run)")
                    break
                if not gh.dry_run:
                    end = time.time() + wait_cancel_s
                    while time.time() < end and gh.call("GET", f"actions/runs/{r['id']}")["status"] != "completed":
                        time.sleep(10)
                gh.call("POST", rerun_path(r))
                break

    # retry outside failures, once
    recent = [r for r in runs if r["status"] == "completed" and r.get("conclusion") == "failure"
              and (now - _parse(r["updated_at"])).total_seconds() < 3 * 3600]
    for r in recent:
        if r.get("run_attempt", 1) > 1 or _newer_exists(r, runs):
            continue
        jobs = gh.jobs(r["id"])
        logs = {j["id"]: gh.log_tail(j["id"], 4000) for j in jobs if j.get("conclusion") == "failure"}
        if should_retry(r, jobs, logs, newer_run_exists=False):
            notes.append(f"retry: {r['name']} on {r['head_branch']} failed for an outside reason; re-ran it: {r['html_url']}")
            gh.call("POST", rerun_path(r))

    # flaky tests -> one issue each (open issue = quarantined on PRs)
    gh.ensure_label("flaky", "fbca04", "Flaky test: skipped on PRs, still run nightly, until this issue is closed")
    open_flaky = {i["title"]: i for i in gh.issues("flaky")}
    seen_shas = set()
    for r in [r for r in runs if r["name"] in ("tests", "ui-stress") and r["status"] == "completed"
              and (now - _parse(r["updated_at"])).total_seconds() < 3600]:
        if r["head_sha"] in seen_shas:
            continue
        seen_shas.add(r["head_sha"])
        checks = gh.call("GET", f"commits/{r['head_sha']}/check-runs?per_page=100")["check_runs"]
        for c in checks:
            if (c.get("output") or {}).get("annotations_count"):
                anns = gh.call("GET", f"check-runs/{c['id']}/annotations?per_page=100")
                for test in flaky_ids(anns):
                    title = FLAKY_ISSUE + test
                    link = f"{r['html_url']} ({c['name']})"
                    if title in open_flaky:
                        continue
                    notes.append(f"flaky: {test} quarantined (failed, then passed on its rerun): {link}")
                    gh.call("POST", "issues", {"title": title, "labels": ["flaky"], "body": (
                        f"`{test}` failed and then passed when pytest reran it, in {link}.\n\n"
                        "While this issue is open the test is **skipped on pull requests** (still run nightly). "
                        "Fix the cause (usually timing, shared state or test order), then close this issue.\n\n"
                        "One owner: assign yourself before working on it (CLAUDE.md).")})
                    open_flaky[title] = {"title": title}

    # broken main -> one issue with the failing tests
    gh.ensure_label("ci-broken", "d73a4a", "main is red: one owner fixes it; other threads wait or rebase")
    main = [r for r in runs if r["name"] == "tests" and r.get("head_branch") == "main"
            and r["event"] in ("push", "schedule") and r["status"] == "completed" and r.get("conclusion") != "cancelled"]
    broken_open = [i for i in gh.issues("ci-broken") if i["title"] == BROKEN_ISSUE]
    if main:
        last = main[0]
        if last["conclusion"] == "failure":
            jobs = gh.jobs(last["id"])
            bad = [j for j in jobs if j.get("conclusion") == "failure"]
            logs = {j["id"]: gh.log_tail(j["id"]) for j in bad}
            if any(failure_cause(j, logs[j["id"]]) == "tests" for j in bad):
                tests = sorted({t for j in bad for t in failed_tests(logs[j["id"]])})
                body = (f"The newest `tests` run on main failed: {last['html_url']} (commit {last['head_sha'][:7]}).\n\n"
                        + "".join(f"- `{t}`\n" for t in tests[:40])
                        + "\n**One owner:** assign yourself before fixing; other threads wait or rebase on the fix "
                          "instead of fixing it again (CLAUDE.md). The doctor closes this when main is green.")
                if broken_open:
                    gh.call("PATCH", f"issues/{broken_open[0]['number']}", {"body": body})
                else:
                    notes.append(f"broken: main is red in {len(tests)} tests: {last['html_url']}")
                    gh.call("POST", "issues", {"title": BROKEN_ISSUE, "labels": ["ci-broken"], "body": body})
        elif last["conclusion"] == "success" and broken_open:
            notes.append("broken: main is green again; closed the ci-broken issue")
            gh.call("POST", f"issues/{broken_open[0]['number']}/comments", {"body": f"Green again: {last['html_url']}"})
            gh.call("PATCH", f"issues/{broken_open[0]['number']}", {"state": "closed"})
    return notes


def report(gh: GitHub, hours: float, now: _dt.datetime | None = None, to_issue: bool = False) -> str:
    now = now or _dt.datetime.now(_dt.timezone.utc)
    runs = [r for r in gh.runs(pages=5) if r["name"] in WATCHED and _parse(r["created_at"]) >= now - _dt.timedelta(hours=hours)]
    jobs, logs = [], {}
    for r in runs:
        if r.get("conclusion") == "skipped":
            continue
        for j in gh.jobs(r["id"]):
            j["run_id"] = r["id"]
            jobs.append(j)
            if j.get("conclusion") == "failure":
                logs[j["id"]] = gh.log_tail(j["id"], 4000)
    h = health(runs, jobs, hours, now, logs)
    quarantined = quarantine_from_issues(gh.issues("flaky"))
    broken = next((i for i in gh.issues("ci-broken") if i["title"] == BROKEN_ISSUE), None)
    md = report_markdown(h, quarantined, broken)
    if to_issue:
        gh.ensure_label("ci-health", "0e8a16", "Daily CI health report (the CI doctor edits it in place)")
        existing = gh.issues("ci-health")
        if existing:
            gh.call("PATCH", f"issues/{existing[0]['number']}", {"body": md})
        else:
            gh.call("POST", "issues", {"title": HEALTH_ISSUE, "labels": ["ci-health"], "body": md})
    return md


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m orrunfx.cloud.ci_doctor")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tick", help="watchdog, retry, flaky quarantine, broken-main issue")
    t.add_argument("--repo", required=True)
    t.add_argument("--dry-run", action="store_true")
    rp = sub.add_parser("report", help="CI health report")
    rp.add_argument("--repo", required=True)
    rp.add_argument("--hours", type=float, default=24)
    rp.add_argument("--issue", action="store_true", help="also write it to the pinned 'CI health' issue")
    q = sub.add_parser("quarantine", help="print the quarantined test ids (open 'flaky' issues), one per line")
    q.add_argument("--repo", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "tick":
        gh = GitHub(a.repo, dry_run=a.dry_run)
        notes = tick(gh)
        out = "\n".join(f"- {n}" for n in notes) or "- nothing to do"
        print(out)
        if a.dry_run:
            print("\n".join(gh.actions))
        _summary("### CI doctor\n" + out)
    elif a.cmd == "report":
        md = report(GitHub(a.repo), a.hours, to_issue=a.issue)
        print(md)
        _summary(md)
    elif a.cmd == "quarantine":
        try:
            print("\n".join(quarantine_from_issues(GitHub(a.repo).issues("flaky"))))
        except Exception as e:  # never let the quarantine lookup fail a test run
            print(f"quarantine lookup failed: {e}", file=sys.stderr)
    return 0


def _summary(md: str) -> None:
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(md + "\n")


if __name__ == "__main__":
    sys.exit(main())

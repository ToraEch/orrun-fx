"""CI must not start duplicate or stale runs: they queue behind each other and slow every thread."""

import re
from pathlib import Path

import pytest
import yaml

WORKFLOWS = sorted((Path(__file__).resolve().parents[2] / ".github" / "workflows").glob("*.yml"))


def _load(path):
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data, data.get("on", data.get(True))  # PyYAML reads the bare key `on` as True


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_no_push_and_pull_request_double_run(path):
    # A push to a PR branch plus the pull_request event would test the same commit twice.
    _, on = _load(path)
    if isinstance(on, dict) and "push" in on and "pull_request" in on:
        assert (on["push"] or {}).get("branches") == ["main"], path.name


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_newer_commit_cancels_older_run(path):
    data, on = _load(path)
    if not isinstance(on, dict) or not ({"push", "pull_request"} & set(on)):
        return
    conc = data.get("concurrency")
    assert conc, f"{path.name} has no concurrency group"
    if path.name in ("gpu-image.yml", "ci-doctor.yml"):  # one queue on purpose (:latest image; doctor ticks)
        return
    assert "github.ref" in conc["group"] or "github.run_id" in conc["group"], path.name
    if "pull_request" in on:
        assert conc["cancel-in-progress"] not in (False, "false"), path.name


# Owned by other threads and still cancelling running push runs (zozo-release: fixed in PR 63); remove when fixed.
MAIN_CANCEL_TODO = {"zozo-release.yml", "look-test.yml"}


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_a_running_main_check_always_finishes(path):
    # Cancelling a running main run whenever the next merge landed left main with no finished tests or
    # GPU run for hours (December 2026, issue 74), so nobody saw it was red. On main only a *waiting* run is
    # replaced by the newer merge (GitHub keeps one pending run per group); a running one always finishes.
    data, on = _load(path)
    if not isinstance(on, dict) or "push" not in on or path.name in MAIN_CANCEL_TODO:
        return
    cancel = data["concurrency"]["cancel-in-progress"]
    assert cancel in (False, "${{ github.event_name == 'pull_request' }}", "${{ github.event_name != 'push' }}"), path.name



# Contexts GitHub allows per key (docs: "Context availability"). Using another one makes the whole file
# invalid: the workflow then fails at startup on every push, shows its path instead of its name, and runs
# no job (components-clean-install.yml, December 2026: `runner.temp` in a job's env).
_EXPR = re.compile(r"\$\{\{(.*?)\}\}", re.DOTALL)
_NOT_YET = {
    "workflow env": ("runner", "steps", "job", "strategy", "matrix", "needs", "jobs"),
    "job env": ("runner", "steps", "job"),
    "runs-on": ("runner", "steps", "job"),
    "job if": ("runner", "steps", "job", "matrix", "strategy"),
    "concurrency": ("runner", "steps", "job"),
}


def _bad_contexts(value, banned):
    text = yaml.safe_dump(value) if not isinstance(value, str) else value
    found = []
    for expr in _EXPR.findall(text):
        for ctx in banned:
            if re.search(rf"(?<![\w.]){ctx}\.", expr):
                found.append(f"{ctx}. in ${{{{{expr.strip()}}}}}")
    return found


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_workflow_only_uses_contexts_github_allows_there(path):
    data, _ = _load(path)
    bad = _bad_contexts(data.get("env", {}), _NOT_YET["workflow env"])
    bad += _bad_contexts(data.get("concurrency", {}), _NOT_YET["concurrency"])
    for name, job in (data.get("jobs") or {}).items():
        for key, banned in (("env", _NOT_YET["job env"]), ("runs-on", _NOT_YET["runs-on"]),
                            ("if", _NOT_YET["job if"]), ("concurrency", _NOT_YET["concurrency"])):
            if key in job:
                bad += [f"jobs.{name}.{key}: {b}" for b in _bad_contexts(job[key], banned)]
    assert not bad, f"{path.name}: " + "; ".join(bad)


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_every_workflow_has_a_name(path):
    # Without one, an invalid file and a valid one look the same in the run list (just the path).
    data, _ = _load(path)
    assert data.get("name"), path.name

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


# Owned by other threads and still cancelling running push runs; remove a name when fixed.
MAIN_CANCEL_TODO = {"look-test.yml"}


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


def test_pull_requests_get_a_quick_windows_check():
    path = next(p for p in WORKFLOWS if p.name == "tests.yml")
    data, on = _load(path)
    assert "schedule" in on  # nightly full run
    win = data["jobs"]["test-windows"]
    assert win["strategy"]["matrix"]["python"] == (
        "${{ fromJSON(github.event_name == 'pull_request' && '[\"3.13\"]' || '[\"3.12\", \"3.13\"]') }}")
    tests = [st for st in win["steps"] if "pytest" in st.get("run", "")]
    assert len(tests) == 2  # parallel, then the timing-sensitive ones alone
    for st in tests:
        assert st["env"]["QUICK"] == "${{ github.event_name == 'pull_request' && 'not slow and ' || '' }}"
        assert '-m "${QUICK}' in st["run"]


def test_installer_on_prs_only_when_its_inputs_change():
    data, _ = _load(next(p for p in WORKFLOWS if p.name == "windows-app.yml"))
    job = data["jobs"]["installer"]
    assert job["name"] == "build, install and self-test"  # required check name on main
    assert job["needs"] == "changes" and job["if"] == "needs.changes.outputs.installer == 'true'"
    script = data["jobs"]["changes"]["steps"][0]["run"]
    for path in ("packaging/", "pyproject", "src/orrunfx/app/", "windows-app"):
        assert path in script
    assert 'installer=true" >> "$GITHUB_OUTPUT"; exit 0' in script  # pushes to main always build


def test_docs_only_prs_skip_tests_but_still_report_required_checks():
    data, _ = _load(next(p for p in WORKFLOWS if p.name == "tests.yml"))
    jobs = data["jobs"]
    files = next(st for st in jobs["where"]["steps"] if st.get("id") == "files")["run"]
    assert "\\.md$|^docs/|^LICENSE" in files and "code=false" in files
    gate = "needs.where.outputs.code == 'true'"
    # Matrix jobs carry required check names: a skipped matrix job never reports them, so these
    # jobs always run and skip their steps instead.
    for name in ("test", "test-windows"):
        assert "if" not in jobs[name] and jobs[name]["needs"] == "where"
        # (a failure() step only uploads golden-image diffs, which a docs-only run never has)
        assert all(st["if"].startswith(gate) or st["if"] == "failure()" for st in jobs[name]["steps"])
    assert "'ubuntu-latest'" in jobs["test-windows"]["runs-on"]
    for name in ("zozo", "blender", "audio"):  # single-name jobs may simply be skipped
        assert jobs[name]["if"] == gate
def test_pod_install_picks_up_new_dev_dependencies():
    # The prebuilt image lags behind pyproject.toml until gpu-image rebuilds it; --no-deps made
    # pods fail on a dependency added in between (pyyaml, December 2026).
    text = next(p for p in WORKFLOWS if p.name == "gpu-tests.yml").read_text(encoding="utf-8")
    assert "--no-deps" not in text
    assert '/opt/venv/bin/python\n            "$VPY" -m pip install -q -e ./packages/splatchar -e ".[dev]"' in text


def test_gpu_tests_on_the_pc_use_python_3_13():
    """Obelisk's system Python (3.14) lacks wheels for some deps; the PC venv must come from uv's 3.13."""
    wf = yaml.safe_load((Path(__file__).resolve().parents[2] / ".github/workflows/gpu-tests.yml").read_text(encoding="utf-8"))
    steps = wf["jobs"]["test"]["steps"]
    assert any("setup-uv" in str(s.get("uses", "")) for s in steps)
    install = next(s for s in steps if s.get("name") == "Install")["run"]
    assert "uv venv --seed --python 3.13" in install

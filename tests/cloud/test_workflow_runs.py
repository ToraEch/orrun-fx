"""CI must not start duplicate or stale runs: they queue behind each other and slow every thread."""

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
    if path.name == "gpu-image.yml":  # publishes :latest, so builds finish in order instead
        return
    assert "github.ref" in conc["group"], path.name
    assert conc["cancel-in-progress"] not in (False, "false"), path.name


def test_only_main_publishes_the_pod_image():
    _, on = _load(next(p for p in WORKFLOWS if p.name == "gpu-image.yml"))
    assert on["push"]["branches"] == ["main"]


@pytest.mark.parametrize("name,label", [("gpu-tests.yml", "gpu"), ("sound-reference.yml", "sound-reference")])
def test_other_labels_do_not_start_a_run(name, label):
    text = next(p for p in WORKFLOWS if p.name == name).read_text(encoding="utf-8")
    assert f"github.event.label.name == '{label}'" in text


def test_windows_tests_keep_required_names_and_fall_back_to_github():
    data, _ = _load(next(p for p in WORKFLOWS if p.name == "tests.yml"))
    win = data["jobs"]["test-windows"]
    assert win["name"] == "windows-latest / Python ${{ matrix.python }}"  # main requires these check names
    assert "fromJSON(needs.where.outputs.windows)" in win["runs-on"]
    pick = data["jobs"]["where"]["steps"][-1]
    assert "pick-ci" in pick["run"] and pick["env"]["GH_RUNNER_PAT"].startswith("${{ secrets.")
    # setup-python's MSI installer needs admin on the PC: there Python comes from uv instead
    steps = {s.get("uses", s.get("name")): s.get("if") for s in win["steps"]}
    assert steps["actions/setup-python@v5"].endswith("(runner.environment == 'github-hosted')")
    assert steps["astral-sh/setup-uv@v6"].endswith("(runner.environment == 'self-hosted')")


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_apt_update_skips_the_microsoft_repo(path):
    # GitHub's Ubuntu image lists packages.microsoft.com, which started answering 403 (December 2026)
    # and failed every apt-get update. None of our packages come from it.
    for line in path.read_text(encoding="utf-8").splitlines():
        if "apt-get update" in line:
            assert "rm -f /etc/apt/sources.list.d/microsoft-prod.*" in line, (path.name, line)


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
    assert '/opt/venv/bin/python\n            "$VPY" -m pip install -q -e ".[dev]"' in text


def test_gpu_tests_on_the_pc_use_python_3_13():
    """Obelisk's system Python (3.14) lacks wheels for some deps; the PC venv must come from uv's 3.13."""
    wf = yaml.safe_load((Path(__file__).resolve().parents[2] / ".github/workflows/gpu-tests.yml").read_text(encoding="utf-8"))
    steps = wf["jobs"]["test"]["steps"]
    assert any("setup-uv" in str(s.get("uses", "")) for s in steps)
    install = next(s for s in steps if s.get("name") == "Install")["run"]
    assert "uv venv --seed --python 3.13" in install

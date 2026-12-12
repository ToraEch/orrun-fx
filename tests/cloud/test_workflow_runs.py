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

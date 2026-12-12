# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared test setup: heavy-test switches and Hypothesis profiles.

Fast tests run on every PR. Heavy ones are marked and skipped unless asked for:

    pytest --nightly          # soak, huge-scene, long fuzz, AI agent (nightly on the 4090)
    pytest --gpu              # CUDA-only tests (CPU vs GPU agreement, GPU limits)
    pytest --update-goldens   # accept the current renders as the new golden images

Or set ORRUNFX_NIGHTLY=1 / ORRUNFX_GPU=1. ORRUNFX_FUZZ_SCALE multiplies the
number of Hypothesis examples (nightly uses 100).
"""

from __future__ import annotations

import os

import pytest

try:
    from hypothesis import HealthCheck, settings
except ImportError:  # a job that installs only what its own tests need (e.g. the Blender render job)
    settings = None

if settings is not None:
    settings.register_profile(
        "orrunfx",
        deadline=None,  # first calls JIT-compile Warp kernels
        suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large, HealthCheck.function_scoped_fixture],
        print_blob=True,  # failures print a blob that replays them exactly
    )
    if os.environ.get("ORRUNFX_HYPOTHESIS_DB"):  # nightly: remember failing examples between runs
        from hypothesis.database import DirectoryBasedExampleDatabase

        settings.register_profile("orrunfx-db", settings.get_profile("orrunfx"),
                                  database=DirectoryBasedExampleDatabase(os.environ["ORRUNFX_HYPOTHESIS_DB"]))
        settings.load_profile("orrunfx-db")
    else:
        settings.load_profile("orrunfx")


def pytest_addoption(parser):
    parser.addoption("--nightly", action="store_true", help="run heavy nightly tests (soak, huge scenes, agent)")
    parser.addoption("--gpu", action="store_true", help="run CUDA-only tests")
    parser.addoption("--update-goldens", action="store_true", help="rewrite golden images from this run")


def _on(config, opt: str, env: str) -> bool:
    return config.getoption(opt) or os.environ.get(env, "") not in ("", "0")


def pytest_configure(config):
    if _on(config, "--nightly", "ORRUNFX_NIGHTLY"):
        os.environ["ORRUNFX_STRICT_TIMING"] = "1"  # speed limits fail only nightly (orrunfx_testing.check_speed)


# Quarantine: CI passes the ids of tests with an open `flaky` issue (orrunfx.cloud.ci_doctor). They are skipped
# on pull requests so a flaky test cannot block unrelated work, and still run nightly until the issue is closed.
_QUARANTINE = {t.strip() for t in os.environ.get("ORRUNFX_QUARANTINE", "").splitlines() if t.strip()}

# Flaky tests: CI reruns a failed test once (pytest-rerunfailures, --reruns 1). One that fails and then passes
# is reported as a GitHub warning titled "flaky test"; the CI doctor turns it into an issue (= quarantine).
_RERUN: set[str] = set()
_FLAKY: set[str] = set()


def pytest_runtest_logreport(report):
    if report.outcome == "rerun":
        _RERUN.add(report.nodeid)
    elif report.when == "call" and report.passed and report.nodeid in _RERUN:
        _FLAKY.add(report.nodeid)


def pytest_terminal_summary(terminalreporter):
    if not _FLAKY:
        return
    terminalreporter.section("flaky tests (failed, then passed on their rerun)")
    for nodeid in sorted(_FLAKY):
        terminalreporter.write_line(nodeid)
        if os.environ.get("GITHUB_ACTIONS"):
            msg = nodeid.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
            terminalreporter.write_line(f"::warning title=flaky test::{msg}")


_ONE_WORKER_MODULES = {"test_cloth_gate.py", "test_fluid_tank_gate.py", "test_pod_crash_gate.py"}

# Slow tests that run only on the CPU (device="cpu"). The CPU CI jobs run them on every PR; the GPU job
# deselects them (-m "not cpu_heavy") so its time goes to tests that touch CUDA.
_CPU_HEAVY = (
    "tests/coupling/test_cloth_gate.py::",
    "tests/coupling/test_fluid_tank_gate.py::test_gate_check",
    "tests/coupling/test_fluid_tank_gate.py::test_repeatable[cpu]",
    "tests/coupling/test_pod_crash_gate.py::test_hull_and_liquid_pass",
    "tests/solvers/test_cloth_vbd.py::test_heavy_buckle_loads_its_strap",
    "tests/solvers/test_cloth_vbd.py::test_heavy_buckle_hangs_and_stays_pinned",
    "tests/solvers/test_cloth_vbd.py::test_reaction_forces_carry_the_cloth_weight",
    "tests/solvers/test_cloth_vbd.py::test_bending_stiffness_holds_a_cantilever",
    "tests/fuzz/test_fuzz_cloth.py::",
    "tests/audio/modal/test_phase2.py::test_dragging_makes_sound_only_while_it_slides",
    "tests/audio/foley/test_foley.py::test_ten_thousand_events_render_quickly",
)


def pytest_collection_modifyitems(config, items):
    nightly = _on(config, "--nightly", "ORRUNFX_NIGHTLY")
    gpu = _on(config, "--gpu", "ORRUNFX_GPU")
    for item in items:
        if "nightly" in item.keywords and not nightly:
            item.add_marker(pytest.mark.skip(reason="heavy test: run with --nightly"))
        if item.nodeid in _QUARANTINE and not nightly:
            item.add_marker(pytest.mark.skip(reason="quarantined as flaky (open `flaky` issue); runs nightly"))
        if "gpu" in item.keywords and not gpu:
            item.add_marker(pytest.mark.skip(reason="CUDA test: run with --gpu"))
        if item.nodeid.startswith(_CPU_HEAVY):
            item.add_marker(pytest.mark.cpu_heavy)
        if "zozo" in item.keywords:
            # ZOZO runs one simulation per machine at a time: under pytest-xdist (-n auto --dist loadgroup)
            # all ZOZO tests go to the same worker, so they never run side by side
            item.add_marker(pytest.mark.xdist_group("zozo"))
        elif item.path.name in _ONE_WORKER_MODULES:
            # these modules share one expensive module fixture (a whole gate run, 25-100 s); spread over
            # workers, every worker ran it again, so keep each module on one worker
            item.add_marker(pytest.mark.xdist_group(item.path.stem))

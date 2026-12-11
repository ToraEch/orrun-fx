import os

import pytest

from orrunfx.audio.acoustics import steam


def pytest_collection_modifyitems(config, items):
    if steam.available():
        return
    if os.environ.get("ORRUNFX_REQUIRE_STEAM") == "1":
        raise pytest.UsageError("ORRUNFX_REQUIRE_STEAM=1 but Steam Audio is not installed")
    skip = pytest.mark.skip(reason="Steam Audio not installed (orrunfx-audio fetch-steam-audio)")
    for item in items:
        if "steam" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def _cpu_threads(monkeypatch):
    yield

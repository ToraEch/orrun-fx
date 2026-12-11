# SPDX-License-Identifier: GPL-3.0-or-later
import pytest



@pytest.fixture(autouse=True)
def _modal_cache(tmp_path, monkeypatch):
    """Every test gets its own modal cache, so no test reads another's results."""
    monkeypatch.setenv("ORRUNFX_MODAL_CACHE", str(tmp_path / "modal-cache"))

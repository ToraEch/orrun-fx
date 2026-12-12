"""White furnace (target 1): a white object under a uniform white sky disappears; a grey convex one
shows exactly albedo times the sky."""

import pytest

from orrunrender.bench.run import FURNACE_MAX_ERR, furnace_case


@pytest.mark.parametrize("kind,albedo", [("mesh", 0.8), ("mesh", 1.0), ("gaussian", 0.8), ("gaussian", 1.0)])
def test_furnace(device, kind, albedo):
    r = furnace_case(kind, albedo, 24, 256, device)
    assert r["error"] <= FURNACE_MAX_ERR, r


def test_surfel_shell_furnace(device):
    """Closed surfel shell: light that slips between discs bounces around inside before coming back out,
    so it needs many bounces; with enough of them no energy is lost or made."""
    r = furnace_case("surfel", 1.0, 16, 128, device)
    assert r["error"] <= 0.01, r

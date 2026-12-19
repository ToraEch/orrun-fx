import numpy as np
from snow_reality import failures, stats


def _img(arr):
    return np.clip(arr * 255, 0, 255).astype(np.uint8)


def test_flat_snow_passes_and_noisy_beads_fail():
    rng = np.random.default_rng(0)
    flat = np.full((200, 200, 3), 0.7) + rng.normal(0, 0.012, (200, 200, 3))
    assert failures(stats(_img(flat))) == []
    beads = np.full((200, 200, 3), 0.7) + rng.normal(0, 0.1, (200, 200, 1))
    assert any(f.startswith("hp") for f in failures(stats(_img(beads))))

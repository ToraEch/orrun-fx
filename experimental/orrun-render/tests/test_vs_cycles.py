"""Agreement with Cycles on the same scenes (target 2 and 6). Small images on the CPU, so the bar is
brightness, overall and per block; the GPU benchmark (orrunrender-bench) measures FLIP at full size."""

import numpy as np
import pytest

pytest.importorskip("bpy")
pytestmark = pytest.mark.cycles

from orrunrender.bench import cycles  # noqa: E402
from orrunrender.bench import scenes as S  # noqa: E402
from orrunrender.render import Renderer  # noqa: E402


def blocks(img, n=4):
    h, w, _ = img.shape
    return img.reshape(n, h // n, n, w // n, 3).mean(axis=(1, 3))


@pytest.mark.parametrize("name", ["cornell", "hybrid"])
def test_agrees_with_cycles(device, name):
    scene = S.SCENES[name](width=32, height=32)
    ours = Renderer(scene, device=device).render(1024, chunk=256)
    ref = cycles.render(scene, spp=1024, device="CPU").image
    assert abs(ours.mean() / ref.mean() - 1) < 0.02
    ratio = blocks(ours).sum(-1) / blocks(ref).sum(-1)
    assert np.all(np.abs(ratio - 1) < 0.08), ratio

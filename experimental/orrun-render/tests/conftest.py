import os

import pytest
import warp as wp

wp.config.quiet = True


@pytest.fixture(scope="session")
def device():
    """CPU by default (CI machines have no GPU); ORRUNRENDER_GPU=1 runs the same tests on CUDA."""
    if os.environ.get("ORRUNRENDER_GPU") == "1":
        wp.init()
        if not wp.is_cuda_available():
            pytest.skip("ORRUNRENDER_GPU=1 but no CUDA device")
        return "cuda:0"
    return "cpu"

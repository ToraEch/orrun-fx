# SPDX-License-Identifier: GPL-3.0-or-later
"""The benchmark's Warp kernels agree with the numpy references (run on the CPU)."""

import numpy as np
import pytest

from splatchar.flesh import field as F
from splatchar.sheet import pose_sheet_splats
from splatchar.stub import stub_arm

wp = pytest.importorskip("warp")

from splatchar import bench as B  # noqa: E402
from splatchar.flesh.solver import FleshSolver  # noqa: E402


@pytest.fixture(scope="module")
def arm():
    wp.config.log_level = 30
    wp.init()
    ch = stub_arm(splats=False)
    sheet, bound, _ = B.build_skin(ch, 2000, 4000)
    ch.sheet = sheet
    return ch, sheet, bound


def test_solver_runs_on_the_sheet(arm):
    ch, sheet, _ = arm
    s = FleshSolver()
    s.build(ch, "cpu", sheet=sheet)
    assert s._P == len(sheet) and 0 < s._E <= len(sheet.edges)  # the solver drops duplicate edges
    s.set_pose(ch.skeleton.bind)
    s.step_frame()
    assert np.isfinite(s.points()).all()


def test_field_kernels_match_numpy(arm):
    ch, sheet, _ = arm
    prims = F.posed_primitives(F.make_field(ch))
    v3 = lambda a: wp.array(np.asarray(a, np.float32), dtype=wp.vec3, device="cpu")  # noqa: E731
    f32 = lambda a: wp.array(np.asarray(a, np.float32), dtype=float, device="cpu")  # noqa: E731
    args = [v3(sheet.rest), v3(prims.a), v3(prims.b), f32(prims.ra), f32(prims.rb), f32(prims.k)]
    P = len(sheet)
    out = [wp.zeros(P, dtype=float, device="cpu"), wp.zeros(P, dtype=wp.vec3, device="cpu")]
    cul = [wp.zeros(P, dtype=float, device="cpu"), wp.zeros(P, dtype=wp.vec3, device="cpu")]
    every = wp.array(np.arange(len(prims), dtype=np.int32), dtype=int, device="cpu")
    wp.launch(B.field_dense, P, [*args, 0.01, every], outputs=out, device="cpu")
    P = len(sheet)
    rows = wp.zeros((P, 32), dtype=int, device="cpu")
    count = wp.zeros(P, dtype=int, device="cpu")
    wanted = wp.zeros(P, dtype=int, device="cpu")
    wp.launch(B.cull_rows, P, [*args[:5], float(prims.k.max()) + 0.03], outputs=[rows, count, wanted], device="cpu")
    assert wanted.numpy().max() <= 32 and count.numpy().max() < len(prims)
    ids = [rows, count]
    wp.launch(B.field_culled, P, [*args, *ids, 0.01], outputs=cul, device="cpu")
    d, n = F.sdf(prims, sheet.rest, 0.01)
    assert np.abs(out[0].numpy() - d).max() < 1e-6
    assert np.abs(out[1].numpy() - n).max() < 1e-4
    assert np.abs(cul[0].numpy() - out[0].numpy()).max() < 1e-6
    assert np.abs(cul[1].numpy() - out[1].numpy()).max() < 1e-4


def test_pose_kernel_matches_numpy(arm):
    _, sheet, bound = arm
    A = np.array([[1.3, 0.1, 0.0], [0.0, 0.9, 0.05], [0.0, 0.0, 1.1]])
    posed = sheet.rest @ A.T + [0.01, 0.0, 0.0]
    normals = sheet.rest_normals @ np.linalg.inv(A)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    pos, quat, scale, _ = pose_sheet_splats(sheet, posed, normals, bound)
    origin = sheet.rest.mean(0)
    p = B.SheetPoser(sheet, bound, "cpu")
    x = wp.array((posed - origin).astype(np.float32), dtype=wp.vec3, device="cpu")
    p.pose(x, wp.array(normals.astype(np.float32), dtype=wp.vec3, device="cpu"), tuple(origin))
    assert np.abs(p.pos.numpy() - pos).max() < 1e-5  # the package's GPU tolerance
    q = p.quat.numpy()
    assert np.minimum(np.abs(q - quat).max(1), np.abs(q + quat).max(1)).max() < 1e-4
    assert np.abs(p.scale.numpy() - scale).max() < 1e-6


def test_proxy_groups_mirror():
    g = B.proxy_groups()
    names = {(a, b) for a, b, _ in g}
    assert ("l_uparm", "l_lowarm") in names and ("r_uparm", "r_lowarm") in names
    assert sum(n for *_, n in g) > 80

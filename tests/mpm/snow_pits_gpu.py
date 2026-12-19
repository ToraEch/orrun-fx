"""Pits in a settled powder snow heap's surface (a 4090 check, not collected by pytest).

Drops the shot scene's block (powder_snow, 0.4 m, 0.3 m up) at the shot's cell, lets it settle, then reads each skin
setting's surface from above as a height map: a pit is where the height map lies more than ``DEPTH`` spacings under
its grey closing by a disc of ``CLOSE`` spacings. Prints the pitted share of the heap's top and pits per m^2.
Run: python tests/mpm/snow_pits_gpu.py [dx] [variant ...], variant = name=value,... over ParticleSurface's
module settings (KERNEL_RADIUS, SMOOTH, STRETCH, NEIGHBOURS) and ``radius`` (spacings)."""

import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "..", "src")]

import test_snow as T  # noqa: E402
from scipy import ndimage  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

import orrunfx.mpm.surface as S  # noqa: E402
from orrunfx.mpm import materials as M  # noqa: E402
from orrunfx.simkit import device  # noqa: E402

CLOSE = 3.0  # spacings
DEPTH = 0.6  # spacings
DEFAULTS = {k: getattr(S, k) for k in ("KERNEL_RADIUS", "SMOOTH", "STRETCH", "NEIGHBOURS")}


def pits(core, p, size, sp, radius, lo, hi):
    ps = S.ParticleSurface(core, (0, 0, 0), size, sp, radius=radius)
    ps.build_grid()
    step = sp / 2
    xs, ys, zs = (np.arange(lo[i], hi[i], step) for i in range(3))
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    hgt = np.full(X.shape, np.nan)
    for z in zs[::-1]:
        todo = np.isnan(hgt)
        if not todo.any():
            break
        pts = np.stack([X[todo], Y[todo], np.full(int(todo.sum()), z)], 1)
        hit = ps.distance(pts) < 0
        h = hgt[todo]
        h[hit] = z
        hgt[todo] = h
    inside = ~np.isnan(hgt)
    hg = np.where(inside, hgt, lo[2])
    r = int(round(CLOSE * sp / step))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    closed = ndimage.grey_closing(hg, footprint=(xx * xx + yy * yy) <= r * r)
    top = ndimage.binary_erosion(inside, iterations=r)
    pit = (closed - hg > DEPTH * sp) & top
    n = ndimage.label(pit)[1]
    # particles near the top whose render grains (GRAIN_SPREAD round each) would poke through the skin
    ph = ps.distance(p)
    near = ph > -3.0 * sp
    out = 100.0 * float((ph[near] > -0.75 * sp).mean()) if near.any() else 0.0
    return 100.0 * pit.sum() / max(top.sum(), 1), n / max(top.sum() * step * step, 1e-9), out


def main():
    dx = float(sys.argv[1]) if len(sys.argv) > 1 else 0.01
    variants = sys.argv[2:] or ["radius=1.0", "radius=1.0,KERNEL_RADIUS=4.0", "radius=1.5,KERNEL_RADIUS=4.0",
                                "radius=2.0,KERNEL_RADIUS=4.0", "radius=2.5,KERNEL_RADIUS=4.0", "radius=1.5,KERNEL_RADIUS=3.0"]
    side, h = 0.4, 0.3
    W = 4 * side
    size = (W, W, side + 0.3)
    dev = device.make_device()
    x = T.lattice((W / 2 - side / 2, W / 2 - side / 2, 0.5 * dx), (W / 2 + side / 2, W / 2 + side / 2, side + 0.5 * dx), dx / 2)
    t0 = time.time()
    core, _ = T.make(dev, [(M.resolve("powder_snow"), x, (0, 0, -math.sqrt(2 * T.G * h)))], dx, size)
    T.run(core, 2.5, dt=1 / 60, still=0.01, t_min=1.2)
    p = core.read("x")
    sp = dx / 2
    nn = cKDTree(p).query(p, k=2)[0][:, 1] / sp
    print(f"SNOW_PITS sim {time.time() - t0:.0f} s, {len(p)} particles, height {np.percentile(p[:, 2], 99.5):.3f} m; "
          f"nearest/spacing p50 {np.median(nn):.2f} p99 {np.percentile(nn, 99):.2f}", flush=True)
    lo, hi = p.min(0) - 2 * sp, p.max(0) + 2 * sp
    for spec in variants:
        kw = dict(kv.split("=") for kv in spec.split(","))
        for k, v in DEFAULTS.items():
            setattr(S, k, type(v)(float(kw.get(k, v))))
        t1 = time.time()
        area, per, out = pits(core, p, size, sp, float(kw.get("radius", 1.0)), lo, hi)
        print(f"SNOW_PITS {spec}: pitted {area:.2f}% of the top, {per:.0f} pits/m2, {out:.1f}% of the top particles under 0.75 spacing of skin ({time.time() - t1:.1f} s)", flush=True)
    core.close()


if __name__ == "__main__":
    main()

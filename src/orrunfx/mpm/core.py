# SPDX-License-Identifier: GPL-3.0-or-later
"""The MPM solver on the sims' Vulkan device (``simkit/shaders/mpm.slang``): particle and grid buffers, one
recorded call (colliders' BVH, a copy of the particles, K substeps) replayed with ``simkit.vkreplay``.

No Warp in here: the adapter (``solvers/mpm.py``) moves colliders in and reaction impulses out as numpy, a few
kilobytes per handover. Every result repeats bit for bit on the same GPU (fixed-point scatter; the block pool's
slot order never reaches a number).

A call ``run(dt)`` takes as many substeps as the explicit limit needs: the fastest elastic wave (snow's grows as
it packs, read back from the last call) and the fastest particle or collider may cross ``CFL`` of a cell per
substep. Recordings are kept per substep count. When the material spreads past the block pool, the call is
undone from its copy, the pool doubles and the call runs again.
"""

from __future__ import annotations

import math
import struct
from types import SimpleNamespace

import numpy as np

from ..simkit import device as simdev
from ..simkit.prims import Bvh, Kernels, Mesh, buffer
from ..simkit.vkreplay import MAX_GROUPS_X, Replay

ENTRIES = ("mpm_reset", "mpm_mark", "mpm_args", "mpm_p2g", "mpm_grid", "mpm_g2p", "mpm_save", "mpm_load",
           "mpm_clear_table")
SAVED = 26
BOX, PART = 24, 24
CHUNK = MAX_GROUPS_X * 64  # most threads one dispatch may have (64 per group)
CFL_WAVE = 0.3  # cells an elastic wave may cross per substep
CFL_MOVE = 0.3  # cells a particle may move per substep (the stencil is marked at the substep's start)
NONE = 0xFFFFFFFF
C_OVERFLOW, C_ACTIVE, C_SPEED, C_STIFF = 1, 0, 4, 5
MAX_TABLE = 1 << 28  # domain blocks (1 GB of table): past it the domain is refused with how to cut it
MAX_RECORDINGS = 8


STATE = (("x", 3), ("v", 3), ("C", 9), ("F", 9), ("plast", 2))  # per particle, float32


def key_float(k: int) -> float:
    k = int(k) & 0xFFFFFFFF
    b = (k & 0x7FFFFFFF) if (k & 0x80000000) else (~k & 0xFFFFFFFF)
    return float(np.array([b], np.uint32).view(np.float32)[0])


def blocks_of(x: np.ndarray, origin, dx: float) -> np.ndarray:
    """The 4^3 grid blocks particles at ``x`` touch (their 3^3 stencils), as unique (k, 3) block coordinates."""
    if not len(x):
        return np.zeros((0, 3), np.int64)
    base = np.floor((x - np.asarray(origin)) / dx - 0.5).astype(np.int64)
    out = [np.unique(np.stack([(base[:, a] + (2 * ((o >> a) & 1))) >> 2 for a in range(3)], 1), axis=0)
           for o in range(8)]
    return np.unique(np.concatenate(out), axis=0)


class MpmCore:
    """Particles on a sparse grid of ``nb`` blocks (4^3 nodes of ``dx``) from ``origin``.

    ``mats``: (M, 16) material records (materials.record); ``x``, ``v``: (n, 3); ``mat``: (n,) material slots;
    ``plast``: (n, 2) plastic state at the start. ``wave``: (M,) wave speed of each material at rest (m/s),
    ``hardens``: (M,) whether its stiffness grows (snow: the wave speed scales with the square root).
    """

    def __init__(self, origin, dx: float, nb, mats, x, v, mat, plast, wave, hardens=None, gravity=(0, 0, -9.81),
                 ground=None, ground_mu: float = 0.5, wall_mu: float = 0.3, hi=None, dev=None):
        self.dev = dev if dev is not None else simdev.sim_device()
        self.rp = Replay(self.dev)
        self.k = Kernels.get(self.rp, "mpm.slang", ENTRIES)
        self.origin = np.asarray(origin, np.float64).reshape(3)
        self.dx = float(dx)
        self.nb = np.asarray(nb, np.int64).reshape(3)
        # walls: nodes below origin + 3 dx, and nodes past ``hi`` (default: the last 3 nodes of the grid)
        top = self.nb * 4 - 3
        if hi is not None:
            top = np.minimum(np.floor((np.asarray(hi, np.float64) - self.origin) / dx + 1e-4).astype(np.int64) + 1, top)
        self.wall_hi = top
        if (self.nb < 1).any() or (self.nb > [2047, 2047, 1023]).any():
            raise ValueError(f"MPM domain of {tuple(self.nb * 4)} cells: at most 8188 x 8188 x 4092 (use bigger cells)")
        if int(np.prod(self.nb)) > MAX_TABLE:
            raise ValueError(f"MPM domain of {int(np.prod(self.nb)) * 64:,} cells is too big; use bigger cells "
                             "or a smaller domain")
        self.gravity = tuple(float(g) for g in gravity)
        self.ground = ground  # z of the ground, or None (a tank's floor is a box)
        self.ground_mu, self.wall_mu = float(ground_mu), float(wall_mu)
        self.mats = np.ascontiguousarray(mats, np.float32).reshape(-1, 16)
        self.wave = np.asarray(wave, np.float64).reshape(-1)
        self.hardens = np.zeros(len(self.wave), bool) if hardens is None else np.asarray(hardens, bool)
        x = np.ascontiguousarray(x, np.float32).reshape(-1, 3)
        self.n = len(x)
        self.pmass = float(np.max(self.mats[:, 3])) if len(self.mats) else 1.0
        self.mscale = float(2.0 ** 30 / max(self.pmass, 1e-30))
        self.iscale = float(2.0 ** 28 / max(self.pmass, 1e-30))
        self._x0 = (x.copy(), np.ascontiguousarray(v, np.float32).reshape(-1, 3).copy(),
                    np.ascontiguousarray(mat, np.uint32).reshape(-1).copy(),
                    np.ascontiguousarray(plast, np.float32).reshape(-1, 2).copy())
        dev = self.dev
        n = max(self.n, 1)
        self.bufs = {name: buffer(dev, 4 * n * w) for name, w in (("x", 3), ("v", 3), ("C", 9), ("F", 9),
                                                                  ("plast", 2), ("mat", 1), ("saved", SAVED),
                                                                  ("x0", 3))}
        self.bufs["mats"] = buffer(dev, 0, self.mats)
        self.bufs["table"] = buffer(dev, 4 * int(np.prod(self.nb)))
        self.bufs["counts"] = buffer(dev, 64)
        self._dummy = buffer(dev, 4096)
        # colliders (sized on first use)
        self.n_box = 0
        self.box_bvh = None
        self.n_parts = 0
        self.bricks = None
        self.mesh = None
        self.mesh_thick, self.mesh_mu = 0.0, 0.5
        self.n_tris = 0
        self.n_verts = 0
        self.feel_from = 0
        self.box_speed = 0.0
        self._recs: dict = {}
        self._mesh_built = False
        self.cap = 0
        self._pool = SimpleNamespace(cap=0, box=0)  # what is allocated: not walked by checkpoints, unlike cap
        # the particles' state in numpy for checkpoints (core/checkpoint.py): filled by before_checkpoint
        self.ckpt = {name: np.zeros((self.n, w), np.float32) for name, w in STATE}
        self.substeps_run = 0
        self.calls = 0
        self.grows = 0
        self.last_substeps = 0
        self.max_speed = 0.0
        self.max_stiff = 1.0
        self.reset()

    # -- state ------------------------------------------------------------------------------------------------------
    def reset(self) -> None:
        x, v, mat, plast = self._x0
        n = max(self.n, 1)
        F = np.tile(np.eye(3, dtype=np.float32).reshape(1, 9), (n, 1))
        for name, arr in (("x", x), ("x0", x), ("v", v), ("mat", mat), ("plast", plast), ("F", F[: self.n]),
                          ("C", np.zeros((self.n, 9), np.float32))):
            if len(arr):
                self.bufs[name].copy_from_numpy(np.ascontiguousarray(arr).view(np.uint8).ravel())
        self.max_speed = float(np.max(np.linalg.norm(v, axis=1))) if len(v) else 0.0
        self.max_stiff = 1.0
        want = len(blocks_of(x, self.origin, self.dx))
        self._alloc_pool(max(self.cap, 2 * want + 64))
        self._clear_table()

    def _alloc_pool(self, cap: int) -> None:
        cap = int(min(cap, int(np.prod(self.nb))))
        self.cap = cap
        if cap != self._pool.cap:
            self._pool.cap = cap
            self.bufs["blocks"] = buffer(self.dev, 4 * cap)
            self.bufs["acc"] = buffer(self.dev, 8 * 4 * 64 * cap)
            self.bufs["gv"] = buffer(self.dev, 4 * 4 * 64 * cap)
            self._drop_recordings()
        self._write_info()

    def _drop_recordings(self) -> None:
        """Free the recorded calls (they hold the old buffers' addresses)."""
        for rec in self._recs.values():
            rec.free()
        self._recs.clear()

    def _addr(self, b) -> int:
        return (b if b is not None else self._dummy).device_address

    def _write_info(self) -> None:
        b = self.bufs
        ptrs = [b["x"], b["v"], b["C"], b["F"], b["plast"], b["mat"], b["mats"], b["table"], b["blocks"],
                b["counts"], b["acc"], b["gv"], b.get("boxes"), b.get("planes"), b.get("box_imp"),
                self.box_bvh.info if self.box_bvh is not None else None,
                self.bricks.info if self.bricks is not None else None, b.get("parts"),
                self.mesh.info if self.mesh is not None else None, b.get("mesh_vel"), b["saved"], b.get("tri_thick"),
                b.get("mesh_imp")]
        g = self.ground
        raw = struct.pack("<23Q14i8f8f", *[self._addr(p) for p in ptrs], self.n, self.cap,
                          *[int(v) for v in self.nb], self.n_box, self.n_parts, 1 if self.n_tris else 0,
                          self.feel_from, self.n_verts, *[int(v) for v in self.wall_hi], 0, *[float(v) for v in self.origin],
                          self.dx, 1.0 / self.dx, *self.gravity, self.mscale, self.iscale,
                          float(g) if g is not None else 0.0, self.ground_mu, self.wall_mu, self.mesh_thick,
                          self.mesh_mu, 1.0 if g is not None else 0.0)
        if "info" not in b:
            b["info"] = buffer(self.dev, 512)
        b["info"].copy_from_numpy(np.frombuffer(raw, np.uint8).copy())

    def _push(self, dt: float = 0.0, off: int = 0) -> bytes:
        return struct.pack("<Qfi", self.bufs["info"].device_address, float(dt), int(off))

    def _per_particle(self, rec, kernel: str, dt: float, count: int | None = None) -> None:
        count = self.n if count is None else count
        chunks = list(range(0, max(count, 1), CHUNK))
        for j, off in enumerate(chunks):
            rec.dispatch(self.k[kernel], min(CHUNK, max(count, 1) - off), self._push(dt, off),
                         barrier=j == len(chunks) - 1)

    def _clear_table(self) -> None:
        rec = self.rp.record()
        self._per_particle(rec, "mpm_clear_table", 0.0, int(np.prod(self.nb)))
        rec.end()
        rec.submit()
        self.bufs["counts"].copy_from_numpy(np.zeros(16, np.uint32).view(np.uint8))
        rec.free()
        self._clear_counts_reset()

    def _clear_counts_reset(self) -> None:
        c = np.zeros(16, np.uint32)
        c[12:15] = 1  # one group of the first reset (over no blocks)
        self.bufs["counts"].copy_from_numpy(c.view(np.uint8))

    # -- colliders --------------------------------------------------------------------------------------------------
    def set_boxes(self, boxes: np.ndarray, planes: np.ndarray | None = None) -> None:
        """(B, 24) records: centre 3, rotation 4 (x, y, z, w), half extents 3, velocity 3, angular velocity 3,
        friction, first plane, plane count, feels (1: a body that takes reaction impulses), 4 spare. ``planes``
        (P, 4): (n, d) of convex colliders in their own frame, n . p <= d inside."""
        boxes = np.ascontiguousarray(boxes, np.float32).reshape(-1, BOX)
        nb = len(boxes)
        if nb > self._pool.box:
            cap = self._pool.box = max(16, 1 << int(math.ceil(math.log2(nb))))
            self.bufs["boxes"] = buffer(self.dev, 4 * BOX * cap)
            self.bufs["box_imp"] = buffer(self.dev, 8 * 6 * cap)
            self.bufs["box_lo"] = buffer(self.dev, 12 * cap)
            self.bufs["box_hi"] = buffer(self.dev, 12 * cap)
            self.box_bvh = Bvh(self.rp, cap)
            self._drop_recordings()
        if nb != self.n_box:
            self._drop_recordings()
        self.n_box = nb
        planes = np.zeros((0, 4), np.float32) if planes is None else np.ascontiguousarray(planes, np.float32)
        if len(planes) and ("planes" not in self.bufs or self.bufs["planes"].size < planes.nbytes):
            self.bufs["planes"] = buffer(self.dev, max(planes.nbytes, 1024) * 2)
        if nb:
            self.bufs["boxes"].copy_from_numpy(boxes.view(np.uint8).ravel())
            if len(planes):
                self.bufs["planes"].copy_from_numpy(planes.view(np.uint8).ravel())
            lo, hi = box_bounds(boxes, planes, 0.5 * self.dx)
            self.bufs["box_lo"].copy_from_numpy(lo.view(np.uint8).ravel())
            self.bufs["box_hi"].copy_from_numpy(hi.view(np.uint8).ravel())
            r = np.linalg.norm(boxes[:, 7:10], axis=1)
            self.box_speed = float((np.linalg.norm(boxes[:, 10:13], axis=1) + np.linalg.norm(boxes[:, 13:16], axis=1)
                                    * r).max())
        else:
            self.box_speed = 0.0
        self._write_info()

    def box_impulses(self) -> np.ndarray:
        """(B, 6) impulse and angular impulse (about each box's centre) the material gave each box in the last
        call [N s, N m s]."""
        if not self.n_box:
            return np.zeros((0, 6))
        raw = self.bufs["box_imp"].to_numpy().view(np.int64)[: 6 * self.n_box]
        return (raw.astype(np.float64) / self.iscale).reshape(-1, 6)

    def set_parts(self, bricks, parts: np.ndarray) -> None:
        """Field parts: ``bricks`` a simkit SimBricks of their stores (or None), ``parts`` (J, 24): position 3,
        rotation 4, velocity 3, angular velocity 3, store, contact skin, friction, box lo 3, hi 3 (own frame)."""
        parts = np.ascontiguousarray(parts, np.float32).reshape(-1, PART)
        self.bricks = bricks
        if len(parts) and ("parts" not in self.bufs or self.bufs["parts"].size < parts.nbytes):
            self.bufs["parts"] = buffer(self.dev, max(parts.nbytes, 1024) * 2)
        if len(parts):
            self.bufs["parts"].copy_from_numpy(parts.view(np.uint8).ravel())
        self.n_parts = len(parts) if bricks is not None else 0
        self._write_info()

    def set_mesh(self, points, tris, vel, thickness, friction: float, feel_from: int | None = None) -> None:
        """One deforming mesh: points (V, 3), triangles (T, 3), point velocities (V, 3), contact skin per triangle
        (T,) or one for all [m]. Vertices from ``feel_from`` on take the impulses the material gives them
        (``mesh_impulses``: cloth, two way); the ones before only push (characters' skin)."""
        points = np.ascontiguousarray(points, np.float32).reshape(-1, 3)
        tris = np.ascontiguousarray(tris, np.int32).reshape(-1, 3)
        vel = np.ascontiguousarray(vel, np.float32).reshape(-1, 3)
        nt, nv = len(tris), len(points)
        thick = np.ascontiguousarray(np.broadcast_to(np.asarray(thickness, np.float32), (nt,)), np.float32)
        self.feel_from = nv if feel_from is None else int(feel_from)
        if not nt:
            if self.n_tris:
                self._drop_recordings()
            self.n_tris = self.n_verts = 0
            self._write_info()
            return
        b = self.bufs
        grow = self.mesh is None or nt > self.mesh.capacity or points.nbytes > b["mesh_pts"].size \
            or tris.nbytes > b["mesh_tri"].size
        if grow:
            self.mesh = Mesh(self.rp, max(nt, 64) * 2)
            for name, nbytes in (("mesh_pts", points.nbytes), ("mesh_vel", vel.nbytes), ("mesh_tri", tris.nbytes),
                                 ("tri_thick", thick.nbytes), ("mesh_imp", 2 * points.nbytes)):
                b[name] = buffer(self.dev, max(nbytes, 1024) * 2)
        if grow or nt != self.n_tris or nv != self.n_verts:
            self._drop_recordings()
            self._mesh_built = False
        for name, arr in (("mesh_pts", points), ("mesh_vel", vel), ("mesh_tri", tris), ("tri_thick", thick)):
            b[name].copy_from_numpy(arr.view(np.uint8).ravel())
        self.n_tris, self.n_verts = nt, nv
        self.mesh_thick, self.mesh_mu = float(np.max(thick)), float(friction)
        self._mesh_speed = float(np.max(np.linalg.norm(vel, axis=1))) if len(vel) else 0.0
        self._write_info()

    def mesh_impulses(self) -> np.ndarray:
        """(V, 3) impulses [N s] the material gave each mesh vertex from ``feel_from`` on in the last call (0
        before it)."""
        if not self.n_tris:
            return np.zeros((0, 3))
        raw = self.bufs["mesh_imp"].to_numpy().view(np.int64)[: 3 * self.n_verts]
        out = (raw.astype(np.float64) / self.iscale).reshape(-1, 3)
        out[: self.feel_from] = 0.0
        return out

    # -- stepping ---------------------------------------------------------------------------------------------------
    def substeps_for(self, dt: float) -> int:
        """Substeps a call of ``dt`` seconds takes (see the module docstring)."""
        wave = 0.0
        for w, h in zip(self.wave, self.hardens, strict=True):
            wave = max(wave, w * (math.sqrt(max(self.max_stiff, 1.0)) if h else 1.0))
        g = math.sqrt(sum(x * x for x in self.gravity))
        speed = self.max_speed + g * dt + max(self.box_speed, getattr(self, "_mesh_speed", 0.0) if self.n_tris else 0.0)
        limit = min(CFL_WAVE * self.dx / max(wave, 1e-9), CFL_MOVE * self.dx / max(speed, 1e-9))
        return max(1, math.ceil(dt / limit - 1e-9))

    def _recording(self, k: int, dt: float):
        key = (k, float(dt))
        rec = self._recs.get(key)
        if rec is not None:
            return rec
        if len(self._recs) >= MAX_RECORDINGS:
            old = next(iter(self._recs))
            self._recs.pop(old).free()
        rec = self.rp.record()
        if self.n_box:
            assert self.box_bvh is not None  # made by set_boxes
            self.box_bvh.record_build(rec, self.bufs["box_lo"], self.bufs["box_hi"], self.n_box)
        if self.n_tris:
            assert self.mesh is not None  # made by set_mesh
            if self._mesh_built:
                self.mesh.record_refit(rec)
            else:
                self.mesh.record_build(rec, self.bufs["mesh_pts"], self.bufs["mesh_tri"], self.n_tris)
        self._per_particle(rec, "mpm_save", 0.0, max(self.n, 6 * self.n_box, self.n_verts if self.n_tris else 0))
        h = dt / k
        counts = self.bufs["counts"]
        for _ in range(k):
            rec.dispatch_indirect(self.k["mpm_reset"], counts, 48, self._push(h))
            self._per_particle(rec, "mpm_mark", h)
            rec.dispatch(self.k["mpm_args"], 1, self._push(h))
            self._per_particle(rec, "mpm_p2g", h)
            rec.dispatch_indirect(self.k["mpm_grid"], counts, 32, self._push(h))
            self._per_particle(rec, "mpm_g2p", h)
        rec.end()
        self._recs[key] = rec
        return rec

    def run(self, dt: float) -> int:
        """Advance ``dt`` seconds; returns the substeps taken."""
        if self.n == 0:
            return 0
        k = self.substeps_for(dt)
        while True:
            rec = self._recording(k, dt)
            rec.submit()
            if self.n_tris and not self._mesh_built:
                self._mesh_built = True
                self._recs.pop((k, float(dt)), None)  # the next call refits the tree it built
                rec.free()
            c = self.bufs["counts"].to_numpy().view(np.uint32)[:8]
            if not c[C_OVERFLOW]:
                break
            self._undo_call()
            self._alloc_pool(2 * self.cap)
            self.grows += 1
        self.max_speed = key_float(c[C_SPEED])
        self.max_stiff = key_float(c[C_STIFF]) if c[C_STIFF] else 1.0
        self.substeps_run += k
        self.last_substeps = k
        self.calls += 1
        return k

    def _undo_call(self) -> None:
        rec = self.rp.record()
        self._per_particle(rec, "mpm_load", 0.0)
        rec.end()
        rec.submit()
        rec.free()
        self._clear_table()

    # -- results ----------------------------------------------------------------------------------------------------
    def read(self, name: str) -> np.ndarray:
        w = {"x": 3, "v": 3, "C": 9, "F": 9, "plast": 2}[name]
        return self.bufs[name].to_numpy().view(np.float32)[: self.n * w].reshape(self.n, w).copy()

    def write(self, name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, np.float32).reshape(self.n, -1)
        self.bufs[name].copy_from_numpy(a.view(np.uint8).ravel())

    def before_checkpoint(self) -> None:
        """Copy the particles' state into numpy arrays, which the checkpoint keeps."""
        self.ckpt = {name: self.read(name) for name, _ in STATE}

    def after_restore(self) -> None:
        """Write the restored state back to the GPU, with the block pool the checkpoint had."""
        for name, _ in STATE:
            self.write(name, self.ckpt[name])
        self._drop_recordings()
        self._mesh_built = False  # its tree is built again on this device by the next call
        self._alloc_pool(self.cap)
        self._clear_table()

    def active_blocks(self) -> int:
        return int(min(self.bufs["counts"].to_numpy().view(np.uint32)[2], self.cap))

    def close(self) -> None:
        self._recs.clear()
        self.rp.close()


def box_bounds(boxes: np.ndarray, planes: np.ndarray, pad: float) -> tuple[np.ndarray, np.ndarray]:
    """World boxes (float3 packed) round each collider (its box's corners rotated), padded."""
    c, q, h = boxes[:, 0:3].astype(np.float64), boxes[:, 3:7].astype(np.float64), boxes[:, 7:10].astype(np.float64)
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                  np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                  np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], 1)
    ext = np.einsum("bij,bj->bi", np.abs(R), h)
    lo = (c - ext - pad).astype(np.float32)
    hi = (c + ext + pad).astype(np.float32)
    return np.ascontiguousarray(lo), np.ascontiguousarray(hi)

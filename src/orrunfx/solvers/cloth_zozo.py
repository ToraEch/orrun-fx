# SPDX-License-Identifier: GPL-3.0-or-later
"""Cloth, straps and garment hardware through the ZOZO contact solver.

ZOZO (st-tech ``ppf-contact-solver``, Apache 2.0) is an implicit, intersection
free contact solver for shells, rods and solids. It is the cloth engine's hero
backend: it holds stiff leather at its real bending rigidity (where VBD and
position-based rods droop), and its contact never lets layers pass through.
It runs on NVIDIA GPUs (CUDA, Windows and Linux) and has a CPU backend.

How it plugs in:

* ZOZO is driven frame by frame (``run_until_frame``), held between frames.
  This solver is stepped by the scheduler like any other, accumulates time,
  and advances ZOZO to each frame as the clock crosses it.
* Keyframed colliders (``AnimatedBox``) are scripted into ZOZO up front from
  their keys, so they move exactly as the ``anim`` solver moves them. Strap
  patches riveted to them follow the same script.
* Seams are ZOZO stitches. The sewing phase runs without gravity.
* Hardware is a stiff solid with its material's density; strap ends are held
  on it by ties (no stiffness, exact).
* Coupling is one way (colliders drive the cloth). Colliders owned by a
  simulated solver (rigid bodies) are not supported yet and raise an error.

Material mapping (verified against the elastica for a leather cantilever at
1x, 10x and 100x bending rigidity, independent of resolution and density):
``density`` = areal density, ``young-mod`` = stretch / density with the StVK
membrane (a hanging weight gives the strap tension it should), and
``bend`` = 1.2e5 * D / density for a bending rigidity D in N m.

Install: set ``ORRUNFX_ZOZO_ROOT`` to a ZOZO source tree with a build in
``target/<backend>/release`` or to an unzipped release.
"""

from __future__ import annotations

import atexit
import itertools
import math
import os
import sys
import time
import weakref

import numpy as np

from ..cloth import materials as mats
from ..cloth.hardware import volume as hardware_volume
from ..cloth.layers import box_obstacle, check_layers, stack_layers, vertex_layers
from ..cloth.pattern import build_garment, euler_matrix, folded_rest, lay_strap, place, strap_length, strip_mesh
from ..scene.scene import AnimatedBox, Attachment, Garment, Hardware, Keyframe, MeshCollider, Scene, Strap

BEND_SCALE = 1.2e5  # ZOZO "bend" per (N m of rigidity / kg m^-2 of areal density)
# ZOZO young-mod (per density) for hardware solids. Stiff enough to read as rigid under strap loads
# (steel: E = 2.4e8 Pa), and not stiffer: from about 1e5 ZOZO's Newton solve under-converges and the
# piece moves as if through syrup (at 1e6 a dropped buckle fell at 1 cm/s instead of in free fall).
HARDWARE_STIFFNESS = 3.0e4
COLLIDER_FRICTION = 0.5
# Snaps are two-point rods tied to the points they join (ZOZO cannot add a constraint to a running
# simulation, so the rod is there from the start, slack, and its stiffness and rest length are keyed).
SNAP_GAP = 0.001  # m: how far apart a shut snap holds its two points
SNAP_SPEED = 0.5  # m/s: how fast a shutting snap draws them together
SNAP_DENSITY = 1.0e-4  # kg/m2: the snap's own mass is next to nothing
SNAP_OFF = 1.0e-6  # young-mod of an open snap: no force to speak of
SNAP_ARM = 0.004  # m: the least length of the two arms a snap holds on to its first half's cloth with
SNAP_ARM_MAX = 0.05  # m: the most
SNAP_POISSON = 0.25
SNAP_RAMP = 0.02  # s over which a snap's hold comes on or lets go
# ZOZO "pressure" per pascal: a free sheet under ZOZO pressure p accelerates at p / (3 x its areal density),
# measured on silk and denim without air drag, so a pressure in pascals is passed three times over
PRESSURE_SCALE = 3.0
KEY_RATE = 60.0  # Hz at which keyframed colliders are sampled into ZOZO pin scripts

_BOX_CORNERS = np.array(list(itertools.product((-1.0, 1.0), repeat=3)))
# six tetrahedra sharing the (-,-,-) to (+,+,+) diagonal (corner index = 4x + 2y + z)
_BOX_TETS = np.array([[0, 4, 6, 7], [0, 4, 5, 7], [0, 2, 6, 7], [0, 2, 3, 7], [0, 1, 5, 7], [0, 1, 3, 7]])
_BOX_FACES = np.array(
    [
        [0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5],  # x- and x+
        [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],  # y- and y+
        [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3],  # z- and z+
    ]
)  # fmt: skip


_LIVE: weakref.WeakSet = weakref.WeakSet()


@atexit.register
def _close_all() -> None:
    for s in list(_LIVE):
        s.close()


def zozo_root() -> str | None:
    root = os.environ.get("ORRUNFX_ZOZO_ROOT")
    return root if root and os.path.isdir(os.path.join(root, "frontend")) else None


def available() -> tuple[bool, str]:
    root = zozo_root()
    if root is None:
        return False, "ZOZO contact solver not found: set ORRUNFX_ZOZO_ROOT to a ZOZO tree or release (see docs/CLOTH.md)"
    try:
        _frontend()
    except Exception as e:  # noqa: BLE001 - report any import failure as the reason
        return False, f"ZOZO at {root} does not load: {e}"
    return True, f"ZOZO contact solver at {root}"


def has_buckling() -> bool:
    """Whether the loaded ZOZO is Orrun FX's build, which adds buckling to shell bending.

    Upstream ZOZO has no buckling; Orrun FX builds ZOZO with a small patch (packaging/zozo/buckling.patch)
    that adds the ``bend-buckle-ratio`` and ``bend-buckle-curvature`` shell parameters.
    """
    _frontend()
    from frontend import _param_  # type: ignore[import-not-found]

    return "bend-buckle-ratio" in _param_.object_param("tri")


GUARD_MARKER = ".ppf-selfcontained"


def drop_write_guard(root: str) -> bool:
    """Delete the marker that makes a packaged ZOZO release refuse writes outside its own folder.

    A release carries ``.ppf-selfcontained`` at its root. With it, ``import frontend`` adds an audit
    hook to the whole Python process that refuses every write outside the ZOZO folder (caches, renders,
    project files), and the solver confines its own output the same way. Orrun FX runs ZOZO inside its
    own process and writes its caches elsewhere, so it removes the marker when it installs or loads ZOZO
    (Tora's decision, 2026-12-12). Returns whether a marker was removed.
    """
    marker = os.path.join(root, GUARD_MARKER)
    if os.path.isfile(marker):
        os.remove(marker)
        return True
    return False


def _frontend():
    root = zozo_root()
    if root is None:
        raise ImportError("ORRUNFX_ZOZO_ROOT is not set")
    if "frontend" not in sys.modules:
        drop_write_guard(root)  # before the import: the hook it adds cannot be removed
    if root not in sys.path:
        sys.path.insert(0, root)
    import frontend

    return frontend


def box_mesh(half_extents) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vertices, outward surface triangles and tetrahedra of a box centred at the origin."""
    v = _BOX_CORNERS * np.asarray(half_extents, float)
    return v, _BOX_FACES.copy(), _BOX_TETS.copy()


def frame_mesh(half_extents, bar: float, slots: int = 1, prong: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vertices, outward surface triangles and tetrahedra of a buckle frame centred at the origin.

    The frame is a rectangular ring in the xy plane, ``bar`` wide, as deep as ``2 * half_extents[2]``
    along z, the way a strap passes through it. With two slots a centre bar runs along x between them
    (a slide or tri-glide). ``prong`` > 0 adds a bar that wide along y across the middle of a one-slot
    frame: the tongue of a belt buckle, which goes through a hole in the strap.
    Built from boxes on one grid, split the same way, so neighbours share faces.
    """
    hx, hy, hz = map(float, half_extents)
    if slots not in (1, 2):
        raise ValueError("a buckle frame has one or two slots")
    if not (0 < bar < hx and (2 if slots == 1 else 3) * bar < 2 * hy):
        raise ValueError("buckle frame: the bars leave no opening")
    if prong and (slots != 1 or not 0 < prong < 2 * (hx - bar)):
        raise ValueError("buckle frame: a prong goes across a one-slot frame and must leave room beside it")
    xs = [-hx, -hx + bar, *((-prong / 2, prong / 2) if prong else ()), hx - bar, hx]
    ys = [-hy, -hy + bar, hy - bar, hy] if slots == 1 else [-hy, -hy + bar, -bar / 2, bar / 2, hy - bar, hy]
    zs = [-hz, hz]
    open_rows = {1} if slots == 1 else {1, 3}  # cells inside the frame
    open_cols = {1, 3} if prong else {1}  # the prong's column stays solid
    index: dict[tuple[int, int, int], int] = {}
    verts: list[tuple[float, float, float]] = []
    tets = []
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            if i in open_cols and j in open_rows:
                continue
            ids = []
            for c in _BOX_CORNERS.astype(int):  # corner order 4x + 2y + z, as in _BOX_TETS
                key = (i + (c[0] > 0), j + (c[1] > 0), int(c[2] > 0))
                if key not in index:
                    index[key] = len(verts)
                    verts.append((xs[key[0]], ys[key[1]], zs[key[2]]))
                ids.append(index[key])
            tets += [[ids[k] for k in t] for t in _BOX_TETS]
    v, t = np.array(verts), np.array(tets)
    count: dict[tuple, list] = {}
    for tet in t:
        for k in range(4):
            face = [tet[m] for m in range(4) if m != k]
            count.setdefault(tuple(sorted(face)), []).append((face, tet[k]))
    faces = []
    for entries in count.values():
        if len(entries) != 1:
            continue
        (a, b, c), opp = entries[0]
        n = np.cross(v[b] - v[a], v[c] - v[a])
        faces.append([a, b, c] if np.dot(n, v[opp] - v[a]) < 0 else [a, c, b])
    return v, np.array(faces), t


def body_frames(m: MeshCollider) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """A mesh collider as (times, frames (K, N, 3), triangles, friction), read from USD or given inline."""
    if m.source:
        from ..scene.usd_character import read_body

        b = read_body(m.source, m.prim, m.start)
        times, frames, tris = b.times, b.frames, b.triangles
    else:
        if not m.points or not m.triangles:
            raise ValueError(f"mesh collider {m.name!r} needs a USD source, or points and triangles")
        times, frames, tris = np.zeros(1), np.asarray(m.points, float)[None], np.asarray(m.triangles, int)
    if tris.min() < 0 or tris.max() >= frames.shape[1]:
        raise ValueError(f"mesh collider {m.name!r}: a triangle names a point it does not have")
    if not 0.0 <= m.friction <= 2.0:
        raise ValueError(f"mesh collider {m.name!r}: friction {m.friction} is outside 0 to 2")
    if m.hold < 0:
        raise ValueError(f"mesh collider {m.name!r}: hold {m.hold} is negative")
    if m.hold > 0 and len(times) > 1:  # the first pose, held, then the shot
        times = np.concatenate([[0.0], np.asarray(times, float) + m.hold])
        frames = np.concatenate([frames[:1], frames])
    # scanned and sculpted bodies carry slivers: ZOZO refuses a zero-area collider triangle, and it stops nothing
    e1 = frames[:, tris[:, 1]] - frames[:, tris[:, 0]]
    e2 = frames[:, tris[:, 2]] - frames[:, tris[:, 0]]
    area = np.linalg.norm(np.cross(e1, e2), axis=-1).min(axis=0) / 2
    tris = tris[area > 1e-10]
    if not len(tris):
        raise ValueError(f"mesh collider {m.name!r} has no triangle with any area")
    return times, frames + np.asarray(m.position, float), tris, float(m.friction)


def _corner_weights(x: np.ndarray, verts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Indices of a piece's eight outer corners and the trilinear weights that place each point of x
    among them (exact for any point: the corners span the piece's box)."""
    c = verts.mean(axis=0)
    axes = np.linalg.svd(verts - c)[2]  # the box's own axes (a hardware mesh is box-like)
    loc = (verts - c) @ axes.T
    lo, hi = loc.min(axis=0), loc.max(axis=0)
    signs = np.array([(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)], float)
    ind = np.array([int(np.argmin(np.linalg.norm(loc - (lo + sg * (hi - lo)), axis=1))) for sg in signs])
    t = ((x - c) @ axes.T - lo) / np.maximum(hi - lo, 1e-12)
    w = np.prod(np.where(signs[None] > 0, t[:, None, :], 1.0 - t[:, None, :]), axis=2)
    return np.tile(ind, (len(x), 1)).astype(np.int64), w


def hardware_path(h: Hardware) -> AnimatedBox | None:
    """A fixed piece with keys, as the keyframed box it moves like (held at its own pose until the first key)."""
    if not (h.fixed and h.keys):
        return None
    keys = sorted(h.keys, key=lambda k: k.time)
    if keys[0].time > 0:
        keys = [Keyframe(0.0, tuple(h.position), tuple(h.rotation)), *keys]
    half = h.half_extents
    if h.shape == "mesh":
        from ..cloth.hardware import mesh_bounds

        half = tuple(map(float, mesh_bounds(h)[1]))
    return AnimatedBox(h.name, half, keys)


def hardware_mesh(h: Hardware) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from ..cloth.hardware import check

    check(h)
    if h.shape == "frame":
        return frame_mesh(h.half_extents, h.bar, h.slots, h.prong)
    if h.shape == "mesh":
        from ..cloth.hardware import fill_tets, mesh_surface

        return fill_tets(*mesh_surface(h))
    return box_mesh(h.half_extents)


def _quat_to_matrix(q) -> np.ndarray:
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _matrix_to_quat(m) -> np.ndarray:
    """(x, y, z, w) of a rotation matrix."""
    t = np.trace(m)
    if t > 0:
        s = 2.0 * math.sqrt(t + 1.0)
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * math.sqrt(max(1.0 + m[i, i] - m[j, j] - m[k, k], 1e-12))
        q = [0.0, 0.0, 0.0, (m[k, j] - m[j, k]) / s]
        q[i] = 0.25 * s
        q[j] = (m[j, i] + m[i, j]) / s
        q[k] = (m[k, i] + m[i, k]) / s
    q = np.array(q)
    return q / np.linalg.norm(q)


def _best_fit(rest: np.ndarray, cur: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotation and translation taking centred ``rest`` points onto ``cur`` (Kabsch)."""
    c = cur.mean(0)
    h = rest.T @ (cur - c)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return r, c


STITCH_REF = 5.0e3 / 0.15  # cotton's stretch stiffness per areal density, as ZOZO's young-mod


def stitch_stiffness(m: mats.SheetMaterial) -> float:
    """ZOZO stitch stiffness for a fabric: 1 (ZOZO's default) up to cotton, stronger for stiffer cloth.

    The default stitch holds cotton's seams shut but lets stiff cloth spring them open where a seam
    turns a corner (trouser crotch seams in canvas stayed 3.5 cm open; with 10, 9 mm). Rising with the
    fabric's stiffness keeps soft fabrics as they were.
    """
    ratio = (m.stretch / m.areal_density) / STITCH_REF
    return float(min(max(1.0 + 6.0 * (ratio - 1.0), 1.0), 10.0))


def _snap_frame(a: np.ndarray, a2: np.ndarray, a3: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The cloth's own directions at a snap's first half: two square to each other in the cloth, and its normal."""
    e1 = (a2 - a) / np.linalg.norm(a2 - a)
    e2 = (a3 - a) - ((a3 - a) @ e1) * e1
    e2 = e2 / np.linalg.norm(e2)
    return e1, e2, np.cross(e1, e2)


def _snap_turn(shapes: list[np.ndarray]) -> float:
    """How far to turn a snap's two arms in the cloth so neither points at the second half [rad].

    ``shapes`` are the snap's four points (first half, its two neighbours, second half) at each moment
    that matters: at the start, and when it engages.
    """
    toward = []
    for a, a2, a3, b in shapes:
        e1, e2, _ = _snap_frame(a, a2, a3)
        p = np.array([(b - a) @ e1, (b - a) @ e2])
        if np.linalg.norm(p) > 1e-3 * np.linalg.norm(b - a):
            toward.append(math.atan2(p[1], p[0]))
    turns = np.radians(np.arange(0.0, 90.0, 5.0))
    clear = [min((abs(math.sin(t + k * math.pi / 2 - th)) for th in toward for k in (0, 1)), default=1.0) for t in turns]
    return float(turns[int(np.argmax(clear))])


def _snap_arms(start: np.ndarray, turn: float, arm: float) -> np.ndarray:
    """Weights on the first half's point and its two neighbours that place the snap's two arm ends.

    The arms lie in the cloth, square to each other and ``arm`` long, turned by ``turn`` from the first
    neighbour; the same weights follow the cloth wherever it goes.
    """
    a, a2, a3, _ = start
    o2, o3 = a2 - a, a3 - a
    l2 = float(np.linalg.norm(o2))
    q = float(o3 @ o2) / l2
    r = float(np.linalg.norm(o3 - q * o2 / l2))
    out = []
    for t in (turn, turn + math.pi / 2):
        al = arm * (math.cos(t) / l2 - math.sin(t) * q / (r * l2))
        be = arm * math.sin(t) / r
        out.append((1.0 - al - be, al, be))
    return np.array(out)


def _snap_rest(shape: np.ndarray, arms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A snap's rest shapes (first half, two arm ends, second half): as it engaged, and shut.

    Shut, the second half sits SNAP_GAP off the first, square to the cloth there, so neither of the
    snap's two triangles (each on one arm) is ever flat, however the cloth lies.
    """
    a, a2, a3, b = np.asarray(shape, float)
    ends = arms @ np.array([a, a2, a3])
    n = _snap_frame(a, a2, a3)[2]
    up = float((b - a) @ n)
    side = 1.0 if up >= 0 else -1.0
    rest0 = np.array([a, ends[0], ends[1], b + n * side * max(0.0, SNAP_GAP - abs(up))])
    rest1 = np.array([a, ends[0], ends[1], a + n * side * SNAP_GAP])
    return rest0, rest1


class ZozoClothSolver:
    """Same objects and data-out API as ``ClothSolver``, solved by ZOZO."""

    backend = "zozo"

    def __init__(
        self,
        name: str = "cloth",
        substeps: int = 48,
        dt: float = 1.0 / 240.0,
        max_seconds: float = 60.0,
        air_density: float | None = None,
    ):
        ok, why = available()
        if not ok:
            from .cloth_vbd import BackendUnavailable

            raise BackendUnavailable(why)
        self.name = name
        self.substeps = substeps  # only sets how often the scheduler calls step(); ZOZO picks its own steps
        self.dt = dt
        self.max_seconds = max_seconds
        self.air_density = air_density
        self.session = None

    # -- build ----------------------------------------------------------------------------
    def build(self, scene: Scene, device: str) -> None:
        self.device = device
        self.scene = scene
        self.fps = float(scene.settings.fps)
        sources = {r["source"] for r in scene.coupling if r["target"] == self.name}
        self.colliders: dict[str, AnimatedBox] = {}
        for o in scene.colliders():
            if o.solver == self.name or o.solver not in sources:
                continue
            if not isinstance(o, AnimatedBox):
                raise ValueError(
                    f"cloth backend 'zozo' takes keyframed colliders only for now; {o.name!r} is simulated by "
                    f"{o.solver!r} (use backend 'vbd' for two-way cloth and rigid bodies)"
                )
            self.colliders[o.name] = o
        self.hardware = [h for h in scene.hardware if h.solver == self.name]
        # mesh bodies (character proxies): read once, posed at every time code of their shot
        self.bodies = {m.name: body_frames(m) for m in scene.mesh_colliders if m.solver == self.name}
        if "character" in sources:  # characters' simulated skin, the whole shot ahead (rule character -> cloth)
            from .character import character_frames

            for c in scene.characters:
                self.bodies[c.name] = character_frames(c, self.fps, device)
        self.objects: dict[str, dict] = {}
        self.order: list[tuple[str, int]] = []  # (object name, vertex count) in ZOZO order
        self.attachment_records: list[tuple] = []
        self.snaps = [sn for sn in scene.snaps if sn.solver == self.name]
        self._snap_events: dict[str, tuple[float, np.ndarray]] = {}  # snap -> (time it engaged, its triangle then)
        self._snap_missed: set[str] = set()  # released before ever engaging
        self._start_session()

    def _start_session(self) -> None:
        fe = _frontend()
        if fe.App.busy():
            raise RuntimeError("another ZOZO simulation is running on this machine; ZOZO runs one at a time")
        scene = self.scene
        self.objects.clear()
        self.order.clear()
        self.attachment_records.clear()
        self._seq = getattr(self, "_seq", 0) + 1
        app = fe.App.create(f"orrunfx-{os.getpid()}-{id(self)}-{self._seq}")
        self._app = app
        zs = app.scene.create()
        self._add_statics(zs)
        self._zobj: dict[str, object] = {}
        n_total = 0

        for name, box in self.colliders.items():
            local, f, _ = box_mesh(box.half_extents)
            m0 = self._pose_matrix(box, 0.0)
            # the asset is authored in world space (no object transform), so pin scripts take world positions
            app.asset.add.tri(name, local @ m0[:3, :3].T + m0[:3, 3], f)
            o = zs.add(name)
            o.param.set("friction", COLLIDER_FRICTION)
            pin = o.pin()
            self._script(pin, box, local)
            self._zobj[name] = o
            self.objects[name] = {"kind": "collider", "start": n_total, "count": len(local), "local": local}
            self.order.append((name, len(local)))
            n_total += len(local)

        for name, (times, frames, tris, mu) in self.bodies.items():
            app.asset.add.tri(name, frames[0], tris)
            o = zs.add(name)
            o.param.set("friction", mu)
            pin = o.pin()  # pinned all over: a body that does not move is built as a static mesh
            if len(times) > 1:
                for ta, tb, x in zip(times[:-1], times[1:], frames[1:], strict=True):
                    pin.move_to(x, float(ta), float(tb))
            self._zobj[name] = o
            self.objects[name] = {"kind": "collider", "start": n_total, "count": len(frames[0]), "local": frames[0],
                                  "triangles": tris, "friction": mu}  # fmt: skip
            self.order.append((name, len(frames[0])))
            n_total += len(frames[0])

        for h in self.hardware:
            v, f, t = hardware_mesh(h)
            mat = np.eye(4)
            mat[:3, :3] = euler_matrix(h.rotation)
            mat[:3, 3] = h.position
            path = hardware_path(h)
            # a keyed piece is authored in world space, since pin targets are given before the object transform
            app.asset.add.tet(h.name, v @ mat[:3, :3].T + mat[:3, 3] if path else v, f, t)
            m = mats.rigid(h.material)
            o = zs.add(h.name)
            o.param.set("density", float(h.density or m.density)).set("young-mod", HARDWARE_STIFFNESS)
            o.param.set("poiss-rat", 0.3).set("friction", float(m.friction))
            if not path:
                o.mat4x4(mat)
            if any(h.velocity):
                o.velocity(*h.velocity)
            if path:
                self._script(o.pin(), path, v)  # moved through its keys, e.g. a prong lifted out of its hole
            elif h.fixed:
                o.pin()  # held where it is, like a buckle riveted to something solid
            self._zobj[h.name] = o
            self.objects[h.name] = {"kind": "hardware", "start": n_total, "count": len(v), "local": v,
                                    "fixed": h.fixed and path is None, "triangles": np.asarray(f, int)}  # fmt: skip
            self.order.append((h.name, len(v)))
            n_total += len(v)

        sew_time = 0.0
        self._shrinking: dict[str, tuple[float, float]] = {}
        self._rest: dict[str, tuple[np.ndarray, np.ndarray]] = {}  # garment: (flat as cut, flat as worn)
        self._laid: set[str] = set()  # garments that start in a shape other than rolled flat cloth
        garments = [g for g in scene.garments if g.solver == self.name]
        meshes = self._stacked_garments(garments)
        for g in garments:
            n_total += self._add_garment(app, zs, g, n_total, meshes[g.name])
            sew_time = max(sew_time, g.sew_time)
        for s in scene.straps:
            if s.solver == self.name:
                n_total += self._add_strap(app, zs, s, n_total)

        for a in scene.attachments:
            if a.object in self.objects and self.objects[a.object]["kind"] in ("garment", "strap"):
                self._attach(zs, a, sew_time)

        self._anims: list[tuple[object, str, list[tuple[float, float]]]] = []  # (ZOZO object, key, (time, value) keys)
        n_total += self._add_snaps(app, zs, n_total)

        self.sew_time = sew_time
        if self._laid or (self.snaps and self._shrinking):
            # A snap's triangle keys its rest shape too.
            # A garment laid around the body's parts (trousers) starts out of its cut shape, so its rest
            # shape is given as the flat pattern; a keyframed shrink cannot share the scene with that,
            # so shrinking garments then shrink through their rest shape too.
            for name in self._laid | set(self._shrinking):
                cut, worn = self._rest[name]
                if name in self._shrinking and sew_time > 0:
                    self._zobj[name].set_rest_vert_anim([0.0, sew_time], np.stack([cut, worn]))
                else:
                    self._zobj[name].set_rest_vert_anim([0.0], worn[None])
            self._shrinking = {}
        if self._shrinking and sew_time <= 0:
            for name, (kx, ky) in self._shrinking.items():
                self._zobj[name].param.set("shrink-x", kx).set("shrink-y", ky)
        if sew_time > 0:
            # frictionless sewing: friction against the body would lock the panels apart (friction-mode
            # "min" takes the smaller coefficient, so zero on the colliders and garments is enough)
            sewn = (0.0, sew_time, sew_time + 0.05)
            for name, o in self.objects.items():
                if self._still(name):
                    continue  # a still collider is a static mesh with fixed parameters; the garment's zero friction is enough
                if o["kind"] in ("collider", "garment"):
                    mu = o.get("friction", COLLIDER_FRICTION)
                    self._anims.append((self._zobj[name], "friction", list(zip(sewn, (0.0, 0.0, mu), strict=True))))
            for name, ks in self._shrinking.items():
                # shrink while sewing, in step with the seams, so a belt cinches before gravity comes on
                for key, k in zip(("shrink-x", "shrink-y"), ks, strict=True):
                    self._anims.append((self._zobj[name], key, list(zip(sewn, (1.0, k, k), strict=True))))
        if self._anims:
            # ZOZO keys every animated parameter at one shared list of times: each one is sampled at all of
            # them (exact, since each is linear between its own keys and those are among the times)
            times = sorted({float(t) for _, _, keys in self._anims for t, _ in keys})
            zs.set_param_anim_times(times)
            for zo, key, keys in self._anims:
                ts, vs = zip(*keys, strict=True)
                zo.set_param_anim(key, np.interp(times, ts, vs).tolist())
        fixed = zs.build()
        ses = app.session.create(fixed)
        g = list(scene.settings.gravity)
        frames = int(math.ceil(self.max_seconds * self.fps)) + 1
        ses.param.set("fps", self.fps).set("frames", frames).set("dt", self.dt)
        if self.air_density is not None:
            ses.param.set("air-density", self.air_density)
        if sew_time > 0:
            # sewing phase without gravity (as in Marvelous Designer), then gravity on
            # and without momentum (quasi-static), so closing seams cannot fling or pop the garment
            ses.param.set("gravity", [0.0, 0.0, 0.0]).set("inactive-momentum", True)
            ses.param.dyn("gravity").time(sew_time).hold().time(sew_time + 0.05).change(g)
            ses.param.dyn("inactive-momentum").time(sew_time).hold().change(False)
        else:
            ses.param.set("gravity", g)
        self.session = ses.build()
        _LIVE.add(self)
        self._t = 0.0
        self._frame = 0
        raw = np.asarray(fixed.vertex(True), np.float64)
        self._locate(raw)
        self._x = self._full(raw)

    def _full(self, raw: np.ndarray) -> np.ndarray:
        """Our vertex order from ZOZO's output plus the still colliders, which ZOZO keeps out of it."""
        return np.concatenate([raw, self._static])[self._perm]

    def _locate(self, raw: np.ndarray) -> None:
        """Map ZOZO's output vertex order to ours: it may reorder objects and the vertices inside them.

        A collider that never moves, and fixed hardware, are built as static and are not in the output at all;
        its vertices are appended after the output, at their fixed positions.
        """
        from scipy.spatial import cKDTree

        parts, static = [], []
        for name, _ in self.order:
            x = np.asarray(self._zobj[name].vertex(True), float)
            parts.append(x)
            o = self.objects[name]
            # ZOZO also drops fully pinned hardware that never moves from its output
            is_static = self._still(name) or o.get("fixed", False)
            static.append(np.full(len(x), is_static))
        mine = np.concatenate(parts)
        static = np.concatenate(static)
        self._static = mine[static]
        if int((~static).sum()) != len(raw):
            raise RuntimeError(f"ZOZO holds {len(raw)} vertices, {int((~static).sum())} were added")
        perm = np.empty(len(mine), np.int64)
        perm[static] = len(raw) + np.arange(int(static.sum()))
        dyn = np.nonzero(~static)[0]
        tree = cKDTree(raw)
        k = min(8, len(raw))
        _, cand = tree.query(mine[dyn], k=k)
        cand = cand.reshape(len(dyn), k)
        used = np.zeros(len(raw), bool)
        for i, row in zip(dyn, cand, strict=True):
            free = [c for c in row if not used[c] and np.allclose(raw[c], mine[i], atol=1e-6)]
            if not free:
                raise RuntimeError(f"vertex {i} not found in ZOZO's output")
            perm[i] = free[0]
            used[free[0]] = True
        self._perm = perm

    def _floor_drop(self, z_floor: float) -> float:
        """How far to lower the floor so no moving body is driven along it.

        A character's feet stand on the floor, and ZOZO cannot move a pinned point along an analytic
        wall it touches (an "infeasible pin"), so the floor goes 5 mm below the lowest point any moving
        body reaches. Cloth then lands 5 mm lower than the feet, which reads as the floor's own surface.
        """
        low = [float(fr[:, :, 2].min()) for t, fr, _, _ in self.bodies.values() if len(t) > 1]
        # keyframed boxes too: debris that lands and slides on the ground (a rigid sim baked into keys)
        for box in getattr(self, "colliders", {}).values():
            if len(box.keys) < 2:
                continue
            corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * box.half_extents
            for t in self._key_times(box):
                m = self._pose_matrix(box, float(t))
                low.append(float((corners @ m[:3, :3].T + m[:3, 3])[:, 2].min()))
        return max(0.0, z_floor - (min(low) - 0.005)) if low else 0.0

    def _add_statics(self, zs) -> None:
        if self.scene.tank is None:
            zs.add.invisible.wall([0.0, 0.0, -self._floor_drop(0.0)], [0.0, 0.0, 1.0])
            return
        lo, hi = np.array(self.scene.tank.lo, float), np.array(self.scene.tank.hi, float)
        lo[2] -= self._floor_drop(float(lo[2]))
        zs.add.invisible.wall(lo.tolist(), [0.0, 0.0, 1.0])
        zs.add.invisible.wall(lo.tolist(), [1.0, 0.0, 0.0])
        zs.add.invisible.wall(hi.tolist(), [-1.0, 0.0, 0.0])
        zs.add.invisible.wall(lo.tolist(), [0.0, 1.0, 0.0])
        zs.add.invisible.wall(hi.tolist(), [0.0, -1.0, 0.0])

    def _still(self, name: str) -> bool:
        """A collider that never moves: ZOZO builds it as a static mesh, absent from its output."""
        if self.objects[name]["kind"] != "collider":
            return False
        if name in self.bodies:
            return len(self.bodies[name][0]) < 2
        return len(self._key_times(self.colliders[name])) < 2

    @staticmethod
    def _pose_matrix(box: AnimatedBox, t: float) -> np.ndarray:
        from .animated import sample

        p, q = sample(box, t)
        m = np.eye(4)
        m[:3, :3] = _quat_to_matrix(q)
        m[:3, 3] = p
        return m

    def _key_times(self, box: AnimatedBox) -> np.ndarray:
        t0 = min(k.time for k in box.keys)
        t1 = max(k.time for k in box.keys)
        if t1 <= t0:
            return np.array([t0])
        n = max(int(math.ceil((t1 - t0) * KEY_RATE)), 1)
        return np.linspace(t0, t1, n + 1)

    def _script(self, pin, box: AnimatedBox, local: np.ndarray, end: np.ndarray | None = None, over: float = 0.0,
                shift: np.ndarray | None = None) -> None:  # fmt: skip
        """Script pinned vertices (given in the box's local frame) to ride along with an animated box.

        With ``end``, the local positions move from ``local`` to ``end`` over the first ``over`` seconds.
        ``shift`` (object centre minus the pinned point's start) turns a one-point target into the
        displacement ZOZO expects for a single pinned point.
        """
        times = self._key_times(box)
        if end is not None:
            times = np.union1d(times, np.linspace(0.0, over, max(2, int(math.ceil(over * KEY_RATE))) + 1))
        for ta, tb in zip(times[:-1], times[1:], strict=True):
            m = self._pose_matrix(box, tb)
            here = local if end is None else local + (end - local) * min(tb / over, 1.0)
            target = here @ m[:3, :3].T + m[:3, 3]
            if len(target) == 1 and shift is not None:
                target = target + shift  # ZOZO reads a one-point target as a move of the object's centre
            pin.move_to(target, float(ta), float(tb))

    def _sheet_params(self, o, m: mats.SheetMaterial, h: float) -> None:
        o.param.set("density", m.areal_density)
        # StVK membrane, as in VBD: its stiffness is the material's (ZOZO's default Baraff-Witkin model
        # reads young-mod as a softer stiffness: a strap then stretches about 2.5x as far under the same load)
        o.param.set("model", "stvk")
        o.param.set("young-mod", m.stretch / m.areal_density)
        o.param.set("poiss-rat", min(m.poisson, 0.49))
        bend = BEND_SCALE * m.bend / m.areal_density
        su, sv = float(m.bend_weft_scale), float(m.bend_warp_scale)
        if su <= 0 or sv <= 0:
            raise ValueError(f"material {m.name!r}: bending scales must be positive")
        # ZOZO adds directional stiffness on top of an isotropic part, along UV x (our u, weft) and y (v)
        base = min(su, sv)
        o.param.set("bend", bend * base)
        if su != sv:
            o.param.set("bend-warp", bend * (su - base)).set("bend-weft", bend * (sv - base))
        if not 0 < m.buckle_ratio <= 1 or m.buckle_curvature < 0:
            raise ValueError(f"material {m.name!r}: buckle_ratio must be in (0, 1] and buckle_curvature >= 0")
        if m.buckle_ratio < 1:
            if not has_buckling():
                raise ValueError(f"material {m.name!r} buckles, which needs Orrun FX's own ZOZO build; reinstall ZOZO")
            o.param.set("bend-buckle-ratio", m.buckle_ratio).set("bend-buckle-curvature", m.buckle_curvature)
        o.param.set("friction", m.friction)
        o.param.set("contact-gap", min(1.0e-3, 0.25 * h))

    def _stacked_garments(self, garments: list[Garment]) -> dict:
        """Each garment meshed and placed, higher layers pushed out clear of the lower ones."""
        check_layers(garments)
        meshes = {g.name: build_garment(g.panels, g.seams, g.resolution, g.tacks) for g in garments}
        obstacles = [(frames[0], tris) for _, frames, tris, _ in self.bodies.values()]
        for box in self.colliders.values():
            m = self._pose_matrix(box, 0.0)
            obstacles.append(box_obstacle(m[:3, 3], box.half_extents, m[:3, :3]))
        sheets = [{"name": g.name, "positions": meshes[g.name].positions, "triangles": meshes[g.name].triangles,
                   "layers": vertex_layers(g, meshes[g.name].vertex_panel), "resolution": g.resolution,
                   "offset": g.contact_offset} for g in garments]  # fmt: skip
        self.layer_push = stack_layers(sheets, obstacles)
        return meshes

    def _add_garment(self, app, zs, g: Garment, start: int, gm=None) -> int:
        gm = gm if gm is not None else build_garment(g.panels, g.seams, g.resolution, g.tacks)
        flat = np.zeros_like(gm.positions)
        offs = list(gm.panel_offset) + [len(gm.rest)]
        for i, p in enumerate(g.panels):
            lo, hi = offs[i], offs[i + 1]
            if gm.panel_folds[i]:  # rests folded along its fold lines (isometric, so stretch is unchanged)
                flat[lo:hi] = folded_rest(gm.rest[lo:hi], gm.panel_folds[i]) @ euler_matrix(p.rotation).T + np.asarray(p.position)
            else:
                flat[lo:hi] = place(gm.rest[lo:hi], p.position, p.rotation, 0.0)
        shrink = np.array([g.shrink_weft, g.shrink_warp], float)
        if not np.all((shrink >= 0.3) & (shrink <= 1.5)):
            raise ValueError(f"garment {g.name!r}: shrink {shrink.tolist()} is outside 0.3 to 1.5")
        shrinks = bool(np.any(shrink != 1.0))
        m0 = mats.sheet(g.panels[0].material)
        needs_uv = shrinks or m0.bend_weft_scale != m0.bend_warp_scale
        if g.pressure:
            if g.pressure < 0:
                raise ValueError(f"garment {g.name!r}: pressure must not be negative")
            # ZOZO pushes each face along its own normal: turn every panel's faces away from the middle
            mid = gm.positions.mean(axis=0)
            for i in range(len(g.panels)):
                sel = gm.tri_panel == i
                t = gm.triangles[sel]
                x = gm.positions
                nrm = np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]).sum(axis=0)
                if np.dot(nrm, x[np.unique(t)].mean(axis=0) - mid) < 0:
                    gm.triangles[sel] = t[:, [0, 2, 1]]
        if needs_uv:
            # ZOZO reads shrink and directional bending in the UV frame, so the pattern coordinates go along as UVs
            app.asset.add.tri(g.name, np.hstack([gm.positions, gm.rest]), gm.triangles)
        else:
            app.asset.add.tri(g.name, gm.positions, gm.triangles)
        if len(gm.seam_pairs):
            n = len(gm.seam_pairs)
            ind = np.column_stack([gm.seam_pairs[:, 0], gm.seam_pairs[:, 1], gm.seam_pairs[:, 1], gm.seam_pairs[:, 1]])
            w = np.column_stack([np.ones(n), np.ones(n), np.zeros(n), np.zeros(n)])
            app.asset.add.stitch(f"{g.name}__seams", (ind.astype(np.int64), w))
        o = zs.add(g.name)
        # one material per garment for now: the first panel's (per-panel materials need spatial params)
        self._sheet_params(o, mats.sheet(g.panels[0].material), g.resolution)
        o.param.set("stitch-stiffness", stitch_stiffness(mats.sheet(g.panels[0].material)))
        if g.contact_offset:
            o.param.set("contact-offset", float(g.contact_offset))
        if g.pressure:
            o.param.set("pressure", PRESSURE_SCALE * float(g.pressure))
        o.set_bend_rest_vert(flat)  # panels rest flat, as cut
        cut = flat
        if shrinks:
            o.param.set("shrink-x", 1.0).set("shrink-y", 1.0)
            self._shrinking[g.name] = (float(shrink[0]), float(shrink[1]))
            # stretch is measured against the shrunk rest shape the garment ends up with
            flat = np.concatenate([
                place(gm.rest[offs[i]:offs[i + 1]] * shrink, p.position, p.rotation, 0.0) for i, p in enumerate(g.panels)
            ])  # fmt: skip
        self._rest[g.name] = (cut, flat)
        if any(getattr(p, "rings", None) or getattr(p, "spine", None) or getattr(p, "path", None) for p in g.panels):
            self._laid.add(g.name)
        if getattr(self, "layer_push", {}).get(g.name, 0.0) > 0:
            self._laid.add(g.name)  # pushed out over a lower layer: it starts stretched, and rests as cut
        if len(gm.seam_pairs):
            o.stitch(f"{g.name}__seams")
        edges = {g.panels[i].name: gm.panel_edges[i] for i in range(len(g.panels))}
        m0 = mats.sheet(g.panels[0].material)
        self.objects[g.name] = {
            "kind": "garment", "start": start, "count": len(gm.positions), "triangles": gm.triangles,
            "flat": flat, "rest_uv": gm.rest, "edges": edges, "seam_pairs": gm.seam_pairs + start,
            "panel_ranges": {p.name: (offs[i], offs[i + 1]) for i, p in enumerate(g.panels)},
            "stretch": m0.stretch, "thickness": m0.thickness, "friction": m0.friction,
        }  # fmt: skip
        self._zobj[g.name] = o
        self.order.append((g.name, len(gm.positions)))
        return len(gm.positions)

    def _add_strap(self, app, zs, s: Strap, start: int) -> int:
        m = strip_mesh(s.width, strap_length(s), s.resolution, s.holes)
        pos = lay_strap(s, m.uv)
        mat = mats.sheet(s.material)
        if mat.bend_weft_scale != mat.bend_warp_scale:  # directional bending is read in the UV frame
            app.asset.add.tri(s.name, np.hstack([pos, m.uv]), m.triangles)
        else:
            app.asset.add.tri(s.name, pos, m.triangles)
        o = zs.add(s.name)
        self._sheet_params(o, mat, s.resolution)
        if s.path:
            # laid along a path it is bent but not stretched: it rests straight and flat
            o.set_bend_rest_vert(np.column_stack([m.uv, np.zeros(len(m.uv))]))
        edges = {"start": m.edges[0], "end": m.edges[2], "right": m.edges[1], "left": m.edges[3]}
        self.objects[s.name] = {
            "kind": "strap", "start": start, "count": len(pos), "triangles": m.triangles, "flat": pos,
            "rest_uv": m.uv, "edges": edges, "stretch": mat.stretch, "thickness": mat.thickness,
        }  # fmt: skip
        self._zobj[s.name] = o
        self.order.append((s.name, len(pos)))
        return len(pos)

    # -- attachments -------------------------------------------------------------------------
    def select(self, obj: str, where: str, length: float = 0.0) -> list[int]:
        """Global vertex ids for an attachment location (same rules as ClothSolver.select)."""
        from .cloth_vbd import ClothSolver

        return ClothSolver.select(self, obj, where, length)

    def _attach(self, zs, a: Attachment, sew_time: float = 0.0) -> None:
        o = self.objects[a.object]
        ids = self.select(a.object, a.where, a.length)
        local_ids = [i - o["start"] for i in ids]
        zo = self._zobj[a.object]
        x = zo.vertex(True)[local_ids]
        if a.target == "world":
            pin = zo.pin(local_ids)
            if a.stiffness is not None:
                pin.pull(float(a.stiffness))
            self.attachment_records.append(("world", ids, x.copy(), a.object, local_ids))
        elif a.target in self.bodies:
            # ride the body: each held point follows its nearest body points (skinned per frame), at its offset
            from scipy.spatial import cKDTree

            times, frames, _, _ = self.bodies[a.target]
            dist, ind = cKDTree(frames[0]).query(x, k=3)
            w = 1.0 / np.maximum(dist, 1e-6)
            w /= w.sum(axis=1, keepdims=True)
            offset = x - np.einsum("nk,nkd->nd", w, frames[0][ind])
            pin = zo.pin(local_ids)
            if a.stiffness is not None:
                pin.pull(float(a.stiffness))
            shift = np.asarray(zo.position, float) - x[0] if len(local_ids) == 1 else 0.0
            for ta, tb, f in zip(times[:-1], times[1:], frames[1:], strict=True):
                pin.move_to(np.einsum("nk,nkd->nd", w, f[ind]) + offset + shift, float(ta), float(tb))
            self.attachment_records.append(("body", ids, (a.target, ind, w, offset), a.object, local_ids))
        elif a.target in self.colliders:
            box = self.colliders[a.target]
            m = self._pose_matrix(box, 0.0)
            local = (x - m[:3, 3]) @ m[:3, :3]
            pin = zo.pin(local_ids)
            if a.stiffness is not None:
                pin.pull(float(a.stiffness))
            shift = np.asarray(zo.position, float) - x[0] if len(local_ids) == 1 else None
            if a.slide_to is not None:
                if len(local_ids) != 1:
                    raise ValueError("slide_to moves one pinned point: attach it with 'panel:edge:k'")
                if sew_time <= 0:
                    raise ValueError("a sliding attachment needs a garment with a sewing time to slide in")
                end = np.asarray(a.slide_to, float).reshape(1, 3)
                self._script(pin, box, local, end, sew_time, shift)
                local = end
            elif a.gather != 1.0:
                if not 0.3 <= a.gather <= 1.0:
                    raise ValueError(f"attachment gather {a.gather} is outside 0.3 to 1.0")
                if sew_time <= 0:
                    raise ValueError("a gathered attachment needs a garment with a sewing time to gather in")
                end = local * np.array([a.gather, a.gather, 1.0])
                self._script(pin, box, local, end, sew_time, shift)
                local = end
            else:
                self._script(pin, box, local, shift=shift)
            self.attachment_records.append(("collider", ids, (a.target, local), a.object, local_ids))
        elif a.target in self.objects and self.objects[a.target]["kind"] == "hardware":
            fe = _frontend()
            hw = self._zobj[a.target]
            hv = hw.vertex(True)
            try:
                ind, w = fe.tie_weights(x, hv, k=8)
            except ValueError:
                # a point in a frame's opening sees only the flat face of one bar among its nearest
                # vertices: tie it to the piece's eight outer corners instead (trilinear weights)
                ind, w = _corner_weights(x, hv)
            zs.tie(a.object, local_ids, a.target, ind, w)
            self.attachment_records.append(("hardware", ids, (a.target, ind, w), a.object, local_ids))
        else:
            raise ValueError(
                f"attachment target {a.target!r} is not 'world', hardware or a mesh body of this solver, or a collider coupled into it"
            )

    # -- stepping --------------------------------------------------------------------------------
    def reset(self) -> None:
        self.close()
        self._start_session()

    @property
    def sewing(self) -> bool:
        return self._t < self.sew_time

    def step(self, dt: float) -> None:
        self._t += dt
        target = int(math.floor(self._t * self.fps + 1e-6))
        if target > self._frame:
            self.session.run_until_frame(target)
            got = self.session.get.vertex(target)
            if got is None:
                raise RuntimeError(f"ZOZO wrote no frame {target}: " + " | ".join(self.session.get.log.stderr()[-5:]))
            self._x = self._full(np.asarray(got[0], np.float64))
            self._frame = target
            if self._snaps_engaging():
                self._replay()

    def _snap_point(self, obj: str, where: str, near: np.ndarray | None) -> tuple[int, np.ndarray]:
        """One vertex of an object for a snap's half (its id inside the object, and where it starts)."""
        if obj not in self.objects or self.objects[obj]["kind"] not in ("garment", "strap", "hardware"):
            raise ValueError(f"a snap joins garments, straps and hardware; {obj!r} is none of them (or not on this solver)")
        o = self.objects[obj]
        x = np.asarray(self._zobj[obj].vertex(True), float)
        if o["kind"] == "hardware":
            if o.get("fixed"):
                raise ValueError(f"snap: {obj!r} is fixed hardware; attach the cloth to it instead")
            if where:
                raise ValueError(f"snap: hardware {obj!r} takes no location; its nearest point is used")
            if near is None:
                raise ValueError(f"snap: the first half must be on cloth, not on hardware {obj!r}")
            i = int(np.argmin(np.linalg.norm(x - near, axis=1)))
            return i, x[i]
        ids = np.array(self.select(obj, where)) - o["start"]
        i = int(ids[np.argmin(np.linalg.norm(x[ids] - x[ids].mean(axis=0), axis=1))])  # the middle of a row
        return i, x[i]

    def _add_snaps(self, app, zs, start: int) -> int:
        """Each snap as two slack triangles tied to the points it joins; returns the vertices added.

        ZOZO keys a shell's stiffness and its rest shape over time (a rod's it does not), so the snap is a
        weightless pair of triangles: each has the first half's point and one of its neighbours for two
        corners, and the second half's point for the third. They are limp until the snap engages; from
        then their rest shape is drawn in from the shape they had at that moment until the second half
        sits on the first.
        """
        self._snap: dict[str, dict] = {}
        added = 0
        for sn in self.snaps:
            if sn.distance <= 0 or sn.stiffness <= 0:
                raise ValueError(f"snap {sn.name!r}: distance and stiffness must be positive")
            ia, xa = self._snap_point(sn.a, sn.a_where, None)
            ib, xb = self._snap_point(sn.b, sn.b_where, xa)
            if (sn.a, ia) == (sn.b, ib):
                raise ValueError(f"snap {sn.name!r} joins a point to itself")
            l0 = float(np.linalg.norm(xb - xa))
            if l0 < 1e-4:
                raise ValueError(f"snap {sn.name!r}: its halves start at the same place; tie them with a tack or seam")
            # two neighbours of the first half's point give the cloth's own directions there
            xs = np.asarray(self._zobj[sn.a].vertex(True), float)
            d = np.linalg.norm(xs - xa, axis=1)
            d[ia] = np.inf
            near = np.argsort(d)[:8]
            near = near[np.isfinite(d[near])]
            off = (xs[near] - xa) / d[near, None]
            ia2 = int(near[0])
            square = np.linalg.norm(np.cross(off, off[0]), axis=1)
            if len(near) < 2 or square.max() < 0.3:
                raise ValueError(f"snap {sn.name!r}: its first half has no cloth around it to hold on to")
            ia3 = int(near[int(np.argmax(square > 0.7 * square.max()))])  # the nearest one well off the first's line
            start_shape = np.array([xa, xs[ia2], xs[ia3], xb])
            shut_at_start = (sn.engage_time is not None and sn.engage_time <= 0) or (
                sn.engage_time is None and l0 <= sn.distance)  # fmt: skip
            if shut_at_start:
                self._snap_events.setdefault(sn.name, (0.0, start_shape))
            event = self._snap_events.get(sn.name)
            # The arms: long enough for the gap the snap closes (ZOZO refuses a rest shape thinner than 1 in 100),
            # and turned so neither points at the second half
            gap0 = l0 if event is None else float(np.linalg.norm(event[1][3] - event[1][0]))
            if 0.04 * gap0 > SNAP_ARM_MAX:
                raise ValueError(
                    f"snap {sn.name!r}: its halves are {gap0:.2f} m apart when it engages; bring them within "
                    f"{SNAP_ARM_MAX / 0.04:.2f} m first"
                )
            arm = max(SNAP_ARM, 0.04 * gap0) if event is not None else SNAP_ARM
            arms = _snap_arms(start_shape, _snap_turn([start_shape] + ([event[1]] if event is not None else [])), arm)
            ends = arms @ start_shape[:3]
            built = np.array([xa, ends[0], ends[1], xb])
            area = 0.5 * arm * SNAP_GAP  # of each triangle shut: what ZOZO weighs its stiffness by (measured)
            tri = f"{sn.name}__snap"
            app.asset.add.tri(tri, built, np.array([[0, 1, 3], [0, 2, 3]], np.uint32))
            zo = zs.add(tri)
            # held in the cloth's plane by the triangles' shear (the softest way), with the stiffness asked for
            on = 2.0 * (1.0 + SNAP_POISSON) * sn.stiffness * SNAP_GAP**2 / (max(area, 1e-12) * SNAP_DENSITY)
            zo.param.set("density", SNAP_DENSITY).set("model", "stvk").set("young-mod", SNAP_OFF).set("friction", 0.0)
            zo.param.set("poiss-rat", SNAP_POISSON).set("bend", 0.0)
            zo.param.set("allow-inter-object-intersection", 1.0)  # a constraint, not a thing: nothing touches it
            targets = [sn.a] if sn.a == sn.b else [sn.a, sn.b]
            last = len(targets) - 1
            trio = [ia, ia2, ia3]
            zs.tie(tri, [0, 1, 2, 3], targets, [trio, trio, trio, [ib, ib, ib]],
                   [[1.0, 0.0, 0.0], arms[0].tolist(), arms[1].tolist(), [1.0, 0.0, 0.0]],
                   [[0, 0, 0]] * 3 + [[last] * 3])  # fmt: skip
            if event is not None:
                t0, shape = event
                rest0, rest1 = _snap_rest(shape, arms)
                closing = max(0.05, (gap0 - SNAP_GAP) / SNAP_SPEED)
                hold = [(0.0, SNAP_OFF), (t0, SNAP_OFF), (t0 + SNAP_RAMP, on)] if t0 > 0 else [(0.0, on)]
                if sn.release_time is not None and sn.release_time > t0:
                    hold += [(max(sn.release_time, hold[-1][0] + 1e-4), on), (sn.release_time + SNAP_RAMP, SNAP_OFF)]
                self._anims.append((zo, "young-mod", hold))
                # ZOZO blends rest shapes by their inverses, which would shut a wide gap almost at once between
                # two keys; keys a fifth closer each time keep the pace steady
                left = 0.8 ** np.arange(1, 200)
                left = left[left * gap0 > 0.2 * SNAP_GAP]
                share = np.concatenate([[0.0], 1.0 - left, [1.0]])
                times = t0 + share * closing
                shapes = rest0[None] + share[:, None, None] * (rest1 - rest0)[None]
                if t0 > 0:
                    times, shapes = np.concatenate([[0.0], times]), np.concatenate([rest0[None], shapes])
                zo.set_rest_vert_anim(times, shapes)
            self._zobj[tri] = zo
            self.objects[tri] = {"kind": "snap", "start": start + added, "count": 4}
            self.order.append((tri, 4))
            self._snap[sn.name] = {
                "a": self.objects[sn.a]["start"] + ia, "near": [self.objects[sn.a]["start"] + ia2, self.objects[sn.a]["start"] + ia3],
                "b": self.objects[sn.b]["start"] + ib, "length": l0,
            }  # fmt: skip
            added += 4
        return added

    def _snaps_engaging(self) -> bool:
        """Note the snaps that have just met their condition; True if any did (the run is then replayed)."""
        t = self._frame / self.fps
        fresh = False
        for sn in self.snaps:
            if sn.name in self._snap_events or sn.name in self._snap_missed:
                continue
            if sn.release_time is not None and t >= sn.release_time:
                self._snap_missed.add(sn.name)  # its time to open came before it ever shut
                continue
            s = self._snap[sn.name]
            # the nearest the halves came since the last frame (they may pass each other between two frames)
            r1 = self._x[s["b"]] - self._x[s["a"]]
            r0 = s.get("apart", r1)
            s["apart"] = r1
            dr = r1 - r0
            k = float(np.clip(-(r0 @ dr) / max(float(dr @ dr), 1e-30), 0.0, 1.0))
            gap = float(np.linalg.norm(r0 + k * dr))
            if (t >= sn.engage_time) if sn.engage_time is not None else (gap <= sn.distance):
                self._snap_events[sn.name] = (t, self._x[[s["a"], *s["near"], s["b"]]].copy())
                fresh = True
        return fresh

    def _replay(self) -> None:
        """Run again from the start up to the present frame, with the snaps that engaged keyed in.

        ZOZO cannot add or stiffen a constraint in a running simulation, so a snap that shuts when its
        halves meet is found in one run and keyed into the next: nothing differs before the moment it
        engaged, and from then on the snap's rod holds. On the CPU the replay retraces the first run; on
        CUDA it may differ by a hair, which the rod takes up, since it draws the halves in from wherever
        they are.
        """
        frame, t = self._frame, self._t
        self.close()
        self._start_session()
        self.session.run_until_frame(frame)
        got = self.session.get.vertex(frame)
        if got is None:
            raise RuntimeError(f"ZOZO wrote no frame {frame}: " + " | ".join(self.session.get.log.stderr()[-5:]))
        self._x = self._full(np.asarray(got[0], np.float64))
        self._frame, self._t = frame, t

    def snap_gap(self, name: str) -> float:
        """How far apart a snap's two halves are now [m]."""
        s = self._snap[name]
        return float(np.linalg.norm(self._x[s["a"]] - self._x[s["b"]]))

    def snap_state(self, name: str) -> dict:
        """Whether a snap is shut, when it engaged (None: not yet), and how far apart its halves are."""
        sn = next(x for x in self.snaps if x.name == name)
        event = self._snap_events.get(name)
        t = self._frame / self.fps
        released = sn.release_time is not None and t >= sn.release_time
        return {
            "engaged": event is not None and t >= event[0] and not released,
            "engaged_at": None if event is None else event[0],
            "released": bool(released and event is not None),
            "gap": self.snap_gap(name),
        }

    def close(self) -> None:
        ses, self.session = self.session, None
        if ses is None:
            return
        try:
            if ses.is_running():
                ses.save_and_quit()
                deadline = time.time() + 15.0
                while ses.is_running() and time.time() < deadline:
                    time.sleep(0.05)
                if ses.is_running():
                    _frontend().App.terminate()
        finally:
            try:
                ses.delete()
            except Exception:  # noqa: BLE001 - best effort cleanup of the session folder
                pass

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass

    # -- coupling (one way: colliders are scripted from their keys) ------------------------------
    def set_colliders(self, source, colliders) -> None:
        return None

    def reaction_forces(self, source):
        return None

    # -- data out --------------------------------------------------------------------------------
    def stats(self) -> dict:
        from .cloth_vbd import ClothSolver

        out = {"backend": self.backend, "sewing": self.sewing, "frame": self._frame, "objects": {}, "hardware": {}}
        for name, o in self.objects.items():
            if o["kind"] not in ("garment", "strap"):
                continue
            p = self.positions(name)
            d = {
                "kind": o["kind"], "vertices": o["count"], "triangles": len(o["triangles"]),
                "min_z": float(p[:, 2].min()), "centroid": p.mean(0).tolist(), "max_stretch": self.max_stretch(name),
            }  # fmt: skip
            if o["kind"] == "garment":
                d["seam_gap"] = self.seam_gap(name)
            else:
                d["tension"] = ClothSolver.strap_tension(self, name)
            out["objects"][name] = d
        for h in self.hardware:
            t = self.hardware_transform(h.name)
            out["hardware"][h.name] = {"position": t[:3].tolist(), "rotation": t[3:].tolist()}
        return out

    def state_arrays(self) -> list:
        """What the engine's NaN guard checks after every frame (ZOZO's state lives on the host)."""
        x = getattr(self, "_x", None)
        return [x] if x is not None else []

    def positions(self, name: str | None = None) -> np.ndarray:
        if name is None:
            return self._x
        o = self.objects[name]
        return self._x[o["start"] : o["start"] + o["count"]]

    def triangles(self, name: str) -> np.ndarray:
        return self.objects[name]["triangles"]

    def max_stretch(self, name: str) -> float:
        from .cloth_vbd import ClothSolver

        return ClothSolver.max_stretch(self, name)

    def strap_tension(self, name: str) -> float:
        from .cloth_vbd import ClothSolver

        return ClothSolver.strap_tension(self, name)

    def seam_gap(self, name: str) -> float:
        pairs = self.objects[name].get("seam_pairs")
        if pairs is None or not len(pairs):
            return 0.0
        return float(np.linalg.norm(self._x[pairs[:, 0]] - self._x[pairs[:, 1]], axis=1).max())

    def attachment_error(self) -> float:
        """Largest distance between an attached vertex and where its attachment holds it [m]."""
        worst = 0.0
        t = self._frame / self.fps
        for kind, ids, data, _, _ in self.attachment_records:
            x = self._x[ids]
            if kind == "world":
                goal = data
            elif kind == "collider":
                name, local = data
                goal = self._scripted(self.colliders[name], local, t)
            elif kind == "body":
                name, ind, w, offset = data
                times, frames, _, _ = self.bodies[name]
                k = int(np.clip(np.searchsorted(times, t + 1e-9) - 1, 0, len(times) - 1))
                if k + 1 < len(times):  # between two poses, as the pin moves
                    s = (t - times[k]) / (times[k + 1] - times[k])
                    pose = frames[k] * (1 - s) + frames[k + 1] * s
                else:
                    pose = frames[k]
                goal = np.einsum("nk,nkd->nd", w, pose[ind]) + offset
            else:
                name, ind, w = data
                hv = self.positions(name)
                goal = np.einsum("nk,nkd->nd", w, hv[ind])
            worst = max(worst, float(np.linalg.norm(x - goal, axis=1).max()))
        return worst

    def _scripted(self, box: AnimatedBox, local: np.ndarray, t: float) -> np.ndarray:
        """Where ZOZO holds points pinned to a keyed box at time t: _script moves them in straight lines
        between the box's poses sampled at KEY_RATE, so between samples they cut the corner of a sharp turn
        (a hard impact) rather than following the keys exactly."""
        times = self._key_times(box)
        k = int(np.clip(np.searchsorted(times, t + 1e-9) - 1, 0, len(times) - 1))
        ma = self._pose_matrix(box, float(times[k]))
        a = local @ ma[:3, :3].T + ma[:3, 3]
        if k + 1 >= len(times):
            return a
        mb = self._pose_matrix(box, float(times[k + 1]))
        b = local @ mb[:3, :3].T + mb[:3, 3]
        s = min(1.0, max(0.0, (t - times[k]) / (times[k + 1] - times[k])))
        return a * (1 - s) + b * s

    def hardware_names(self) -> list[str]:
        return [h.name for h in self.hardware]

    def hardware_transform(self, name: str) -> np.ndarray:
        """(x, y, z, qx, qy, qz, qw) of a hardware piece, best fit to its (nearly rigid) solid."""
        o = self.objects[name]
        r, c = _best_fit(o["local"], self.positions(name))
        return np.concatenate([c, _matrix_to_quat(r)])

    def hardware_mass(self, name: str) -> float:
        h = next(h for h in self.hardware if h.name == name)
        return float((h.density or mats.rigid(h.material).density) * hardware_volume(h))

    def body_transforms(self) -> np.ndarray:
        return np.array([self.hardware_transform(h.name) for h in self.hardware]).reshape(-1, 7)


# -- installing a ZOZO release ----------------------------------------------------------------------
# Orrun FX ships its own ZOZO build (upstream plus packaging/zozo/*.patch: buckling), released in the
# orrun-fx repository under tags "zozo-..." by .github/workflows/zozo-release.yml. Until one exists for
# this machine, the upstream release is used (it lacks buckling).
RELEASES = "https://api.github.com/repos/ToraEch/orrun-fx/releases"
RELEASE_TAG_PREFIX = "zozo-"
UPSTREAM_RELEASES = "https://api.github.com/repos/st-tech/ppf-contact-solver/releases"


def pick_asset(names: list[str], system: str | None = None, machine: str | None = None) -> str:
    """The release asset for this machine: the Windows zip, or the Linux tarball for its architecture."""
    import platform

    system = (system or platform.system()).lower()
    machine = (machine or platform.machine()).lower()
    arm = machine in ("arm64", "aarch64")
    def ok(n: str) -> bool:
        n = n.lower()
        if "addon" in n or "blender" in n:
            return False
        if system == "windows":
            return "win" in n and n.endswith(".zip") and (("arm" in n) == arm)
        if system == "linux":
            return "linux" in n and n.endswith((".tar.gz", ".tgz")) and (("aarch64" in n or "arm" in n) == arm)
        return "mac" in n or "darwin" in n
    hits = [n for n in names if ok(n)]
    if not hits:
        raise RuntimeError(f"no ZOZO release asset for {system}/{machine} among {names}")
    return sorted(hits, key=len)[0]


def find_root(folder: str) -> str:
    """The folder inside an unpacked release that holds the ``frontend`` package."""
    for dirpath, dirnames, filenames in os.walk(folder):
        if os.path.basename(dirpath) == "frontend" and "__init__.py" in filenames:
            return os.path.dirname(dirpath)
        dirnames[:] = [d for d in dirnames if not d.startswith(".") and d != "__pycache__"]
    raise RuntimeError(f"no ZOZO frontend found under {folder}")


def install(dest: str, tag: str = "latest", token: str | None = None) -> str:
    """Download and unpack the ZOZO release for this machine into ``dest``; returns ORRUNFX_ZOZO_ROOT."""
    import json
    import shutil
    import tarfile
    import urllib.request
    import zipfile

    token = token or os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "orrunfx"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    def listed(url: str) -> list[dict]:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers)) as r:
            return json.load(r)

    if tag == "latest":
        # ours first ("zozo-..." tags among the app's own releases), then upstream's newest solver release
        # (it also publishes Blender add-on releases, tagged "addon-...")
        releases = [x for x in listed(f"{RELEASES}?per_page=50")
                    if not x["draft"] and x["tag_name"].startswith(RELEASE_TAG_PREFIX)]  # fmt: skip
        releases += [x for x in listed(f"{UPSTREAM_RELEASES}?per_page=50")
                     if not x["draft"] and not x["tag_name"].startswith("addon")]  # fmt: skip
    else:
        base = RELEASES if tag.startswith(RELEASE_TAG_PREFIX) else UPSTREAM_RELEASES
        releases = [listed(f"{base}/tags/{tag}")]
    seen = []
    for rel in releases:
        assets = {a["name"]: a["browser_download_url"] for a in rel["assets"]}
        seen.append(f"{rel['tag_name']}: {sorted(assets)}")
        try:
            name = pick_asset(list(assets))
            break
        except RuntimeError:
            continue
    else:
        raise RuntimeError("no ZOZO solver release for this machine; releases seen: " + "; ".join(seen[:10]))
    os.makedirs(dest, exist_ok=True)
    marker = os.path.join(dest, ".orrunfx-zozo")
    if os.path.exists(marker) and open(marker).read().strip() == name:
        root = find_root(dest)
        drop_write_guard(root)
        return root
    archive = os.path.join(dest, name)
    req = urllib.request.Request(assets[name], headers={"User-Agent": "orrunfx"})
    with urllib.request.urlopen(req) as r, open(archive, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    if name.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            z.extractall(dest)
    else:
        with tarfile.open(archive) as t:
            t.extractall(dest, filter="data")
    os.remove(archive)
    with open(marker, "w") as f:
        f.write(name)
    root = find_root(dest)
    drop_write_guard(root)
    return root


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="ZOZO contact solver for Orrun FX cloth")
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("install", help="download the release for this machine; prints the folder for ORRUNFX_ZOZO_ROOT")
    i.add_argument("--dest", required=True)
    i.add_argument("--tag", default="latest")
    sub.add_parser("check", help="report whether ZOZO loads")
    a = ap.parse_args(argv)
    if a.cmd == "install":
        print(install(a.dest, a.tag))
        return 0
    ok, why = available()
    print(why)
    return 0 if ok else 1


__all__ = ["BEND_SCALE", "ZozoClothSolver", "available", "box_mesh", "drop_write_guard", "find_root", "install", "pick_asset"]

if __name__ == "__main__":
    sys.exit(main())

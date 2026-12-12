# SPDX-License-Identifier: GPL-3.0-or-later
"""Cloth, straps and garment hardware through Newton's VBD solver.

One solver owns every garment, strap and hardware piece tagged with its name
and solves them together, so a heavy buckle and the strap it hangs from push
on each other inside the same implicit solve (two-way, no lag).

Materials: every panel, strap and hardware piece names a material from
``orrunfx.cloth.materials``. Sheet stiffness is per unit area and bending
rigidity is converted per edge from the flat rest mesh, so a material
behaves the same at any mesh resolution.

Coupling:

* ``ColliderConsumer``: colliders of other solvers (rigid boxes, animated
  boxes) are mirrored as kinematic bodies. Between sync points they move on
  with the velocity they were given, so fast colliders do not jump.
* ``ForceEmitter``: contact forces the cloth puts on each mirrored body are
  averaged over the sync interval and sent back (lagged two-way). Attachments
  to colliders are one way: the collider drives the cloth.

Backends: ``vbd`` (Newton SolverVBD, this module) and ``zozo`` (the ZOZO
contact solver, ``cloth_zozo.ZozoClothSolver``, the hero backend). ``nedo`` is reserved for the NeDO
learned cloth optimizer once Newton ships ``SolverNeDO``; selecting it before
then raises ``BackendUnavailable`` with the reason.
"""

from __future__ import annotations

import math

import newton
import numpy as np
import warp as wp

from ..cloth import materials as mats
from ..cloth.layers import box_obstacle, check_layers, stack_layers, vertex_layers
from ..cloth.pattern import build_garment, euler_matrix, lay_strap, place, strap_length, strip_mesh
from ..coupling.interfaces import BoxColliders, ForceBatch
from ..gas.grid import GridView
from ..gas.grid import velocity as gas_velocity
from ..cloth.hardware import hardware_boxes, mesh_surface
from ..scene.scene import AnimatedBox, Attachment, Garment, Hardware, Scene, Strap
from .statics import add_static_colliders

from ..core import determinism  # noqa: E402  (fast or repeatable; sets this module's option)

BACKENDS = ("vbd", "zozo", "nedo")
SEW_DAMPING = 20.0  # 1/s, velocity damping while sewing, so closing seams do not fling fabric


DART_STIFFNESS = 2.0e3  # N/m per dart point while sewing (as a seam's default)

class BackendUnavailable(RuntimeError):
    pass


def backend_available(backend: str) -> tuple[bool, str]:
    if backend == "vbd":
        return True, f"Newton {newton.__version__} SolverVBD"
    if backend == "zozo":
        from .cloth_zozo import available

        return available()
    if backend == "nedo":
        if hasattr(newton.solvers, "SolverNeDO"):
            return False, "SolverNeDO found in Newton; its adapter is not wired in yet"
        return False, f"Newton {newton.__version__} has no SolverNeDO yet; use backend 'vbd'"
    return False, f"unknown cloth backend {backend!r}; choose from {list(BACKENDS)}"


# -- kernels ------------------------------------------------------------------------
@wp.kernel
def _set_mirrors(
    ids: wp.array[wp.int32],
    q: wp.array[wp.transform],
    qd: wp.array[wp.spatial_vector],
    base_q: wp.array[wp.transform],
    base_qd: wp.array[wp.spatial_vector],
):
    i = wp.tid()
    b = ids[i]
    base_q[b] = q[i]
    base_qd[b] = qd[i]


@wp.kernel
def _drive_mirrors(
    ids: wp.array[wp.int32],
    tau: float,
    base_q: wp.array[wp.transform],
    base_qd: wp.array[wp.spatial_vector],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
):
    i = wp.tid()
    b = ids[i]
    x = base_q[b]
    v = wp.spatial_top(base_qd[b])
    w = wp.spatial_bottom(base_qd[b])
    p = wp.transform_get_translation(x) + v * tau
    r = wp.transform_get_rotation(x)
    wl = wp.length(w)
    if wl > 1.0e-9:
        r = wp.normalize(wp.quat_from_axis_angle(w / wl, wl * tau) * r)
    body_q[b] = wp.transform(p, r)
    body_qd[b] = base_qd[b]


@wp.kernel
def _air_drag(
    tri: wp.array2d[wp.int32],
    x: wp.array[wp.vec3],
    v: wp.array[wp.vec3],
    wind: wp.vec3,
    normal_c: float,
    tangent_c: float,
    f: wp.array[wp.vec3],
):
    """Air resistance per triangle: strong against the face, weak along it (cloth slices through air edge-on)."""
    t = wp.tid()
    i, j, k = tri[t, 0], tri[t, 1], tri[t, 2]
    c = wp.cross(x[j] - x[i], x[k] - x[i])
    a2 = wp.length(c)
    if a2 < 1.0e-12:
        return
    n = c / a2
    area = 0.5 * a2
    vr = (v[i] + v[j] + v[k]) / 3.0 - wind
    vn = wp.dot(vr, n) * n
    ft = -(normal_c * vn + tangent_c * (vr - vn)) * (area / 3.0)
    wp.atomic_add(f, i, ft)
    wp.atomic_add(f, j, ft)
    wp.atomic_add(f, k, ft)


@wp.kernel
def _air_drag_gas(
    tri: wp.array2d[wp.int32],
    x: wp.array[wp.vec3],
    v: wp.array[wp.vec3],
    g: GridView,
    gu: wp.array[float],
    gv: wp.array[float],
    gw: wp.array[float],
    normal_c: float,
    tangent_c: float,
    f: wp.array[wp.vec3],
):
    """Air drag against the gas solver's moving air (smoke, blast, wind) sampled at each triangle."""
    t = wp.tid()
    i, j, k = tri[t, 0], tri[t, 1], tri[t, 2]
    c = wp.cross(x[j] - x[i], x[k] - x[i])
    a2 = wp.length(c)
    if a2 < 1.0e-12:
        return
    n = c / a2
    area = 0.5 * a2
    wind = gas_velocity(g, gu, gv, gw, (x[i] + x[j] + x[k]) / 3.0)
    vr = (v[i] + v[j] + v[k]) / 3.0 - wind
    vn = wp.dot(vr, n) * n
    ft = -(normal_c * vn + tangent_c * (vr - vn)) * (area / 3.0)
    wp.atomic_add(f, i, ft)
    wp.atomic_add(f, j, ft)
    wp.atomic_add(f, k, ft)


@wp.kernel
def _damp_velocities(qd: wp.array[wp.vec3], f: float):
    i = wp.tid()
    qd[i] = qd[i] * f


@wp.kernel
def _accumulate_reactions(
    soft_count: wp.array[wp.int32],
    soft_shape: wp.array[wp.int32],
    shape_body: wp.array[wp.int32],
    is_mirror: wp.array[wp.int32],
    contact_f: wp.array[wp.spatial_vector],
    row0: int,
    acc_f: wp.array[wp.vec3],
    acc_t: wp.array[wp.vec3],
):
    tid = wp.tid()
    if tid >= soft_count[0]:
        return
    s = soft_shape[tid]
    if s < 0:
        return
    b = shape_body[s]
    if b < 0 or is_mirror[b] == 0:
        return
    w = contact_f[row0 + tid]
    wp.atomic_add(acc_f, b, wp.spatial_top(w))
    wp.atomic_add(acc_t, b, wp.spatial_bottom(w))


@wp.kernel
def _gather_reactions(
    ids: wp.array[wp.int32],
    scale: float,
    acc_f: wp.array[wp.vec3],
    acc_t: wp.array[wp.vec3],
    out_f: wp.array[wp.vec3],
    out_t: wp.array[wp.vec3],
):
    i = wp.tid()
    b = ids[i]
    out_f[i] = acc_f[b] * scale
    out_t[i] = acc_t[b] * scale
    acc_f[b] = wp.vec3(0.0)
    acc_t[b] = wp.vec3(0.0)


def _rotate(q, v):
    """Rotate v by quaternion q = (x, y, z, w)."""
    u, w = np.asarray(q[:3], float), float(q[3])
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def _quat(deg) -> wp.quat:
    m = euler_matrix(deg)
    return wp.quat_from_matrix(wp.mat33(*m.ravel().tolist()))


# -- the solver -----------------------------------------------------------------------
class ClothSolver:
    def __init__(
        self,
        name: str = "cloth",
        substeps: int = 24,
        iterations: int = 10,
        backend: str = "vbd",
        self_contact: bool = False,
        air_drag: float = 1.0,
    ):
        if backend == "zozo":
            raise ValueError("backend 'zozo' is ZozoClothSolver (orrunfx.solvers.cloth_zozo), not ClothSolver")
        ok, why = backend_available(backend)
        if not ok:
            raise BackendUnavailable(why)
        self.name = name
        self.substeps = substeps
        self.iterations = iterations
        self.backend = backend
        self.self_contact = self_contact
        # Linear air resistance [N s / m^3]: force per unit area per unit speed against the cloth face.
        # Without it cloth swings as if in a vacuum. Wind from field emitters plugs in here in phase 3.
        self.air_drag = air_drag
        self.model = None

    # -- build -----------------------------------------------------------------------
    def build(self, scene: Scene, device: str) -> None:
        self.device = device
        self.scene = scene
        b = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=wp.vec3(*scene.settings.gravity))
        add_static_colliders(b, scene, mu=0.5)

        # mirrors of colliders owned by solvers coupled into this one
        sources = {r["source"] for r in scene.coupling if r["target"] == self.name}
        self.mirror_ids: dict[str, list[int]] = {}
        self.body_of: dict[str, int] = {}
        for o in scene.colliders():
            if o.solver == self.name or o.solver not in sources:
                continue
            pos, rot = self._initial_pose(o)
            body = b.add_body(xform=wp.transform(pos, rot), is_kinematic=True, label=o.name)
            b.add_shape_box(body, hx=o.half_extents[0], hy=o.half_extents[1], hz=o.half_extents[2],
                            cfg=newton.ModelBuilder.ShapeConfig(mu=0.5, density=1000.0))  # fmt: skip
            self.mirror_ids.setdefault(o.solver, []).append(body)
            self.body_of[o.name] = body
        self._mirror_pieces(b, scene, sources)

        # mesh bodies: still ones only (a deforming body needs the zozo backend)
        from .cloth_zozo import body_frames

        for mc in scene.mesh_colliders:
            if mc.solver != self.name:
                continue
            times, frames, tris, mu = body_frames(mc)
            if len(times) > 1:
                raise ValueError(f"mesh collider {mc.name!r} moves; a moving body needs the zozo cloth backend")
            mesh = newton.Mesh(frames[0].astype(np.float32), tris.astype(np.int32).ravel(), is_solid=False)
            b.add_shape_mesh(-1, mesh=mesh, cfg=newton.ModelBuilder.ShapeConfig(mu=mu), label=mc.name)
        if "character" in sources:  # a character that holds still (rule character -> cloth)
            from .character import character_frames

            for c in scene.characters:
                if len(c.keys) > 1:
                    raise ValueError(f"character {c.name!r} moves; cloth on a moving character needs the zozo backend")
                times, frames, tris, mu = character_frames(c, float(scene.settings.fps), device)
                mesh = newton.Mesh(frames[-1].astype(np.float32), tris.astype(np.int32).ravel(), is_solid=False)
                b.add_shape_mesh(-1, mesh=mesh, cfg=newton.ModelBuilder.ShapeConfig(mu=mu), label=c.name)

        # hardware: dynamic rigid pieces solved with the cloth
        self.hardware = [h for h in scene.hardware if h.solver == self.name]
        self._hw_init_vel = []
        for h in self.hardware:
            m = mats.rigid(h.material)
            if h.keys:
                raise ValueError(f"hardware {h.name!r}: moving a fixed piece by keys needs the zozo cloth backend")
            # fixed hardware is kinematic: it keeps its pose, as if riveted to something solid
            body = b.add_body(xform=wp.transform(h.position, _quat(h.rotation)), is_kinematic=h.fixed, label=h.name)
            cfg = newton.ModelBuilder.ShapeConfig(density=h.density or m.density, mu=m.friction)
            if h.shape == "mesh":  # a modeled piece collides with its own surface, as a solid
                v, f = mesh_surface(h)
                solid = newton.Mesh(v.astype(np.float32), f.astype(np.int32).ravel(), is_solid=True)
                b.add_shape_mesh(body, mesh=solid, cfg=cfg)
            for centre, half in [] if h.shape == "mesh" else hardware_boxes(h):  # a frame is its bars, one body
                b.add_shape_box(body, xform=wp.transform(centre, wp.quat_identity()), hx=half[0], hy=half[1], hz=half[2], cfg=cfg)
            self.body_of[h.name] = body
            self._hw_init_vel.append((body, h.velocity))

        # sheets: garments and straps
        self.objects: dict[str, dict] = {}
        self.attachment_records: list[tuple[int, int, tuple]] = []  # (particle, body, body-local point)
        self._springs: list[tuple[int, int]] = []
        if any(sn.solver == self.name for sn in scene.snaps):
            raise ValueError("snaps need the zozo cloth backend")
        garments = [g for g in scene.garments if g.solver == self.name]
        meshes = self._stacked_garments(scene, garments)
        for g in garments:
            self._add_garment(b, g, meshes[g.name])
        for s in scene.straps:
            if s.solver == self.name:
                self._add_strap(b, s)

        for a in scene.attachments:
            if a.object in self.objects:
                self._attach(b, a)

        b.color(include_bending=True)
        if self._springs:
            self._recolor_with_springs(b)
        self.model = b.finalize(device=device)
        if self._springs:
            x0 = self.model.particle_q.numpy()
            sp = np.array(self._springs)
            self._seam_gap0 = np.linalg.norm(x0[sp[:, 0]] - x0[sp[:, 1]], axis=1).astype(np.float32)
        self.model.soft_contact_ke = 1.0e4
        self.model.soft_contact_kd = 1.0e-2
        self.friction = 0.5
        self.gravity = tuple(scene.settings.gravity)
        self.model.soft_contact_mu = self.friction
        # Sewing phase (as in Marvelous Designer): contact is frictionless until the seams have closed,
        # otherwise friction against the body locks the panels apart.
        self.sew_time = max((g.sew_time for g in scene.garments if g.solver == self.name), default=0.0)
        self.sew_time = self.sew_time if self._springs else 0.0

        thickness = [o["thickness"] for o in self.objects.values()] or [0.002]
        self.solver = newton.solvers.SolverVBD(
            self.model,
            iterations=self.iterations,
            particle_enable_self_contact=self.self_contact,
            particle_self_contact_radius=0.5 * min(thickness) if self.self_contact else None,
            particle_self_contact_margin=1.0 * min(thickness) if self.self_contact else None,
            deterministic=determinism.mode(),
        )
        self.pipeline = newton.CollisionPipeline(self.model, include_static_kinematic_pairs=False)
        self.contacts = self.pipeline.contacts()
        self.control = self.model.control()

        nb = max(self.model.body_count, 1)
        mirror_flag = np.zeros(nb, np.int32)
        for ids in self.mirror_ids.values():
            mirror_flag[ids] = 1
        self._is_mirror = wp.array(mirror_flag, dtype=wp.int32, device=device)
        self._mirror_arr = {k: wp.array(v, dtype=wp.int32, device=device) for k, v in self.mirror_ids.items()}
        self._all_mirrors = wp.array(sorted(self.body_of[n] for n in self._mirror_names()), dtype=wp.int32, device=device)
        self._base_q = wp.clone(self.model.body_q) if self.model.body_count else wp.zeros(1, dtype=wp.transform, device=device)
        self._base_qd = wp.zeros(nb, dtype=wp.spatial_vector, device=device)
        self._acc_f = wp.zeros(nb, dtype=wp.vec3, device=device)
        self._acc_t = wp.zeros(nb, dtype=wp.vec3, device=device)
        self.observables = None
        if self.mirror_ids and self.model.particle_count:
            self.observables = self.solver.observables({self.solver.ObservableKind.CONTACT_F}, contacts=self.contacts)
        self.reset()

    def _mirror_names(self) -> list[str]:
        mirrored = {i for ids in self.mirror_ids.values() for i in ids}
        return [n for n, i in self.body_of.items() if i in mirrored]

    def _mirror_pieces(self, b, scene: Scene, sources: set) -> None:
        """Breakable pieces of a coupled rigid solver, as kinematic mirrors with their real convex shapes, in
        the rigid solver's body order (its boxes, then each breakable's pieces)."""
        from ..destruction import build as D

        for br in getattr(scene, "breakables", []):
            if br.solver not in sources or br.solver == self.name:
                continue
            for p in D.break_up(br).pieces:
                body = b.add_body(xform=wp.transform(tuple(p.centre), wp.quat_identity()), is_kinematic=True,
                                  label=f"{br.name}/{p.index}")
                mesh = newton.Mesh(p.hull_vertices.astype(np.float32), p.hull_faces.astype(np.int32).flatten(),
                                   compute_inertia=False)
                b.add_shape_convex_hull(body, mesh=mesh, cfg=newton.ModelBuilder.ShapeConfig(mu=0.5, density=1000.0))
                self.mirror_ids.setdefault(br.solver, []).append(body)
                self.body_of[f"{br.name}/{p.index}"] = body

    @staticmethod
    def _initial_pose(o):
        if isinstance(o, AnimatedBox):
            from .animated import sample

            p, q = sample(o, 0.0)
            return wp.vec3(*p), wp.quat(*q)
        return wp.vec3(*o.position), wp.quat_identity()

    def _add_sheet(self, b, name, kind, rest_uv, flat, placed, tris, tri_mat, panel_ranges=None, edges=None, offset=0.0):
        """Add one sheet object. ``flat`` positions give the rest shape; ``placed`` the start pose."""
        start = b.particle_count
        n = len(flat)
        p0 = flat[tris[:, 0]]
        area = 0.5 * np.linalg.norm(np.cross(flat[tris[:, 1]] - p0, flat[tris[:, 2]] - p0), axis=1)
        mass = np.zeros(n)
        radius = np.zeros(n)
        for t, (tri, m) in enumerate(zip(tris, tri_mat, strict=True)):
            mass[tri] += m.areal_density * area[t] / 3.0
            radius[tri] = np.maximum(radius[tri], 0.5 * m.thickness + offset)  # contact offset: kept this much further out
        b.add_particles(flat.tolist(), [(0.0, 0.0, 0.0)] * n, mass.tolist(), radius=radius.tolist())
        lame = [mats.membrane_lame(m) for m in tri_mat]
        g = tris + start
        b.add_triangles(g[:, 0], g[:, 1], g[:, 2], tri_ke=[x[0] for x in lame], tri_ka=[x[1] for x in lame],
                        tri_kd=[m.damping for m in tri_mat])  # fmt: skip

        # bending: discrete shells, k_edge = 6 D L / (A1 + A2) so stiffness is resolution independent
        from newton._src.utils.mesh import MeshAdjacency

        adj = MeshAdjacency(g.tolist())
        e = np.asarray(adj.edge_indices)
        if len(e):
            tri_of = {}
            for t, tri in enumerate(g):
                for a, c in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                    tri_of.setdefault((min(a, c), max(a, c)), []).append(t)
            ke, kd = [], []
            for o0, o1, v0, v1 in e:
                ts = tri_of.get((min(v0, v1), max(v0, v1)), [])
                L = float(np.linalg.norm(flat[v0 - start] - flat[v1 - start]))
                a_sum = float(sum(area[t] for t in ts))
                D = float(np.mean([tri_mat[t].bend for t in ts])) if ts else 0.0
                ke.append(6.0 * D * L / a_sum if (o0 >= 0 and o1 >= 0 and a_sum > 0) else 0.0)
                kd.append(float(np.mean([tri_mat[t].damping for t in ts])) if ts else 0.0)
            b.add_edges(e[:, 0].tolist(), e[:, 1].tolist(), e[:, 2].tolist(), e[:, 3].tolist(),
                        rest=[0.0] * len(e), edge_ke=ke, edge_kd=kd)  # fmt: skip
        # start pose (may be curved); the rest shape stays flat
        for i in range(n):
            b.particle_q[start + i] = wp.vec3(*placed[i])
        thick = max(m.thickness for m in tri_mat)
        stretch = float(np.mean([m.stretch for m in tri_mat]))
        self.objects[name] = {
            "kind": kind,
            "start": start,
            "count": n,
            "triangles": tris.copy(),
            "rest_uv": rest_uv,
            "flat": flat,
            "panel_ranges": panel_ranges or {},
            "edges": edges or {},
            "thickness": thick,
            "stretch": stretch,
        }
        return start

    def _stacked_garments(self, scene: Scene, garments: list[Garment]) -> dict:
        """Each garment meshed and placed, higher layers pushed out clear of the lower ones."""
        from .cloth_zozo import body_frames

        check_layers(garments)
        meshes = {g.name: build_garment(g.panels, g.seams, g.resolution, g.tacks) for g in garments}
        obstacles = []
        for mc in scene.mesh_colliders:
            if mc.solver == self.name:
                _, frames, tris, _ = body_frames(mc)
                obstacles.append((frames[0], tris))
        for o in scene.colliders():
            pos, rot = self._initial_pose(o)
            r = np.array(wp.quat_to_matrix(rot), float).reshape(3, 3)
            obstacles.append(box_obstacle(np.array(pos, float), o.half_extents, r))
        sheets = [{"name": g.name, "positions": meshes[g.name].positions, "triangles": meshes[g.name].triangles,
                   "layers": vertex_layers(g, meshes[g.name].vertex_panel), "resolution": g.resolution,
                   "offset": g.contact_offset} for g in garments]  # fmt: skip
        self.layer_push = stack_layers(sheets, obstacles)
        return meshes

    def _add_garment(self, b, g: Garment, gm=None) -> None:
        if g.pressure:
            raise ValueError(f"garment {g.name!r}: inflation pressure needs the zozo cloth backend")
        gm = gm if gm is not None else build_garment(g.panels, g.seams, g.resolution, g.tacks)
        if g.shrink_weft != 1.0 or g.shrink_warp != 1.0:
            # VBD's rest shape is fixed at build: the garment starts already shrunk (ZOZO shrinks it while sewing)
            gm.rest = gm.rest * np.array([g.shrink_weft, g.shrink_warp])
        flat = np.zeros_like(gm.positions)
        ranges = {}
        offs = gm.panel_offset + [len(gm.rest)]
        for i, p in enumerate(g.panels):
            lo, hi = offs[i], offs[i + 1]
            flat[lo:hi] = place(gm.rest[lo:hi], p.position, p.rotation, 0.0)
            ranges[p.name] = (lo, hi)
        tri_mat = [mats.sheet(g.panels[i].material) for i in gm.tri_panel]
        edges = {g.panels[i].name: gm.panel_edges[i] for i in range(len(g.panels))}
        start = self._add_sheet(b, g.name, "garment", gm.rest, flat, gm.positions, gm.triangles, tri_mat, ranges, edges,
                                offset=g.contact_offset)  # fmt: skip
        for (a, c), si in zip(gm.seam_pairs, gm.seam_of_pair, strict=True):
            # critically damped seam springs: seams close without snapping the panels around
            joins = g.seams + g.tacks
            k = float(joins[si].stiffness) if si < len(joins) else DART_STIFFNESS  # darts come after the tacks
            m_pair = 0.5 * (b.particle_mass[int(a) + start] + b.particle_mass[int(c) + start])
            b.add_spring(int(a) + start, int(c) + start, k, 2.0 * math.sqrt(k * max(m_pair, 1e-9)), 0.0)
            b.spring_rest_length[-1] = 0.0
            self._springs.append((int(a) + start, int(c) + start))
        self.objects[g.name]["seam_pairs"] = gm.seam_pairs + start

    def _add_strap(self, b, s: Strap) -> None:
        m = strip_mesh(s.width, strap_length(s), s.resolution, s.holes)
        pos = lay_strap(s, m.uv)
        tri_mat = [mats.sheet(s.material)] * len(m.triangles)
        edges = {"start": m.edges[0], "end": m.edges[2], "right": m.edges[1], "left": m.edges[3]}
        self._add_sheet(b, s.name, "strap", m.uv, pos, pos, m.triangles, tri_mat, edges=edges)

    # -- attachments -------------------------------------------------------------------
    def select(self, obj: str, where: str, length: float = 0.0) -> list[int]:
        """Global particle ids for an attachment location (see Attachment.where and .length)."""
        o = self.objects[obj]
        if o["kind"] == "strap":
            if where not in o["edges"]:
                raise ValueError(f"strap {obj!r}: where must be one of {sorted(o['edges'])}, got {where!r}")
            ids = set(o["edges"][where])
            if length > 0 and where in ("start", "end"):
                v = o["rest_uv"][:, 1]
                near = v <= v.min() + length + 1e-9 if where == "start" else v >= v.max() - length - 1e-9
                ids |= set(np.nonzero(near)[0].tolist())
            return [o["start"] + i for i in sorted(ids)]
        parts = where.split(":")
        if len(parts) == 2 and parts[1].startswith("@") and parts[0] in o.get("panel_ranges", {}):
            # a line across the panel at this share of the way along its u (0 = its left end, 1 = its right)
            lo, hi = o["panel_ranges"][parts[0]]
            u = o["rest_uv"][lo:hi, 0]
            try:
                share = float(parts[1][1:])
            except ValueError:
                raise ValueError(f"garment {obj!r}: {where!r}: give the share along the panel as '@0.5'") from None
            if not 0.0 <= share <= 1.0:
                raise ValueError(f"garment {obj!r}: {where!r}: the share along the panel is outside 0 to 1")
            d = np.abs(u - (u.min() + share * (u.max() - u.min())))
            return [o["start"] + lo + int(i) for i in np.nonzero(d <= d.min() + 0.006)[0]]
        if len(parts) not in (2, 3) or parts[0] not in o["edges"]:
            raise ValueError(f"garment {obj!r}: where must be 'panel:edge', 'panel:edge:k' or 'panel:@share', got {where!r}")
        edge_list = o["edges"][parts[0]]
        e = int(parts[1])
        if not 0 <= e < len(edge_list):
            raise ValueError(f"panel {parts[0]!r} has no edge {e}")
        vs = edge_list[e]
        if len(parts) == 3:
            vs = [vs[int(parts[2])]]
        return [o["start"] + v for v in vs]

    def _attach(self, b, a: Attachment) -> None:
        ids = self.select(a.object, a.where, a.length)
        still_body = any(m.name == a.target and m.solver == self.name for m in self.scene.mesh_colliders)
        if a.target == "world" or still_body:  # VBD's mesh bodies never move (a moving one needs zozo)
            if a.stiffness is None:
                for i in ids:
                    b.particle_mass[i] = 0.0
                    b.particle_flags[i] = int(b.particle_flags[i]) & ~int(newton.ParticleFlags.ACTIVE)
                return
            anchor = self.body_of.get("__world__")
            if anchor is None:
                anchor = b.add_body(xform=wp.transform_identity(), is_kinematic=True, label="__world__")
                self.body_of["__world__"] = anchor
            body, xf = anchor, (np.zeros(3), np.eye(3))
        elif a.target in self.body_of:
            body = self.body_of[a.target]
            tq = b.body_q[body]
            xf = (np.array(tq[:3], float), np.array(wp.quat_to_matrix(wp.quat(*tq[3:])), float).reshape(3, 3))
        else:
            raise ValueError(
                f"attachment target {a.target!r} is not 'world', hardware of this solver, or a collider coupled into it"
            )
        k = math.inf if a.stiffness is None else float(a.stiffness)
        for i in ids:
            p = np.array(b.particle_q[i], float)
            local = xf[1].T @ (p - xf[0])
            b.add_attachment_particle_body(i, body, body_point=tuple(local.tolist()), stiffness=k)
            self.attachment_records.append((i, body, tuple(local.tolist())))

    def _recolor_with_springs(self, b) -> None:
        """VBD colors only triangles and bending edges; seam springs must not join two same-color particles."""
        from newton._src.sim.graph_coloring import color_graph, construct_particle_graph

        tri = np.array(b.tri_indices, np.int32)
        edges = np.array(b.edge_indices, np.int32)
        graph = construct_particle_graph(tri, None, edges, None, None, None).numpy()
        allg = np.concatenate([graph, np.array(self._springs, np.int32)])
        groups = color_graph(b.particle_count, wp.array(allg, dtype=wp.int32, device="cpu"))
        b.set_coloring(groups)

    # -- SolverAdapter -------------------------------------------------------------------
    def reset(self) -> None:
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        if self._hw_init_vel:
            qd = self.state_0.body_qd.numpy()
            for body, v in self._hw_init_vel:
                qd[body, :3] = v
            self.state_0.body_qd.assign(qd)
        if self.model.body_count:
            wp.copy(self._base_q, self.model.body_q)
        self._base_qd.zero_()
        self._tau = 0.0
        self.time = 0.0
        self._sewing = None
        self._sew_done = False
        self._acc_f.zero_()
        self._acc_t.zero_()
        self._acc_steps = {k: 0 for k in self.mirror_ids}
        self.solver.reset(self.state_0)

    @property
    def sewing(self) -> bool:
        return self.time < self.sew_time

    def _sew(self) -> None:
        """Seams close at a steady pace: each seam spring's rest length shrinks from the starting
        gap to zero over the first 70 % of the sewing time, so panels are drawn together instead
        of snapping shut and flinging fabric."""
        if not self._springs:
            return
        u = 1.0 if self.sew_time <= 0 else min(1.0, self.time / (0.7 * self.sew_time))
        if u >= 1.0 and self._sew_done:
            return
        self.model.spring_rest_length.assign(self._seam_gap0 * (1.0 - u))
        self._sew_done = u >= 1.0

    def step(self, dt: float) -> None:
        if self._sewing != self.sewing:
            # Sewing phase: no gravity and no friction while the seams draw the panels together
            # around the body, then the garment settles under gravity (as Marvelous Designer does).
            self._sewing = self.sewing
            self.model.soft_contact_mu = 0.0 if self._sewing else self.friction
            self.model.set_gravity((0.0, 0.0, 0.0) if self._sewing else self.gravity)
        self._sew()
        self.time += dt
        self._tau += dt
        if self._all_mirrors.shape[0]:
            wp.launch(_drive_mirrors, self._all_mirrors.shape[0],
                      [self._all_mirrors, self._tau, self._base_q, self._base_qd, self.state_0.body_q, self.state_0.body_qd],
                      device=self.device)  # fmt: skip
        self.state_0.clear_forces()
        field = getattr(self, "_gas_field", None)
        if self.air_drag > 0 and self.model.tri_count and field is not None:
            wp.launch(_air_drag_gas, self.model.tri_count,
                      [self.model.tri_indices, self.state_0.particle_q, self.state_0.particle_qd, field.view, field.u,
                       field.v, field.w, self.air_drag, 0.1 * self.air_drag, self.state_0.particle_f],
                      device=self.device)  # fmt: skip
        elif self.air_drag > 0 and self.model.tri_count:
            wp.launch(_air_drag, self.model.tri_count,
                      [self.model.tri_indices, self.state_0.particle_q, self.state_0.particle_qd, wp.vec3(0.0, 0.0, 0.0),
                       self.air_drag, 0.1 * self.air_drag, self.state_0.particle_f],
                      device=self.device)  # fmt: skip
        self.pipeline.collide(self.state_0, self.contacts)
        self.solver.step(self.state_0, self.state_1, self.control, self.contacts, dt, observables=self.observables)
        self.state_0, self.state_1 = self.state_1, self.state_0
        if self._sewing and self.model.particle_count:
            wp.launch(_damp_velocities, self.model.particle_count, [self.state_0.particle_qd, math.exp(-SEW_DAMPING * dt)],
                      device=self.device)  # fmt: skip
        if self.observables is not None:
            c = self.contacts
            wp.launch(_accumulate_reactions, c.soft_contact_max,
                      [c.soft_contact_count, c.soft_contact_shape, self.model.shape_body, self._is_mirror,
                       self.observables.contact_f, c.rigid_contact_max, self._acc_f, self._acc_t],
                      device=self.device)  # fmt: skip
            for k in self._acc_steps:
                self._acc_steps[k] += 1

    def stats(self) -> dict:
        x = self.state_0.particle_q.numpy()
        out = {"backend": self.backend, "sewing": self.sewing, "objects": {}, "hardware": {}}
        for name, o in self.objects.items():
            p = x[o["start"] : o["start"] + o["count"]]
            out["objects"][name] = {
                "kind": o["kind"],
                "vertices": o["count"],
                "triangles": len(o["triangles"]),
                "min_z": float(p[:, 2].min()),
                "centroid": p.mean(0).tolist(),
                "max_stretch": self.max_stretch(name),
            }
            if o["kind"] == "garment":
                out["objects"][name]["seam_gap"] = self.seam_gap(name)
            else:
                out["objects"][name]["tension"] = self.strap_tension(name)
        if self.hardware:
            q = self.state_0.body_q.numpy()
            for h in self.hardware:
                i = self.body_of[h.name]
                out["hardware"][h.name] = {"position": q[i, :3].tolist(), "rotation": q[i, 3:].tolist()}
        return out

    # -- coupling ---------------------------------------------------------------------------
    def set_velocity_field(self, source: str, field) -> None:
        """Feel a gas solver's moving air (coupling rule mode "field"): drag pulls the cloth along with it."""
        self._gas_field = field

    def set_colliders(self, source: str, colliders: BoxColliders) -> None:
        ids = self._mirror_arr.get(source)
        if ids is None:
            return
        if colliders.count != ids.shape[0]:
            raise ValueError(f"{source}: expected {ids.shape[0]} colliders, got {colliders.count}")
        # the source solver may live on another device (e.g. animated colliders on the CPU, cloth on CUDA)
        q = colliders.transform if colliders.transform.device == ids.device else colliders.transform.to(ids.device)
        qd = colliders.velocity if colliders.velocity.device == ids.device else colliders.velocity.to(ids.device)
        wp.launch(_set_mirrors, colliders.count, [ids, q, qd, self._base_q, self._base_qd], device=self.device)
        self._tau = 0.0

    def reaction_forces(self, source: str) -> ForceBatch | None:
        ids = self._mirror_arr.get(source)
        if ids is None:
            return None
        n = ids.shape[0]
        out = ForceBatch(wp.zeros(n, dtype=wp.vec3, device=self.device), wp.zeros(n, dtype=wp.vec3, device=self.device))
        steps = self._acc_steps.get(source, 0)
        wp.launch(_gather_reactions, n, [ids, 1.0 / max(steps, 1), self._acc_f, self._acc_t, out.force, out.torque],
                  device=self.device)  # fmt: skip
        self._acc_steps[source] = 0
        return out

    # -- data out ---------------------------------------------------------------------------
    def state_arrays(self) -> list:
        """What the engine's NaN guard checks after every frame."""
        st = self.state_0
        return [a for a in (st.particle_q, st.particle_qd, st.body_q, st.body_qd) if a is not None and a.size]

    def positions(self, name: str | None = None) -> np.ndarray:
        x = self.state_0.particle_q.numpy()
        if name is None:
            return x
        o = self.objects[name]
        return x[o["start"] : o["start"] + o["count"]]

    def triangles(self, name: str) -> np.ndarray:
        return self.objects[name]["triangles"]

    def body_transforms(self) -> np.ndarray:
        return self.state_0.body_q.numpy()

    def max_stretch(self, name: str) -> float:
        """Largest edge length over its flat rest length, minus 1 (0.02 = 2 % stretch)."""
        o = self.objects[name]
        p = self.positions(name)
        t = o["triangles"]
        e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
        rest = np.linalg.norm(o["flat"][e[:, 0]] - o["flat"][e[:, 1]], axis=1)
        cur = np.linalg.norm(p[e[:, 0]] - p[e[:, 1]], axis=1)
        return float((cur / np.maximum(rest, 1e-12)).max() - 1.0)

    def strap_tension(self, name: str) -> float:
        """Axial tension in a strap [N], from the mean stretch of its lengthwise edges.

        Uses the material's membrane stiffness, so it is the force the strap
        carries: a hanging buckle's weight shows up here.
        """
        o = self.objects[name]
        if o["kind"] != "strap":
            raise ValueError(f"{name!r} is not a strap")
        p = self.positions(name)
        uv = o["rest_uv"]
        t = o["triangles"]
        e = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1), axis=0)
        d = uv[e[:, 1]] - uv[e[:, 0]]
        along = np.abs(d[:, 0]) < 1e-9  # edges parallel to the strap
        e = e[along]
        rest = np.abs(d[along, 1])
        strain = np.linalg.norm(p[e[:, 0]] - p[e[:, 1]], axis=1) / rest - 1.0
        width = float(uv[:, 0].max() - uv[:, 0].min())
        return float(o["stretch"] * width * strain.mean())

    def seam_gap(self, name: str) -> float:
        """Largest distance between two sewn points (0 once a garment is fully sewn)."""
        pairs = self.objects[name].get("seam_pairs")
        if pairs is None or not len(pairs):
            return 0.0
        x = self.state_0.particle_q.numpy()
        return float(np.linalg.norm(x[pairs[:, 0]] - x[pairs[:, 1]], axis=1).max())

    def attachment_error(self) -> float:
        """Largest distance between an attached particle and its anchor on the body [m]."""
        if not self.attachment_records:
            return 0.0
        x = self.state_0.particle_q.numpy()
        q = self.state_0.body_q.numpy()
        worst = 0.0
        for i, body, local in self.attachment_records:
            t = q[body]
            anchor = _rotate(t[3:], np.array(local)) + t[:3]
            worst = max(worst, float(np.linalg.norm(x[i] - anchor)))
        return worst

    def hardware_names(self) -> list[str]:
        return [h.name for h in self.hardware]

    def hardware_transform(self, name: str) -> np.ndarray:
        return self.state_0.body_q.numpy()[self.body_of[name]]

    def hardware_mass(self, name: str) -> float:
        return float(self.model.body_mass.numpy()[self.body_of[name]])


__all__ = ["BACKENDS", "BackendUnavailable", "ClothSolver", "Hardware", "backend_available"]

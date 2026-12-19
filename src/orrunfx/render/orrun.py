# SPDX-License-Identifier: GPL-3.0-or-later
"""Final renders with Orrun Render: a scene as the viewport shows it, read into an ``orrunrender`` Scene.

:class:`Shot` is one frame of what there is to render, as plain data (no Qt): the Orrun FX scene, a ``Snapshot`` of
the frame (``core/snapshot.py``: rigid transforms, cloth, characters, sheets, fluid points, MPM surfaces, hair), the
Look, the camera, what is hidden, the displayed fields and geometry, and the frame's baked smoke (a VDB). The Vulkan
viewport makes one from what it shows (Rendered and Render Image); ``shot_from_engine`` makes one headless from the
engine's own state (MCP ``render_final``, render pods).

:func:`build_scene` turns a Shot into an orrunrender Scene, each thing as what it is:

- fields (field nodes' brick stores, textured imports with their tiles) traced straight from their bricks;
- rigid boxes, broken pieces, metal sheets, cloth and character skin meshes (sim output) as triangle meshes, in the
  Look's physical materials (cloth fabrics, metals, concrete/glass/wood, skin with subsurface);
- liquid as its particles' surface (Zhu and Bridson, ``mpm/surface.py``) in water;
- sand, snow and mud as their surfaces' brick stores in their material's colour and roughness;
- smoke and fire as a volume (the baked VDB's density, temperature and flame, the Cycles pyro look);
- hair as strands (Huang near-field fibres), when the film renderer takes them;
- the Look's lamps and world (constant or the ground/horizon/zenith gradient) and its floor.

:func:`render_shot` renders a Shot in film mode to a multilayer EXR with Blender's pass names (the Combined image,
Depth, Normal, Albedo, light passes and Cryptomatte, ``orrunrender.slang.aov``) and a display PNG beside it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

FLOOR_REACH = 50.0  # the floor's half size, metres past the scene's middle (it reads as endless)
BOX_MATERIAL = "plastic"
TANK_MATERIAL = "glass"
CHARACTER_MATERIAL = "skin"
WATER = "water"
NAME_LIMIT = 63  # Cryptomatte object names


@dataclass
class FieldItem:
    """A field to render: its brick store (``unified.bricks.BrickStore``), or ``parts`` (the textured imports it is
    drawn from: [(store, 4x4 local-to-world)]); ``colour`` sRGB for an untextured store, or a physical material."""

    name: str
    store: Any = None
    parts: list | None = None
    colour: tuple = (0.62, 0.60, 0.58)
    material: str | None = None
    roughness: float | None = None


@dataclass
class MeshItem:
    """Displayed geometry that is a triangle mesh (a mesh node's output): points (V, 3), triangles (T, 3)."""

    name: str
    points: np.ndarray
    triangles: np.ndarray
    material: str = "plastic"
    colour: tuple | None = None  # linear RGB in place of the material's base colour


@dataclass
class ShotCamera:
    """The camera: eye, target, up and the VERTICAL field of view (radians), as the viewport's orbit camera."""

    eye: tuple
    target: tuple
    up: tuple = (0.0, 0.0, 1.0)
    fov: float = math.radians(40.0)


@dataclass
class Shot:
    scene: Any
    snap: Any = None
    look: Any = None
    camera: ShotCamera | None = None
    hidden: frozenset = frozenset()
    fields: list[FieldItem] = field(default_factory=list)
    meshes: list[MeshItem] = field(default_factory=list)
    gas_vdb: str | None = None  # the frame's baked smoke and fire
    gas_grids: dict | None = None  # or the same grids in memory (read_vdb's layout)
    # or the solver's gas as it is now (solvers.gas.GasDomainSolver.volume, also Snapshot.gas_volume)
    gas_volume: dict | None = None
    ground: float | None = 0.0  # the floor's height (None: no floor even when the Look has one)
    frame: int = 0
    strands: list = field(default_factory=list)  # orrunrender Strands of displayed hair (a groom node)
    tank: bool = True  # draw the tank's glass (the viewport's Show Tank)


# -- camera ---------------------------------------------------------------------------------------------------------
def render_camera(cam: ShotCamera, width: int, height: int):
    """The renderer's camera (horizontal fov) for an orbit camera (vertical fov)."""
    from orrunrender.scene import Camera

    hfov = 2.0 * math.atan(math.tan(0.5 * cam.fov) * width / max(1, height))
    return Camera(position=tuple(map(float, cam.eye)), target=tuple(map(float, cam.target)),
                  up=tuple(map(float, cam.up)), fov_deg=math.degrees(hfov), width=int(width), height=int(height))


def frame_camera(lo, hi, aspect: float = 16 / 9, fov: float = math.radians(35.0)) -> ShotCamera:
    """A three-quarter view that frames the box lo..hi (headless renders without a camera)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    c = 0.5 * (lo + hi)
    r = max(float(np.linalg.norm(hi - lo)) * 0.5, 0.05)
    vfov = fov if aspect >= 1 else 2 * math.atan(math.tan(fov / 2) / aspect)
    dist = r / math.sin(0.5 * min(vfov, 2 * math.atan(math.tan(vfov / 2) * aspect))) * 1.05
    d = np.array([0.62, -0.72, 0.42])
    d /= np.linalg.norm(d)
    return ShotCamera(tuple(c + d * dist), tuple(c), (0.0, 0.0, 1.0), vfov)


# -- bricks ---------------------------------------------------------------------------------------------------------
def tile_channels(store) -> dict:
    """The store's tile channels as the renderer's ``field_tiles.TileChannel`` (same codec, size and encoding)."""
    from orrunrender import field_tiles as FT

    return {k: FT.TileChannel(k, ch.codec, int(ch.r), ch.encoding, tuple(ch.default), width=int(ch.width),
                              scale=ch.scale, offset=ch.offset)
            for k, ch in store.tile_channels.items()}


def brickset_from_store(store, tiles: bool = True):
    """A U1 BrickStore (``orrunfx.unified.bricks``) as the renderer's ``orrunrender.field.BrickSet``: the same
    arrays (levels' coords, distances, sharp-edge records and, with ``tiles``, level 0's surface tiles), no
    copies. The renderer shades from level 0's tiles only (coarse levels' hits read level 0's)."""
    from orrunrender import field as F

    # U1 grids keep headroom below the object (top0 bricks at the top level, ~1000 level-0 bricks): moved to start
    # at 0, as the renderer packs brick coords in 10 bits a side. The shift is whole top-level bricks, so every
    # level's parent relation (level l + 1 brick i over 2i, 2i + 1) holds.
    top_l = len(store.levels) - 1
    t0 = np.asarray(store.top0 if getattr(store, "dense_top", False) else (0, 0, 0), np.int64)
    levels = []
    for i, lv in enumerate(store.levels):
        if lv.sdf is None:
            continue
        kw: dict = {}
        if i == 0:
            ec, ep = getattr(lv, "edge_cell", None), getattr(lv, "edge_planes", None)
            if ec is not None and len(ec):
                kw = {"edge_cell": np.asarray(ec), "edge_planes": np.asarray(ep)}
            if tiles and store.tile_channels and lv.ntiles:
                kw.update(facing=lv.facing, tile_first=lv.tile_first,
                          tiles={k: lv.tiles[k] for k in store.tile_channels if k in lv.tiles})
        coord = np.asarray(lv.coord, np.int64) - t0 * (1 << (top_l - i))
        levels.append(F.BrickLevel(coord=coord.astype(np.int32), sdf=lv.sdf, **kw))
    origin = np.asarray(store.origin, np.float64) + t0 * (1 << top_l) * 8 * float(store.cell)
    top = ((0, 0, 0), tuple(int(v) for v in store.top)) if getattr(store, "dense_top", False) and any(store.top) \
        else None
    chans = tile_channels(store) if tiles and levels and levels[0].facing is not None else {}
    bs = F.BrickSet(cell=float(store.cell), origin=origin, levels=levels, band=float(store.band), top_box=top,
                    channels=chans)
    bs.source_folder = getattr(store, "folder", None)  # the neural bake (NtcBaker) bakes from this saved folder
    return bs


# -- the scene ------------------------------------------------------------------------------------------------------
class _Builder:
    def __init__(self, shot: Shot, width: int, height: int):
        from orrunrender.scene import Scene

        self.shot = shot
        self.sc = Scene()
        self.notes: list[str] = []
        self.mats: dict[tuple, int] = {}
        self.sets: dict[tuple[int, bool], Any] = {}  # (id(store), tiles) -> BrickSet
        self.width, self.height = int(width), int(height)
        self.lo = np.full(3, np.inf)
        self.hi = np.full(3, -np.inf)

    # materials
    def material(self, name: str, colour=None, roughness=None, **extra) -> int:
        """The Look's physical material ``name`` (scene override, library, else neutral), its base colour (linear)
        and roughness replaced when given. Made once per (name, colour, roughness)."""
        from orrunrender.look import material_from_look

        key = (name, None if colour is None else tuple(np.round(colour, 5)),
               None if roughness is None else round(float(roughness), 5), tuple(sorted(extra.items())))
        if key in self.mats:
            return self.mats[key]
        look = self.shot.look
        m = look.material(name) if look is not None else None
        d = _as_dict(m) if m is not None else {}
        if colour is not None:
            d["base_color"] = tuple(map(float, colour))
        if roughness is not None:
            d["roughness"] = float(roughness)
        mat = material_from_look({**d, **extra, "name": name}, getattr(look, "working_space", "Rec709"))
        self.sc.materials.append(mat)
        self.mats[key] = len(self.sc.materials) - 1
        return self.mats[key]

    def _grow(self, pts) -> None:
        p = np.asarray(pts, np.float64).reshape(-1, 3)
        if len(p):
            self.lo = np.minimum(self.lo, p.min(0))
            self.hi = np.maximum(self.hi, p.max(0))

    def mesh(self, name: str, pts, tris, mat: int) -> None:
        tris = np.asarray(tris, np.int64).reshape(-1, 3)
        if not len(tris):
            return
        pts = np.asarray(pts, np.float64).reshape(-1, 3)
        self.sc.add_mesh(name[:NAME_LIMIT], pts, tris, mat)
        self._grow(pts[np.unique(tris)])

    def field(self, name: str, store, mat: int, matrix=None, tiles: bool = False) -> None:
        key = (id(store), tiles)
        if key not in self.sets:
            self.sets[key] = brickset_from_store(store, tiles=tiles)
        bs = self.sets[key]
        inst = self.sc.add_field(name[:NAME_LIMIT], bs, material=mat, matrix=matrix)
        lv0 = bs.levels[0]
        side = bs.cell * 8
        lo = bs.origin + lv0.coord.min(0) * side
        hi = bs.origin + (lv0.coord.max(0) + 1) * side
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        self._grow(corners @ inst.matrix[:, :3].T + inst.matrix[:, 3])


def _as_dict(m) -> dict:
    from dataclasses import asdict, is_dataclass

    return dict(asdict(m)) if is_dataclass(m) else dict(m)


def _quat_matrix(q) -> np.ndarray:
    x, y, z, w = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


_CUBE_V = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], np.float64)
_CUBE_T = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
                    [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]], np.int64)


def _tank(b: _Builder) -> None:
    """The tank (an open-top box every solver collides with) as thin glass panes, as the viewport outlines it."""
    t = getattr(b.shot.scene, "tank", None)
    if t is None or not b.shot.tank:
        return
    (x0, y0, z0), (x1, y1, z1) = (tuple(map(float, t.lo)), tuple(map(float, t.hi)))
    v = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], np.float64)
    tris = np.array([[0, 4, 6], [0, 6, 2],  # floor (z0)
                     [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3],  # y0 and y1 walls
                     [0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6]], np.int64)  # x0 and x1 walls
    b.mesh("tank", v, tris, b.material(TANK_MATERIAL, thin_walled=True))


def _boxes(b: _Builder) -> None:
    sc, snap = b.shot.scene, b.shot.snap
    bodies = getattr(snap, "bodies", None)
    for i, box in enumerate(getattr(sc, "rigid_boxes", ())):
        if box.name in b.shot.hidden:
            continue
        xf = bodies[i] if bodies is not None and i < len(bodies) else np.array([*box.position, 0, 0, 0, 1.0])
        m = _quat_matrix(xf[3:]) * np.asarray(box.half_extents, float)
        b.mesh(box.name, _CUBE_V @ m.T + np.asarray(xf[:3], float), _CUBE_T, b.material(BOX_MATERIAL))


def _pieces(b: _Builder) -> None:
    sc, snap = b.shot.scene, b.shot.snap
    brk = [x for x in getattr(sc, "breakables", ()) if x.solver == "rigid"]
    if not brk:
        return
    from ..destruction.build import break_up

    bodies = getattr(snap, "bodies", None)
    first = sum(1 for x in sc.rigid_boxes if x.solver == "rigid")
    for br in brk:
        try:
            fr = break_up(br)
        except (ValueError, KeyError) as e:
            b.notes.append(f"{br.name}: pieces not made ({e})")
            continue
        if br.name not in b.shot.hidden:
            mat = b.material(br.material)
            verts, tris, base = [], [], 0
            for p in fr.pieces:
                k = first + p.index
                xf = bodies[k] if bodies is not None and k < len(bodies) else np.array([*p.centre, 0, 0, 0, 1.0])
                v = np.asarray(p.vertices, float) @ _quat_matrix(xf[3:]).T + np.asarray(xf[:3], float)
                verts.append(v)
                tris.append(np.asarray(p.faces, np.int64) + base)
                base += len(v)
            if verts:
                b.mesh(br.name, np.concatenate(verts), np.concatenate(tris), mat)
        first += len(fr.pieces)


def _sheets(b: _Builder) -> None:
    sheets = getattr(b.shot.snap, "sheets", None) or {}
    mats = {s.name: s.material for s in getattr(b.shot.scene, "metal_sheets", ())}
    for name, (pts, tris) in sheets.items():
        if name not in b.shot.hidden:
            b.mesh(name, pts, tris, b.material(mats.get(name, "sheet_steel")))


def _cloth(b: _Builder) -> None:
    cloth = getattr(b.shot.snap, "cloth", None) or {}
    for name, c in cloth.items():
        if name in b.shot.hidden:
            continue
        tris = np.asarray(c["triangles"], np.int64)
        for panel, fabric, ids in c["panels"]:
            ids = np.asarray(ids, np.int64)
            if len(ids):
                b.mesh(f"{name}.{panel}" if panel else name, c["points"], tris[ids], b.material(fabric or "cotton"))
        for j, (fpts, ftris, frgb) in enumerate(c.get("fasteners", ())):  # buttons, zips: their own linear colour
            b.mesh(f"{name}.fastener{j}", fpts, ftris, b.material("plastic", colour=frgb))


def _characters(b: _Builder) -> None:
    """Each character as its posed skin mesh in skin (biophysical subsurface). A character carrying brick stores
    (``entry["bricks"]``: rest stores and the shell that poses them) is drawn from them instead."""
    chars = getattr(b.shot.snap, "characters", None) or {}
    for name, c in chars.items():
        if name in b.shot.hidden:
            continue
        bricks = c.get("bricks")
        if bricks is not None:
            _character_bricks(b, name, bricks)
            continue
        m = c.get("mesh")
        if m and len(m["triangles"]):
            b.mesh(name, m["points"], m["triangles"], b.material(CHARACTER_MATERIAL))
        elif c.get("surfels") is not None:
            b.notes.append(f"{name}: surfels only (splats are import/export only); not rendered")


def _character_bricks(b: _Builder, name: str, bricks: dict) -> None:
    """FR9: rest-pose stores posed by a shell map (``bricks["parts"]``: [(store, rest matrix)], ``bricks["shell"]``:
    an ``orrunrender.shell.ShellMap`` already posed to this frame, ``bricks["skin"]``: SkinParams or None)."""
    from orrunrender.skin import PRESETS

    skin = bricks.get("skin") or next(iter(PRESETS.values()))
    mat = b.sc.add_material(albedo=(0.8, 0.6, 0.5), skin=skin, name=f"{name}.skin")
    for j, (store, m) in enumerate(bricks["parts"]):
        key = (id(store), True)
        if key not in b.sets:
            b.sets[key] = brickset_from_store(store, tiles=True)
        b.sc.add_field(f"{name}.{j}"[:NAME_LIMIT], b.sets[key], material=mat, matrix=m, shell=bricks["shell"])
    b._grow(bricks["shell"].posed_shell())


def is_scan_skin(store) -> bool:
    """A store with fitted skin tiles (``character.scan_skin``)."""
    ch = getattr(store, "tile_channels", None) or {}
    return "skin_epi" in ch and "skin_derm" in ch


def scan_skin_material(sc, name: str = "scan skin") -> int:
    """The material of a scanned skin: the layered skin walk reading the store's skin tiles (melanin, blood,
    thickness), a coat for the oily sheen and the tiles' roughness (the head check's, judged on three scans). The
    walk runs only with a subsurface weight: at 0 the tiles would be skipped for a flat albedo."""
    from orrunrender.principled import Principled
    from orrunrender.skin import SkinParams

    return sc.add_material(albedo=(0.8, 0.6, 0.5), subsurface=1.0, skin=SkinParams(), name=name,
                           bsdf=Principled(roughness=0.45, ior=1.44, coat_weight=0.25, coat_roughness=0.3,
                                           coat_ior=1.44))


def _scan_hair(b: _Builder, st, matrix) -> None:
    """The hair a scan's skin fit found (stubble; brows on a face), grown as strands on the store."""
    from orrunrender.strands import Strands, vellus

    from ..character.scan_skin import hair_plan

    hc = getattr(st, "hair_cov", None)
    info = getattr(st, "scan_info", None) or {}
    if hc is None or not len(hc[0]):
        return
    plan = hair_plan(hc, info.get("eye_c"), brows=bool(info.get("face")))
    key = (id(st), True)
    if key not in b.sets:
        b.sets[key] = brickset_from_store(st, tiles=True)
    parts = []
    for h in plan:
        parts.append(vellus(b.sets[key], 0, seed=h["seed"], matrix=matrix, length=h["length"],
                            radius_root=h["radius_root"], radius_tip=h["radius_tip"], lift_deg=h["lift_deg"],
                            flow=h["flow"], melanin=0.85, redness=0.25, roughness=0.3,
                            points=5 if h["name"] == "stubble" else 7, roots=h["roots"]))
    if parts:
        b.sc.add_strands(Strands.concat(parts))
        b.notes.append(f"scanned skin: {sum(len(p) for p in parts):,} hairs grown where the scan has hair")


def _fields(b: _Builder) -> None:
    from orrunrender.principled import Principled

    for f in b.shot.fields:
        if f.parts is not None:
            mat = b.sc.add_material(albedo=_linear(f.colour), name=f"{f.name}.tiles", bsdf=Principled())
            skin = None
            for j, (st, m) in enumerate(f.parts):
                if is_scan_skin(st):  # a scanned skin (Scan Skin Import): the biophysical skin walk, plus its hair
                    skin = skin if skin is not None else scan_skin_material(b.sc, f"{f.name}.skin")
                    b.field(f"{f.name}.{j}", st, skin, matrix=m, tiles=True)
                    _scan_hair(b, st, m)
                else:
                    b.field(f"{f.name}.{j}", st, mat, matrix=m, tiles=True)
            continue
        mat = b.material(f.material or "clay", colour=None if f.material else _linear(f.colour),
                         roughness=f.roughness)
        b.field(f.name, f.store, mat)


def _geometry(b: _Builder) -> None:
    for m in b.shot.meshes:
        b.mesh(m.name, m.points, m.triangles, b.material(m.material, colour=m.colour))
    if b.shot.strands:
        b.sc.strands.extend(b.shot.strands)


def _linear(srgb) -> tuple:
    return tuple(float(c) ** 2.2 for c in srgb)


def _mpm(b: _Builder) -> None:
    snap = b.shot.snap
    surf = getattr(snap, "mpm_surfaces", None) or {}
    looks = getattr(snap, "mpm", None) or {}
    for name, store in surf.items():
        if name in b.shot.hidden or store is None:
            continue
        rec = looks.get(name)
        rgb, rough = ((0.7, 0.6, 0.45), 0.5) if rec is None or len(rec) < 5 else (tuple(rec[2]), float(rec[4]))
        b.field(name, store, b.material("stone", colour=rgb, roughness=rough))
    grains = getattr(snap, "mpm_grains", None) or {}
    if any(len(g[0]) for n, g in grains.items() if n not in b.shot.hidden):
        b.notes.append("sand grains: drawn as the sand's surface (the grain primitive is the next renderer item)")


def _liquid(b: _Builder) -> None:
    snap, sc = b.shot.snap, b.shot.scene
    pts = getattr(snap, "points", None)
    fluids = getattr(sc, "fluids", ())
    if pts is None or not len(pts) or not fluids or any(f.name in b.shot.hidden for f in fluids):
        return
    total = int(getattr(snap, "points_total", 0) or len(pts))
    if total > len(pts):
        b.notes.append(f"liquid: surface from {len(pts):,} of {total:,} particles (the view's share; "
                       "render headless or raise ORRUNFX_VIEW_POINTS for all)")
    spacing = float(fluids[0].spacing) * (max(total / len(pts), 1.0) ** (1 / 3))
    from ..mpm.surface import points_store

    try:
        store = points_store(np.asarray(pts, np.float32), spacing, name=fluids[0].name)
    except Exception as e:  # noqa: BLE001 - no GPU for the surface: the render goes on without the liquid
        b.notes.append(f"liquid: no surface ({type(e).__name__}: {e})")
        return
    if store is not None:
        b.field(fluids[0].name, store, b.material(WATER))


def volume_grids(vol: dict) -> dict:
    """The solver's gas volume (solvers.gas.GasDomainSolver.volume) as orrunrender.volume grids."""
    from orrunrender.volume import Grid

    out = {}
    for name in ("density", "temperature", "flame"):
        if vol.get(name) is not None:
            blocks = np.asarray(vol[name], np.float32).reshape(-1, 8, 8, 8)
            out[name] = Grid(np.asarray(vol["tiles"], np.int64), blocks, float(vol["voxel_size"]),
                             tuple(vol["translation"]))
    return out


def _gas(b: _Builder) -> None:
    grids = b.shot.gas_grids
    vol = b.shot.gas_volume
    look = "soot"
    if grids is None and vol is not None:
        grids = volume_grids(vol)
        look = str(vol.get("look", look))
    if grids is None and b.shot.gas_vdb:
        from ..gas.vdb import read_vdb

        grids = read_vdb(b.shot.gas_vdb)
    sc = b.shot.scene
    domains = [d for d in getattr(sc, "gas_domains", ()) if d.name not in b.shot.hidden]
    if not grids or not domains:
        if domains and getattr(b.shot.snap, "gas_points", None) is not None and len(b.shot.snap.gas_points):
            b.notes.append("smoke and fire: bake the scene to render them (finals read the baked grids)")
        return
    if "density" not in grids:
        return
    from orrunrender.volume import pyro_volume

    meta = grids["density"].get("metadata", {}) if isinstance(grids["density"], dict) else {}
    ambient = float(meta.get("orrunfx_ambient", vol.get("ambient", domains[0].ambient) if vol else domains[0].ambient))
    look = getattr(domains[0], "look", look) or look
    g = {k: v for k, v in grids.items() if k in ("density", "temperature", "flame")}
    b.sc.add_volume(pyro_volume(g, ambient, look=look))
    for d in domains:
        b._grow([d.lo, d.hi])


def _floor(b: _Builder) -> None:
    look = b.shot.look
    fl = getattr(look, "floor", None) if look is not None else None
    if fl is None or b.shot.ground is None:
        return
    from orrunrender.look import material_from_look

    b.sc.materials.append(material_from_look({**_as_dict(fl), "name": "floor"},
                                             getattr(look, "working_space", "Rec709")))
    c = 0.5 * (b.lo + b.hi) if np.isfinite(b.lo).all() else np.zeros(3)
    z, r = float(b.shot.ground), FLOOR_REACH
    v = np.array([[c[0] - r, c[1] - r, z], [c[0] + r, c[1] - r, z], [c[0] + r, c[1] + r, z], [c[0] - r, c[1] + r, z]])
    b.sc.add_mesh("floor", v, np.array([[0, 1, 2], [0, 2, 3]]), len(b.sc.materials) - 1)


def _look(b: _Builder) -> None:
    from orrunrender.look import apply_look

    look = b.shot.look
    if look is None:
        return
    _, notes = apply_look(b.sc, look, names=[])
    b.notes += [n for n in notes if "exposure" not in n]


def build_scene(shot: Shot, width: int, height: int):
    """The orrunrender Scene of ``shot`` at ``width`` x ``height`` pixels. Returns (scene, notes): notes say what was
    left out or approximated, in words for the artist."""
    b = _Builder(shot, width, height)
    b.sc.materials = []
    for step in (_look, _fields, _geometry, _tank, _boxes, _pieces, _sheets, _cloth, _characters, _mpm, _liquid, _gas):
        step(b)
    _floor(b)
    if not b.sc.materials:
        b.sc.add_material()
    cam = shot.camera
    if cam is None:
        lo, hi = (b.lo, b.hi) if np.isfinite(b.lo).all() else (np.full(3, -1.0), np.full(3, 1.0))
        cam = frame_camera(lo, hi, width / max(height, 1))
    b.sc.camera = render_camera(cam, width, height)
    b.sc.unit_scale = 1.0
    return b.sc, b.notes


def has_content(scene) -> bool:
    return bool(scene.fields or scene.meshes or scene.volumes or scene.strands)


# -- rendering ------------------------------------------------------------------------------------------------------
@dataclass
class Settings:
    """Render settings (``scene.render``, format 12): resolution, samples, denoise, colour mode, bounces, seed."""

    width: int = 1920
    height: int = 1080
    spp: int = 256
    denoise: bool = True
    spectral: bool = False  # hero-wavelength spectral (the skin reference) instead of RGB
    max_bounces: int = 8
    seed: int = 0

    @staticmethod
    def of(d) -> Settings:
        if isinstance(d, Settings):
            return d
        d = dict(d or {})
        known = {k: d[k] for k in Settings.__dataclass_fields__ if k in d}
        return Settings(**known)


def render_scene(scene, settings: Settings, exr: str | Path | None = None, png: str | Path | None = None,
                 exposure: float = 0.0, view: str = "agx", device=None, progress=None, cancelled=None) -> dict:
    """Render ``scene`` in film mode, once: the multilayer EXR (Blender pass names: Combined, light passes and light
    groups, Depth, Normal, Albedo, Cryptomatte) to ``exr`` and the display picture (AgX and the Look's exposure) to
    ``png``. With ``settings.denoise`` and Open Image Denoise installed, Combined and the picture are denoised (as
    Blender's) and the EXR keeps the raw one as "Noisy Image". ``progress(done, spp)`` is called between chunks;
    ``cancelled()`` True stops the render (raises ``Cancelled``). Returns {exr, png, seconds, spp, denoised, notes}."""
    import time

    from orrunrender.slang import FilmRenderer

    notes: list[str] = []
    t0 = time.perf_counter()
    scene.max_bounces = int(settings.max_bounces)
    spectral = bool(settings.spectral)
    layers_wanted = exr is not None and not spectral
    if exr is not None and spectral:
        notes.append("spectral: the EXR holds the Combined image only (passes are RGB)")
    r = FilmRenderer(scene, "vulkan", device=device, passes=layers_wanted,
                     spectral=spectral)
    out: dict = {"spp": int(settings.spp)}
    try:
        spp, done = int(settings.spp), 0
        while done < spp:
            if cancelled is not None and cancelled():
                raise Cancelled(f"stopped after {done} of {spp} samples")
            n = min(8, spp - done)
            r.render(n, seed=int(settings.seed), _image=False)
            done += n
            if progress is not None:
                progress(done, spp)
        raw = r.image("srgb").astype(np.float64)
        img, denoised = raw, False
        if settings.denoise:
            try:
                img = r.denoised("srgb", quality="high").astype(np.float64)
                denoised = True
            except Exception as e:  # noqa: BLE001 - no denoiser installed: the raw render
                notes.append(f"not denoised: {e}")
        if exr is not None:
            from orrunrender.aov import Layers, write_blender_exr

            if layers_wanted:
                from orrunrender.slang.aov import layers_of

                layers = layers_of(r, spp, int(settings.seed), combined=img)
            else:
                layers = Layers(r.width, r.height, "srgb")
                layers.passes["Combined"] = (np.concatenate([img, np.ones_like(img[..., :1])], -1)
                                             .astype(np.float32), "RGBA")
            if denoised:
                layers.passes["Noisy Image"] = (raw.astype(np.float32), "RGB")
            Path(exr).parent.mkdir(parents=True, exist_ok=True)
            write_blender_exr(str(exr), layers)
            out["exr"] = str(exr)
        if png is not None:
            _write_png(png, img, exposure, view)
            out["png"] = str(png)
        out["image"] = img
    finally:
        r.close()
    out.update(seconds=round(time.perf_counter() - t0, 2), denoised=denoised, notes=notes)
    return out


class Cancelled(RuntimeError):
    pass


def _write_png(path, img, exposure: float, view: str) -> None:
    from orrunrender.display import to_display8
    from orrunrender.metrics import write_png  # no Pillow: the installed app doesn't ship it

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    img8 = np.ascontiguousarray(to_display8(np.asarray(img, np.float64), view, float(exposure))[..., :3])
    write_png(str(path), img8)


def output_paths(pattern: str, frame: int, many: bool = False, base=None) -> tuple[str | None, str]:
    """(exr or None, png) for one frame of the render output ``pattern``: ``#`` is the frame number (``many``:
    a pattern without ``#`` gets ``_####``, so frames never overwrite each other); a relative pattern is inside
    ``base`` (the renders folder; default the home folder, as the app's while its preference is empty)."""
    p = Path(frame_path(pattern, frame) if "#" in pattern or many else pattern).expanduser()
    if not p.is_absolute():
        p = Path(base if base else Path.home()) / p
    if p.suffix.lower() == ".exr":
        return str(p), str(p.with_suffix(".png"))
    return None, str(p)


def frame_path(pattern: str, frame: int) -> str:
    """``renders/shot_####.exr`` -> ``renders/shot_0012.exr`` (Blender's # padding; no # adds _####)."""
    p = str(pattern)
    if "#" not in p:
        stem, dot, ext = p.rpartition(".")
        p = f"{stem}_####.{ext}" if dot else f"{p}_####"
    n = p.count("#")
    i = p.index("#")
    return p[:i] + f"{frame:0{n}d}" + p[i + n:]


def with_settings(shot: Shot, **kw) -> Shot:
    return replace(shot, **kw)


# -- hair -----------------------------------------------------------------------------------------------------------
def strands_from_segments(segs, width: float = 7.0e-5, name: str = "hair"):
    """Fibres drawn as line segments (pairs of points, the viewport's hair) back as curves: consecutive segments
    that share an end are one fibre. ``width``: fibre diameter (m)."""
    from orrunrender.strands import Strands

    p = np.asarray(segs, np.float64).reshape(-1, 2, 3)
    if not len(p):
        return None
    joined = np.r_[False, np.all(np.abs(p[1:, 0] - p[:-1, 1]) < 1e-9, axis=1)]
    starts = np.flatnonzero(~joined)
    ends = np.r_[starts[1:], len(p)]
    pts, counts = [], []
    for a, e in zip(starts, ends, strict=True):
        pts.append(np.concatenate([p[a:e, 0], p[e - 1:e, 1]]))
        counts.append(e - a + 1)
    pts = np.concatenate(pts)
    return Strands(pts, np.asarray(counts), np.full(len(pts), float(width)), basis="linear", name=name)


# -- headless: the engine's own state ---------------------------------------------------------------------------------
def shot_from_engine(engine, camera: ShotCamera | None = None, look=None, field_cells: int = 256) -> Shot:
    """What the engine holds now (built and stepped, or the start state), as a Shot: every particle of the fluid,
    the gas solver's full grids, the display node's field (its full bake) or mesh. ``look``: the studio look by
    default (the app's Lit and Rendered light the scene with it)."""
    from ..core.snapshot import snapshot
    from ..look import studio_look

    sim = engine.sim
    snap = snapshot(engine, full=True)
    shot = Shot(scene=engine.scene, snap=snap, look=look if look is not None else studio_look(), camera=camera,
                frame=int(getattr(sim, "frame", 0) or 0))
    gas = sim.solvers.get("gas") if sim is not None else None
    if gas is not None and getattr(gas, "gas", None) is not None:
        shot.gas_volume = gas.volume()
    try:
        disp = engine.node_status(shot.frame).get("display")
    except Exception:  # noqa: BLE001 - no graph: nothing displayed
        disp = None
    if disp:
        f = None
        try:
            f = engine.field(disp, frame=shot.frame)
        except Exception:  # noqa: BLE001 - not a field node
            f = None
        if f is not None:
            from ..core.field_nodes import view_bricks
            from ..core.import_nodes import store_instances, textured_parts

            parts = textured_parts(f)  # imports and painted fields: their own tiles, as the app's Render Image
            if parts is not None:  # an assembly (a multi-mesh glTF) has no bricks of its own: draw its parts
                parts = [x for st, m in parts for x in store_instances(st, m)]
                shot.fields.append(FieldItem(disp, parts=parts))
            else:
                shot.fields.append(FieldItem(disp, store=view_bricks(f, field_cells, True)))
        else:
            try:
                geo = engine.geometry(disp, frame=shot.frame)
                tris, _ = geo.triangles()
                if len(tris):
                    shot.meshes.append(MeshItem(disp, np.asarray(geo.P, float), tris, material="plastic"))
            except Exception:  # noqa: BLE001 - nothing to draw
                pass
    return shot


# -- the render worker process ----------------------------------------------------------------------------------------
def write_job(path, scene, settings: Settings, exr=None, png=None, exposure: float = 0.0, view: str = "agx") -> Path:
    """A render job for :func:`worker_main` (the app's ``--render`` process): the scene and where it goes."""
    import pickle

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump({"scene": scene, "settings": settings, "exr": None if exr is None else str(exr),
                     "png": None if png is None else str(png), "exposure": float(exposure), "view": view}, fh,
                    protocol=pickle.HIGHEST_PROTOCOL)
    return path


def worker_main(argv: list[str]) -> int:
    """Render the job files named in ``argv`` one after another, on this process's own GPU device (SlangPy holds
    Python's lock while it waits on the GPU, so the app renders in a child process). Prints ``RENDER_PROGRESS
    <job> <done> <spp>`` and ``RENDER_DONE <json>`` (or ``RENDER_FAILED <json>``) per job."""
    import json
    import pickle
    import sys

    if not argv:
        print("usage: --render <job.pkl> [...]", file=sys.stderr)
        return 2
    failed = 0
    for i, path in enumerate(argv):
        try:
            with open(path, "rb") as fh:
                job = pickle.load(fh)  # noqa: S301 - our own job file, written by write_job in the parent
            res = render_scene(job["scene"], Settings.of(job["settings"]), job["exr"], job["png"], job["exposure"],
                               job["view"], progress=lambda d, n, i=i: print(f"RENDER_PROGRESS {i} {d} {n}",
                                                                              flush=True))
            res.pop("image", None)
            print("RENDER_DONE " + json.dumps({"job": i, **res}), flush=True)
        except Exception as e:  # noqa: BLE001 - reported to the app; the next job still runs
            failed += 1
            print("RENDER_FAILED " + json.dumps({"job": i, "error": f"{type(e).__name__}: {e}"}), flush=True)
    return 1 if failed else 0

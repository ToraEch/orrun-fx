# SPDX-License-Identifier: GPL-3.0-or-later
"""OpenVDB file writer in plain Python and numpy (no OpenVDB library needed).

Writes float and vec3 grids as standard ``Tree_*_5_4_3`` trees (file format 224, read by OpenVDB 7 and
later: Blender, Houdini, Cycles, Arnold, RenderMan, Karma, EmberGen...). Our sparse grid's 8^3 tiles are
OpenVDB leaf nodes already, so a grid is written tile by tile: no dense copy, no conversion.

Values use OpenVDB's active-mask compression: a voxel is active when its value is not zero (fog
volumes: zero is empty air), and only active values are stored. Several grids (density, temperature,
flame, velocity) go into one file per frame, which Blender loads as one volume object.

The layout follows OpenVDB's documented stream format (``Archive::write``): header, file metadata,
then per grid a descriptor, its offsets, compression flags, metadata, transform, tree topology (root ->
32^3 internal -> 16^3 internal -> 8^3 leaves) and the leaf value buffers.
"""

from __future__ import annotations

import hashlib
import io
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FILE_VERSION = 224
LIBRARY_VERSION = (10, 0)
MAGIC = 0x56444220
COMPRESS_ACTIVE_MASK = 0x2
NO_MASK_OR_INACTIVE_VALS = 0


@dataclass
class VdbGrid:
    """One grid: ``tiles`` (n, 3) leaf coordinates in leaves (voxel = tile * 8 + local), ``blocks`` (n, 8, 8, 8)
    floats or (n, 8, 8, 8, 3) vectors indexed [x, y, z]. Voxel (i, j, k) has its centre at
    ``translation + (i, j, k) * voxel_size``."""

    name: str
    tiles: np.ndarray
    blocks: np.ndarray
    voxel_size: float
    translation: tuple = (0.0, 0.0, 0.0)
    grid_class: str = "fog volume"
    threshold: float = 0.0  # values with |v| <= threshold become empty air
    metadata: dict = field(default_factory=dict)

    @property
    def is_vector(self) -> bool:
        return self.blocks.ndim == 5


def _string(b: io.BytesIO, s: str) -> None:
    data = s.encode("utf-8")
    b.write(struct.pack("<I", len(data)))
    b.write(data)


def _meta(b: io.BytesIO, items: dict) -> None:
    """MetaMap: count, then name, type name, byte size and value per entry."""
    b.write(struct.pack("<I", len(items)))
    for name, value in items.items():
        _string(b, name)
        if isinstance(value, str):
            kind, raw = "string", value.encode("utf-8")
        elif isinstance(value, bool):
            kind, raw = "bool", struct.pack("<?", value)
        elif isinstance(value, int):
            kind, raw = "int64", struct.pack("<q", value)
        elif isinstance(value, float):
            kind, raw = "double", struct.pack("<d", value)
        elif isinstance(value, tuple) and len(value) == 3 and all(isinstance(x, int) for x in value):
            kind, raw = "vec3i", struct.pack("<3i", *value)
        elif isinstance(value, tuple) and len(value) == 3:
            kind, raw = "vec3d", struct.pack("<3d", *value)
        else:
            raise TypeError(f"metadata {name!r}: unsupported value {value!r}")
        _string(b, kind)
        b.write(struct.pack("<I", len(raw)))
        b.write(raw)


def _mask_bytes(bits: np.ndarray) -> bytes:
    """A NodeMask as stored: bit n in 64-bit word n // 64, least significant bit first, little-endian."""
    return np.packbits(bits.astype(np.uint8).reshape(-1), bitorder="little").tobytes()


class _Node:
    __slots__ = ("origin", "children", "leaf")

    def __init__(self, origin):
        self.origin = origin
        self.children: dict[int, _Node] = {}
        self.leaf = None  # (mask bits (512,), active values array)


def _offset(local: np.ndarray, child_total: int, log2dim: int) -> int:
    """InternalNode::coordToOffset for a coordinate relative to the node origin."""
    dim = 1 << log2dim
    x, y, z = ((local & ((dim << child_total) - 1)) >> child_total).tolist()
    return (x << (2 * log2dim)) + (y << log2dim) + z


def _tree(grid: VdbGrid) -> dict[tuple, _Node]:
    """Root children (32^3-tile internal nodes) keyed by origin, holding 16^3 nodes holding leaves."""
    blocks = np.asarray(grid.blocks, dtype=np.float32)
    tiles = np.asarray(grid.tiles, dtype=np.int64).reshape(-1, 3)
    mag = np.linalg.norm(blocks, axis=-1) if grid.is_vector else np.abs(blocks)
    active = mag > grid.threshold
    keep = active.reshape(len(tiles), -1).any(axis=1)
    roots: dict[tuple, _Node] = {}
    for t, block, act in zip(tiles[keep], blocks[keep], active[keep], strict=True):
        origin = t * 8
        r = tuple((origin & ~4095).tolist())
        node5 = roots.setdefault(r, _Node(np.array(r)))
        o5 = _offset(origin - node5.origin, 7, 5)
        node4 = node5.children.get(o5)
        if node4 is None:
            node4 = node5.children[o5] = _Node(origin & ~127)
        o4 = _offset(origin - node4.origin, 3, 4)
        leaf = node4.children[o4] = _Node(origin)
        flat_act = act.reshape(-1)  # [x, y, z] C order = VDB leaf offset order
        values = block.reshape(512, -1)[flat_act] if grid.is_vector else block.reshape(-1)[flat_act]
        leaf.leaf = (flat_act, np.ascontiguousarray(values, dtype="<f4"))
    return roots


def _internal_topology(b: io.BytesIO, node: _Node, log2dim: int) -> None:
    n = 1 << (3 * log2dim)
    child = np.zeros(n, dtype=bool)
    child[list(node.children)] = True
    b.write(_mask_bytes(child))  # child mask
    b.write(_mask_bytes(np.zeros(n, dtype=bool)))  # value mask: no active tiles
    b.write(struct.pack("<b", NO_MASK_OR_INACTIVE_VALS))  # every tile value is the background
    for off in sorted(node.children):
        c = node.children[off]
        if c.leaf is not None:
            b.write(_mask_bytes(c.leaf[0]))  # leaf topology = its value mask
        else:
            _internal_topology(b, c, 4)


def _leaves(node: _Node):
    for off in sorted(node.children):
        c = node.children[off]
        if c.leaf is not None:
            yield c
        else:
            yield from _leaves(c)


def _grid_bytes(b: io.BytesIO, grid: VdbGrid) -> None:
    """Everything after the grid descriptor: compression, metadata, transform, topology, buffers.

    Returns nothing; writes at the stream's position, which ``write_vdb`` tracks for the offsets."""
    roots = _tree(grid)
    b.write(struct.pack("<I", COMPRESS_ACTIVE_MASK))
    lo, hi, count = _bounds(roots)
    meta = {"class": grid.grid_class, "name": grid.name, "file_bbox_min": lo, "file_bbox_max": hi,
            "file_voxel_count": count, "is_local_space": False, "is_saved_as_half_float": False}
    if grid.is_vector:
        meta["vector_type"] = "invariant"
    meta.update(grid.metadata)
    _meta(b, meta)
    # transform: a uniform scale plus translation (voxel centres at integer index coordinates)
    _string(b, "UniformScaleTranslateMap")
    b.write(struct.pack("<3d", *grid.translation))
    v = float(grid.voxel_size)
    # ScaleTranslateMap stores translation, scale, voxel size, 1/scale, 1/scale^2, 1/(2 scale)
    for x in (v, v, 1.0 / v, 1.0 / (v * v), 0.5 / v):
        b.write(struct.pack("<3d", x, x, x))
    # topology
    b.write(struct.pack("<i", 1))  # buffer count
    b.write(struct.pack("<3f", 0.0, 0.0, 0.0) if grid.is_vector else struct.pack("<f", 0.0))  # background
    order = sorted(roots)  # std::map<Coord> order: x, then y, then z
    b.write(struct.pack("<II", 0, len(order)))  # root tiles, root children
    for key in order:
        b.write(struct.pack("<3i", *key))
        _internal_topology(b, roots[key], 5)
    return roots, order


def _bounds(roots) -> tuple[tuple, tuple, int]:
    mins, maxs, count = [], [], 0
    for node5 in roots.values():
        for leaf in _leaves(node5):
            act = leaf.leaf[0].reshape(8, 8, 8)
            ijk = np.argwhere(act) + leaf.origin
            mins.append(ijk.min(0))
            maxs.append(ijk.max(0))
            count += int(act.sum())
    if not mins:
        return (0, 0, 0), (0, 0, 0), 0
    return tuple(int(v) for v in np.min(mins, 0)), tuple(int(v) for v in np.max(maxs, 0)), count


def vdb_bytes(grids: list[VdbGrid], creator: str = "Orrun FX") -> bytes:
    """The bytes of a .vdb file holding ``grids``."""
    names = [g.name for g in grids]
    if len(set(names)) != len(names):
        raise ValueError("grid names must be unique in one file")
    b = io.BytesIO()
    b.write(struct.pack("<q", MAGIC))
    b.write(struct.pack("<III", FILE_VERSION, *LIBRARY_VERSION))
    b.write(struct.pack("<b", 1))  # has grid offsets
    uuid = b"\x00" * 36  # filled once the content hash is known (repeatable files)
    uuid_pos = b.tell()
    b.write(uuid)
    _meta(b, {"creator": creator})
    b.write(struct.pack("<i", len(grids)))
    for grid in grids:
        _string(b, grid.name)
        _string(b, "Tree_vec3s_5_4_3" if grid.is_vector else "Tree_float_5_4_3")
        _string(b, "")  # instance parent
        offsets_pos = b.tell()
        b.write(struct.pack("<3q", 0, 0, 0))
        grid_pos = b.tell()
        roots, order = _grid_bytes(b, grid)
        block_pos = b.tell()
        for key in order:
            for leaf in _leaves(roots[key]):
                bits, values = leaf.leaf
                b.write(_mask_bytes(bits))
                b.write(struct.pack("<b", NO_MASK_OR_INACTIVE_VALS))
                b.write(values.tobytes())
        end_pos = b.tell()
        b.seek(offsets_pos)
        b.write(struct.pack("<3q", grid_pos, block_pos, end_pos))
        b.seek(end_pos)
    data = bytearray(b.getvalue())
    h = hashlib.sha256(bytes(data)).hexdigest()
    tag = f"{h[0:8]}-{h[8:12]}-4{h[13:16]}-a{h[17:20]}-{h[20:32]}".encode("ascii")
    data[uuid_pos:uuid_pos + 36] = tag
    return bytes(data)


def write_vdb(path: str | Path, grids: list[VdbGrid], creator: str = "Orrun FX") -> Path:
    """Write ``grids`` to ``path`` (atomically: a reader never sees half a file)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".part")
    tmp.write_bytes(vdb_bytes(grids, creator))
    tmp.replace(p)
    return p


def grids_from_tilegrid(grid, channels: dict[str, str], translation_offset: float = 0.5,
                        threshold: float = 1.0e-6) -> list[VdbGrid]:
    """VdbGrids from a ``TileGrid``: ``channels`` maps field name -> grid name in the file. The special
    field name ``"velocity"`` writes the staggered u, v, w as one cell-centred vec3 grid."""
    tiles = grid.active_tiles()
    trans = tuple(float(v) for v in grid.origin + translation_offset * grid.dx)
    out = []
    for field_name, grid_name in channels.items():
        if field_name == "velocity":
            blocks = np.stack([_centred(grid, c, a) for a, c in enumerate(("u", "v", "w"))], -1)
            out.append(VdbGrid(grid_name, tiles, blocks, grid.dx, trans, grid_class="unknown", threshold=threshold))
        else:
            blocks = grid.tile_values(field_name)
            out.append(VdbGrid(grid_name, tiles, blocks, grid.dx, trans, threshold=threshold))
    return out


def _centred(grid, name: str, axis: int) -> np.ndarray:
    """A staggered velocity component averaged to voxel centres, as (n, 8, 8, 8) tile blocks."""
    import warp as wp

    from .ops import k_centre_component

    out = grid.add_field("_export")
    wp.launch(k_centre_component, grid.threads, [grid.view, grid[name], axis, out], device=grid.device)
    return grid.tile_values("_export")


class _Reader:
    def __init__(self, data: bytes):
        self.d = data
        self.p = 0

    def take(self, fmt: str):
        size = struct.calcsize(fmt)
        out = struct.unpack_from(fmt, self.d, self.p)
        self.p += size
        return out

    def string(self) -> str:
        (n,) = self.take("<I")
        s = self.d[self.p:self.p + n].decode("utf-8")
        self.p += n
        return s

    def raw(self, n: int) -> bytes:
        s = self.d[self.p:self.p + n]
        self.p += n
        return s

    def meta(self) -> dict:
        (count,) = self.take("<I")
        out = {}
        for _ in range(count):
            name, kind = self.string(), self.string()
            (size,) = self.take("<I")
            raw = self.raw(size)
            fmt = {"string": None, "bool": "<?", "int64": "<q", "int32": "<i", "double": "<d", "float": "<f",
                   "vec3i": "<3i", "vec3d": "<3d", "vec3s": "<3f"}.get(kind, "raw")
            if fmt is None:
                out[name] = raw.decode("utf-8")
            elif fmt == "raw":
                out[name] = raw
            else:
                v = struct.unpack(fmt, raw)
                out[name] = v[0] if len(v) == 1 else v
        return out


def read_vdb(path: str | Path) -> dict[str, dict]:
    """Read a .vdb written by ``write_vdb`` (active-mask compression, float or vec3 trees) back into
    ``{name: {"tiles": (n, 3), "blocks": (n, 8, 8, 8[, 3]), "voxel_size", "translation", "metadata"}}``.

    For loading our own caches (viewport playback, tests). Files from other tools may use zip or blosc
    compression, half floats or tile values, which this reader refuses rather than misreads."""
    r = _Reader(Path(path).read_bytes())
    (magic,) = r.take("<q")
    if magic != MAGIC:
        raise ValueError("not an OpenVDB file")
    version, _maj, _min = r.take("<III")
    if version < 222:
        raise ValueError(f"OpenVDB file format {version} is too old for this reader")
    r.take("<b")
    r.raw(36)
    r.meta()
    (count,) = r.take("<i")
    out = {}
    for _ in range(count):
        name, kind, _parent = r.string(), r.string(), r.string()
        if kind not in ("Tree_float_5_4_3", "Tree_vec3s_5_4_3"):
            raise ValueError(f"grid {name!r}: type {kind} is not supported by this reader")
        vec = kind == "Tree_vec3s_5_4_3"
        width = 3 if vec else 1
        _gpos, _bpos, end = r.take("<3q")
        (compression,) = r.take("<I")
        if compression & ~COMPRESS_ACTIVE_MASK:
            raise ValueError(f"grid {name!r}: compressed with zip/blosc, which this reader does not read")
        masked = bool(compression & COMPRESS_ACTIVE_MASK)
        meta = r.meta()
        if r.string() not in ("UniformScaleTranslateMap", "ScaleTranslateMap"):
            raise ValueError(f"grid {name!r}: only scale + translate transforms are supported")
        trans = r.take("<3d")
        scale = r.take("<3d")
        r.take("<12d")
        r.take("<i")
        r.take("<3f" if vec else "<f")
        tiles, children = r.take("<II")
        if tiles:
            raise ValueError(f"grid {name!r}: root tiles are not supported")
        leaves = []  # (origin, value mask bits)

        def values_block(n_values, n_on):
            if masked:
                (meta_byte,) = r.take("<b")
                if meta_byte != NO_MASK_OR_INACTIVE_VALS:
                    raise ValueError(f"grid {name!r}: inactive values other than the background")
                n = n_on
            else:
                n = n_values
            return np.frombuffer(r.raw(4 * width * n), dtype="<f4")

        def bits(n):
            return np.unpackbits(np.frombuffer(r.raw(n // 8), np.uint8), bitorder="little").astype(bool)

        def internal(origin, log2dim, child_total):
            n = 1 << (3 * log2dim)
            child = bits(n)
            value = bits(n)
            if value.any():
                raise ValueError(f"grid {name!r}: active tiles are not supported")
            values_block(n, 0)
            dim = 1 << log2dim
            for off in np.flatnonzero(child):
                x, y, z = off >> (2 * log2dim), (off >> log2dim) & (dim - 1), off & (dim - 1)
                o = origin + (np.array([x, y, z]) << child_total)
                if log2dim == 4:
                    leaves.append((o, bits(512)))
                else:
                    internal(o, 4, 3)

        for _ in range(children):
            o = np.array(r.take("<3i"))
            internal(o, 5, 7)
        blocks = np.zeros((len(leaves), 8, 8, 8) + ((3,) if vec else ()), np.float32)
        for i, (_o, _m) in enumerate(leaves):
            mask = bits(512)
            vals = values_block(512, int(mask.sum()))
            flat = blocks[i].reshape(512, -1)
            if masked:
                flat[mask] = vals.reshape(-1, width)
            else:
                flat[:] = vals.reshape(512, width)
        r.p = end
        out[name] = {"tiles": np.array([o // 8 for o, _ in leaves], dtype=np.int64).reshape(-1, 3), "blocks": blocks,
                     "voxel_size": scale[0], "translation": trans, "metadata": meta}
    return out

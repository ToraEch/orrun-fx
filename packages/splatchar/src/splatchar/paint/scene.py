# SPDX-License-Identifier: GPL-3.0-or-later
"""The paint scene: splats in their rest pose, their base material, bakes and the layer stack.

The project file (``.splatpaint.npz``) holds all of it; the layer stack is JSON
with painted arrays stored next to it. Both the Blender add-on and the
``paint_*`` commands read and write it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .colors import acescg_to_srgb, srgb_to_acescg

FORMAT = "splatpaint"
FORMAT_VERSION = 1
SH_C0 = 0.28209479177387814  # degree-0 spherical harmonic constant (3DGS PLY colour)

#: channels every scene has, and their widths
CORE_CHANNELS = {"albedo": 3, "roughness": 1, "specular": 1, "normal": 3}
DEFAULTS = {"albedo": (0.5, 0.5, 0.5), "roughness": 0.5, "specular": 0.5}


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    """(N, 4) wxyz -> (N, 3, 3), columns are the local x, y, z axes."""
    q = np.asarray(q, np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    w, x, y, z = q.T
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
            np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
            np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


def channel_width(name: str, values: np.ndarray | None = None) -> int:
    if name in CORE_CHANNELS:
        return CORE_CHANNELS[name]
    return 1 if values is None or np.ndim(values) == 1 else int(np.shape(values)[1])


@dataclass
class PaintScene:
    """Splats to paint. Everything is in the rest pose, world space, metres."""

    positions: np.ndarray  # (N, 3)
    rotations: np.ndarray  # (N, 4) wxyz; the local z axis is the surface normal for surfels
    scales: np.ndarray  # (N, 3) standard deviations
    opacity: np.ndarray  # (N,)
    base: dict[str, np.ndarray] = field(default_factory=dict)  # channel -> (N,) or (N, 3)
    bakes: dict[str, np.ndarray] = field(default_factory=dict)  # curvature, ao, ...
    layers: list = field(default_factory=list)  # list[layers.Layer]
    meta: dict = field(default_factory=dict)  # source, binding, name, ...
    # optional posed placement (same splats, moved by a pose): brushes, visibility and the
    # display use it; masks and procedurals stay on the rest pose, so paint follows the skin
    posed_positions: np.ndarray | None = None  # (N, 3)
    posed_rotations: np.ndarray | None = None  # (N, 4) wxyz
    # optional UDIM uv of each sample (texels have their own; surfels get the mesh's through a
    # PaintLink), so maps painted in UV space (the "udim" source and mask) reach every sample
    uv: np.ndarray | None = None  # (N, 2)

    def __post_init__(self):
        self.positions = np.asarray(self.positions, np.float64)
        self.rotations = np.asarray(self.rotations, np.float64)
        self.scales = np.asarray(self.scales, np.float64)
        self.opacity = np.asarray(self.opacity, np.float64)
        n = len(self.positions)
        for name, default in DEFAULTS.items():
            if name not in self.base or self.base[name] is None:
                d = np.asarray(default, np.float64)
                self.base[name] = np.tile(d, (n, 1)) if d.ndim else np.full(n, float(d))
        if self.base.get("normal") is None:
            self.base["normal"] = self.normals.copy()
        self.base = {k: np.asarray(v, np.float64) for k, v in self.base.items()}

    def __len__(self) -> int:
        return len(self.positions)

    # ------------------------------------------------------------ geometry
    @property
    def frames(self) -> np.ndarray:
        return quat_to_matrix(self.rotations)

    @property
    def normals(self) -> np.ndarray:
        """Geometric normal: the axis of the smallest scale (z for surfels)."""
        R = self.frames
        axis = np.argmin(self.scales, axis=1)
        return R[np.arange(len(R)), :, axis]

    # ------------------------------------------------------------ posed placement
    @property
    def is_posed(self) -> bool:
        return self.posed_positions is not None

    def set_pose(self, positions: np.ndarray | None, rotations: np.ndarray | None = None, pose: dict | None = None):
        """Show and paint the splats at a posed placement (None = back to rest)."""
        if positions is None:
            self.posed_positions = self.posed_rotations = None
            self.meta.pop("pose", None)
            return
        self.posed_positions = np.asarray(positions, np.float64)
        self.posed_rotations = self.rotations.copy() if rotations is None else np.asarray(rotations, np.float64)
        if pose is not None:
            self.meta["pose"] = pose

    @property
    def draw_positions(self) -> np.ndarray:
        return self.positions if self.posed_positions is None else self.posed_positions

    @property
    def draw_rotations(self) -> np.ndarray:
        return self.rotations if self.posed_rotations is None else self.posed_rotations

    @property
    def draw_normals(self) -> np.ndarray:
        """Geometric normals where the splats are drawn (posed if a pose is set)."""
        if self.posed_rotations is None:
            return self.normals
        R = quat_to_matrix(self.posed_rotations)
        axis = np.argmin(self.scales, axis=1)
        return R[np.arange(len(R)), :, axis]

    def to_draw(self, vectors: np.ndarray) -> np.ndarray:
        """Rest-space directions (shading normals) carried to the drawn placement."""
        if self.posed_rotations is None:
            return np.asarray(vectors, np.float64)
        R0, R1 = self.frames, quat_to_matrix(self.posed_rotations)
        local = np.einsum("nji,nj->ni", R0, vectors)
        return np.einsum("nij,nj->ni", R1, local)

    @property
    def radius(self) -> np.ndarray:
        """Footprint radius of each splat (mean of its two largest standard deviations)."""
        s = np.sort(self.scales, axis=1)
        return 0.5 * (s[:, 1] + s[:, 2])

    def channel_names(self) -> list[str]:
        names = list(self.base)
        for layer in self.layers:
            for c in layer.channel_names():
                if c not in names:
                    names.append(c)
        return names

    # ------------------------------------------------------------ project file
    def save(self, path: str | Path) -> Path:
        from .layers import layers_to_json

        stack, arrays = layers_to_json(self.layers)
        data = {
            "positions": self.positions.astype(np.float32),
            "rotations": self.rotations.astype(np.float32),
            "scales": self.scales.astype(np.float32),
            "opacity": self.opacity.astype(np.float32),
            "header": np.array(
                json.dumps({"format": FORMAT, "version": FORMAT_VERSION, "meta": self.meta, "stack": stack})
            ),
        }
        data.update({f"base__{k}": v.astype(np.float32) for k, v in self.base.items()})
        data.update({f"bake__{k}": v.astype(np.float32) for k, v in self.bakes.items()})
        data.update({f"layer__{k}": v.astype(np.float32) for k, v in arrays.items()})
        if self.uv is not None:
            data["uv"] = self.uv.astype(np.float32)
        data.update({k: np.asarray(v) for k, v in self._extra_arrays().items() if v is not None})
        if self.posed_positions is not None:
            data["posed__positions"] = self.posed_positions.astype(np.float32)
            data["posed__rotations"] = self.posed_rotations.astype(np.float32)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp.npz")
        np.savez_compressed(tmp, **data)
        tmp.replace(path)
        return path

    @classmethod
    def load(cls, path: str | Path) -> PaintScene:
        from .layers import layers_from_json

        with np.load(path, allow_pickle=False) as z:
            header = json.loads(str(z["header"]))
            if header.get("format") != FORMAT:
                raise ValueError(f"{path} is not a splat paint project")
            grab = {k: np.asarray(z[k], np.float64) for k in z.files if k != "header"}
        pre = lambda p: {k[len(p) :]: v for k, v in grab.items() if k.startswith(p)}  # noqa: E731
        sc = cls(
            grab["positions"],
            grab["rotations"],
            grab["scales"],
            grab["opacity"],
            base=pre("base__"),
            bakes=pre("bake__"),
            meta=header.get("meta", {}),
        )
        sc.layers = layers_from_json(header.get("stack", []), pre("layer__"))
        if "posed__positions" in grab:
            sc.posed_positions, sc.posed_rotations = grab["posed__positions"], grab["posed__rotations"]
        sc.uv = grab.get("uv")
        if sc.meta.get("domain") == "texels" and cls is PaintScene:
            from .texels import TexelScene

            return TexelScene._from_extra(sc, pre("texels__"))
        return sc

    def _extra_arrays(self) -> dict:
        """Arrays a subclass keeps in the project file (TexelScene: the mesh and texel map)."""
        return {}

    @property
    def domain(self) -> str:
        """What the samples are: "surfels" (splats) or "texels" (a mesh's UDIM texels)."""
        return self.meta.get("domain", "surfels")

    # ------------------------------------------------------------ 3DGS PLY
    @classmethod
    def from_ply(cls, path: str | Path) -> PaintScene:
        """Read a standard 3D Gaussian splatting PLY (binary little endian)."""
        names, n, body = _read_ply(path)
        col = {nm: body[nm].astype(np.float64) for nm in names}
        pos = np.stack([col["x"], col["y"], col["z"]], 1)
        if "rot_0" in col:
            rot = np.stack([col[f"rot_{i}"] for i in range(4)], 1)
        else:
            rot = np.tile([1.0, 0, 0, 0], (n, 1))
        if "scale_0" in col:
            scl = np.exp(np.stack([col[f"scale_{i}"] for i in range(3)], 1))
        else:
            scl = np.full((n, 3), 0.005)
        if "scale_2" not in col and "scale_1" in col:  # 2DGS PLYs store two scales
            scl[:, 2] = 0.0
        op = 1.0 / (1.0 + np.exp(-col["opacity"])) if "opacity" in col else np.ones(n)
        if "f_dc_0" in col:
            srgb = np.clip(np.stack([col[f"f_dc_{i}"] for i in range(3)], 1) * SH_C0 + 0.5, 0, 1)
        elif "red" in col:
            srgb = np.stack([col["red"], col["green"], col["blue"]], 1) / 255.0
        else:
            srgb = np.full((n, 3), 0.5)
        base = {"albedo": srgb_to_acescg(srgb)}
        for c in ("roughness", "specular"):
            if c in col:
                base[c] = col[c]
        sc = cls(pos, rot, scl, op, base=base, meta={"source": str(path), "kind": "ply", "name": Path(path).stem})
        from .bake import orient_normals

        hint = np.stack([col["nx"], col["ny"], col["nz"]], 1) if "nx" in col else None
        sc.rotations = orient_normals(sc.positions, sc.rotations, sc.scales, hint=hint)
        sc.base["normal"] = sc.normals.copy()
        if hint is not None:  # our own exports carry the painted shading normal
            ok = np.linalg.norm(hint, axis=1) > 0.5
            sc.base["normal"][ok] = hint[ok] / np.linalg.norm(hint[ok], axis=1, keepdims=True)
        return sc

    def to_ply(self, path: str | Path, channels: dict[str, np.ndarray] | None = None) -> Path:
        """Write a 3DGS PLY: albedo as the degree-0 colour, plus roughness, specular and the
        shading normal (nx, ny, nz) as extra properties most viewers ignore."""
        ch = channels if channels is not None else self.base
        n = len(self)
        srgb = acescg_to_srgb(np.clip(ch["albedo"], 0, None))
        cols = {
            "x": self.positions[:, 0],
            "y": self.positions[:, 1],
            "z": self.positions[:, 2],
            "nx": ch["normal"][:, 0],
            "ny": ch["normal"][:, 1],
            "nz": ch["normal"][:, 2],
        }
        for i in range(3):
            cols[f"f_dc_{i}"] = (srgb[:, i] - 0.5) / SH_C0
        op = np.clip(self.opacity, 1e-6, 1 - 1e-6)
        cols["opacity"] = np.log(op / (1 - op))
        for i in range(3):
            cols[f"scale_{i}"] = np.log(np.maximum(self.scales[:, i], 1e-7))
        for i in range(4):
            cols[f"rot_{i}"] = self.rotations[:, i]
        for c in ("roughness", "specular"):
            if c in ch:
                cols[c] = ch[c]
        arr = np.empty(n, dtype=[(k, "<f4") for k in cols])
        for k, v in cols.items():
            arr[k] = v
        header = f"ply\nformat binary_little_endian 1.0\nelement vertex {n}\n"
        header += "".join(f"property float {k}\n" for k in cols) + "end_header\n"
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            f.write(header.encode("ascii"))
            f.write(arr.tobytes())
        return path


_PLY_TYPES = {
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
    "uchar": "u1",
    "uint8": "u1",
    "char": "i1",
    "int8": "i1",
    "short": "i2",
    "int16": "i2",
    "ushort": "u2",
    "uint16": "u2",
    "int": "i4",
    "int32": "i4",
    "uint": "u4",
    "uint32": "u4",
}


def _read_ply(path):
    with open(path, "rb") as f:
        if f.readline().strip() != b"ply":
            raise ValueError(f"{path} is not a PLY file")
        fmt, n, props, in_vertex = None, 0, [], False
        while True:
            line = f.readline()
            if not line:
                raise ValueError("PLY header has no end_header")
            tok = line.decode("ascii", "replace").split()
            if not tok:
                continue
            if tok[0] == "format":
                fmt = tok[1]
            elif tok[0] == "element":
                in_vertex = tok[1] == "vertex"
                if in_vertex:
                    n = int(tok[2])
                elif n:
                    break  # only the vertex element is read; it must come first
            elif tok[0] == "property" and in_vertex:
                if tok[1] == "list":
                    raise ValueError("PLY vertex lists are not supported")
                props.append((tok[2], _PLY_TYPES[tok[1]]))
            elif tok[0] == "end_header":
                break
        while not line.startswith(b"end_header"):
            line = f.readline()
        if fmt == "ascii":
            body = np.loadtxt(f, max_rows=n, ndmin=2)
            rec = np.empty(n, dtype=[(p, "<f8") for p, _ in props])
            for i, (p, _) in enumerate(props):
                rec[p] = body[:, i]
            return [p for p, _ in props], n, rec
        end = "<" if fmt == "binary_little_endian" else ">"
        dt = np.dtype([(p, end + t) for p, t in props])
        rec = np.frombuffer(f.read(dt.itemsize * n), dtype=dt, count=n)
        return [p for p, _ in props], n, rec

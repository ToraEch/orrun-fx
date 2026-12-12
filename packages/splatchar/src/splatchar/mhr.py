# SPDX-License-Identifier: GPL-3.0-or-later
"""Meta's MHR body (Momentum Human Rig, Apache-2.0) as a splatchar body, in numpy.

MHR ships converted assets per release: ``rig.npz`` (skeleton, parameter
transform, limits) and ``lod<N>.npz`` (rest mesh, identity and expression
blend shapes, skin weights, pose correctives). Download them with the ``mhr``
package (``pip install mhr; mhr-download-assets --lod 1``) or from the MHR
GitHub releases. Nothing here needs PyTorch or PyMomentum: this module
re-implements MHR's forward kinematics and linear blend skinning and is tested
against MHR's own torch model to 1e-5 m (``tests/test_mhr.py``).

Conventions. MHR is centimetres, Y up, the character faces +Z and its left is
+X. A package is metres, Z up, faces -Y, left on +X, feet on Z = 0. The
conversion is a rotation of +90 degrees about X with a 0.01 scale, then a lift
so the lowest rest point sits on the ground. MHR's zero pose already is an
A-pose (upper arms about 45 degrees below horizontal), so it becomes the rest
pose unchanged. Pose correctives (MHR's neural pose-dependent offsets) are not
applied here: the spike binds splats to the linear model.

MHR quaternions are (x, y, z, w); skeleton states are 8 numbers per joint:
translation (3), rotation quaternion xyzw (4), uniform scale (1).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .package import Body, Character
from .skeleton import Skeleton

NUM_IDENTITY = 45
NUM_EXPRESSION = 72
NUM_MODEL_PARAMS = 204  # rigid + pose + scale; identity and expression come after these
PARAMS_PER_JOINT = 7

CM_TO_M = 0.01
# MHR (x, y, z) -> package (x, -z, y): Y up -> Z up, +Z front -> -Y front, left stays +X
AXES = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
CONVERT = CM_TO_M * AXES

RIG_FILE = "rig.npz"
ASSET_HINT = "pip install mhr && mhr-download-assets --lod {lod}  (or set MHR_ASSETS to the folder)"


def lod_file(lod: int) -> str:
    return f"lod{lod}.npz"


def find_assets(folder: str | os.PathLike | None = None, lod: int = 1) -> Path:
    """The folder holding rig.npz and lod<N>.npz: the given one, $MHR_ASSETS, or ./assets."""
    candidates = [Path(folder)] if folder else []
    if os.environ.get("MHR_ASSETS"):
        candidates.append(Path(os.environ["MHR_ASSETS"]))
    candidates += [Path("assets"), Path.home() / ".cache" / "mhr" / "assets"]
    for c in candidates:
        for d in (c, c / "assets"):  # mhr-download-assets --dest X puts the files in X/assets
            if (d / RIG_FILE).is_file() and (d / lod_file(lod)).is_file():
                return d
    raise FileNotFoundError(
        f"MHR assets ({RIG_FILE}, {lod_file(lod)}) not found in {[str(c) for c in candidates]}. "
        + ASSET_HINT.format(lod=lod)
    )


# ---------------------------------------------------------------- quaternion helpers (xyzw)
def _qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x1, y1, z1, w1 = np.moveaxis(a, -1, 0)
    x2, y2, z2, w2 = np.moveaxis(b, -1, 0)
    return np.stack(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        -1,
    )


def _qnorm(q: np.ndarray) -> np.ndarray:
    return q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)


def _qrot(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    q = _qnorm(q)
    a, s = q[..., :3], q[..., 3:]
    c = np.cross(a, v)
    return v + 2 * (s * c + np.cross(a, c))


def _euler_xyz(e: np.ndarray) -> np.ndarray:
    r, p, y = np.moveaxis(e, -1, 0)
    cy, sy, cp, sp, cr, sr = np.cos(y / 2), np.sin(y / 2), np.cos(p / 2), np.sin(p / 2), np.cos(r / 2), np.sin(r / 2)
    return np.stack(
        [
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy,
        ],
        -1,
    )


def _qmat(q: np.ndarray) -> np.ndarray:
    x, y, z, w = np.moveaxis(_qnorm(q), -1, 0)
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
            np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
            np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


def state_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compose skeleton states (..., 8): first a, then b in a's frame (MHR's rule)."""
    ta, qa, sa = a[..., :3], _qnorm(a[..., 3:7]), a[..., 7:]
    tb, qb, sb = b[..., :3], _qnorm(b[..., 3:7]), b[..., 7:]
    return np.concatenate([ta + sa * _qrot(qa, tb), _qmul(qa, qb), sa * sb], -1)


def state_to_matrix(s: np.ndarray) -> np.ndarray:
    """(..., 8) -> (..., 4, 4) column-vector matrices."""
    m = np.zeros(s.shape[:-1] + (4, 4))
    m[..., :3, :3] = _qmat(s[..., 3:7]) * s[..., 7:8, None]
    m[..., :3, 3] = s[..., :3]
    m[..., 3, 3] = 1.0
    return m


# ---------------------------------------------------------------- the model
@dataclass
class MHRModel:
    """MHR rig and one LOD, loaded with numpy. Blend shapes stay in MHR units (cm)."""

    lod: int
    joint_names: list[str]
    parents: np.ndarray  # (J,) -1 for the root
    offsets: np.ndarray  # (J, 3) cm
    prerotations: np.ndarray  # (J, 4) xyzw
    inverse_bind: np.ndarray  # (J, 8)
    parameter_transform: np.ndarray  # (J*7, 321)
    parameter_names: list[str]
    base_shape: np.ndarray  # (V, 3) cm
    identity_shapes: np.ndarray  # (45, V, 3)
    faces: np.ndarray  # (F, 3)
    texcoords: np.ndarray  # (T, 2)
    texcoord_faces: np.ndarray  # (F, 3)
    skin_indices: np.ndarray  # (V, 8)
    skin_weights: np.ndarray  # (V, 8)
    license_text: str = ""

    @classmethod
    def load(cls, folder: str | os.PathLike | None = None, lod: int = 1) -> MHRModel:
        folder = find_assets(folder, lod)
        with np.load(folder / RIG_FILE, allow_pickle=False) as r:
            rig = {k: r[k] for k in r.files if k not in ("posedirs_sparse_mask", "0.sparse_indices", "0.sparse_weight")}
        with np.load(folder / lod_file(lod), allow_pickle=False) as z:
            # read only what we need: the pose correctives are most of the file
            mesh = {
                k: z[k]
                for k in (
                    "base_shape",
                    "shape_vectors",
                    "faces",
                    "texcoords",
                    "texcoord_faces",
                    "skin_indices",
                    "skin_weights",
                )
            }
        lic = folder / "LICENSE.txt"
        return cls(
            lod=lod,
            joint_names=[str(n) for n in rig["joint_names"]],
            parents=rig["joint_parents"].astype(np.int64),
            offsets=rig["joint_offsets"].astype(np.float64),
            prerotations=rig["joint_prerotations"].astype(np.float64),
            inverse_bind=rig["inverse_bind_pose"].astype(np.float64),
            parameter_transform=rig["parameter_transform"].astype(np.float64),
            parameter_names=[str(n) for n in rig["parameter_names"]],
            base_shape=mesh["base_shape"].astype(np.float64),
            identity_shapes=mesh["shape_vectors"][:NUM_IDENTITY].astype(np.float64),
            faces=mesh["faces"].astype(np.int64),
            texcoords=mesh["texcoords"].astype(np.float64),
            texcoord_faces=mesh["texcoord_faces"].astype(np.int64),
            skin_indices=mesh["skin_indices"].astype(np.int64),
            skin_weights=mesh["skin_weights"].astype(np.float64),
            license_text=lic.read_text() if lic.is_file() else "",
        )

    # --- MHR space (cm, Y up)
    def rest_vertices(self, identity: np.ndarray | None = None) -> np.ndarray:
        v = self.base_shape.copy()
        if identity is not None:
            v += np.einsum("nvd,n->vd", self.identity_shapes[: len(identity)], np.asarray(identity, np.float64))
        return v

    def joint_parameters(self, model_params: np.ndarray | None = None) -> np.ndarray:
        """(J, 7) local joint parameters (tx ty tz rx ry rz log2-scale) from the 204 model parameters."""
        full = np.zeros(self.parameter_transform.shape[1])
        if model_params is not None:
            full[: len(model_params)] = model_params
        return (self.parameter_transform @ full).reshape(-1, PARAMS_PER_JOINT)

    def skeleton_state(self, model_params: np.ndarray | None = None) -> np.ndarray:
        """(J, 8) world skeleton state, MHR space."""
        jp = self.joint_parameters(model_params)
        local = np.concatenate(
            [jp[:, :3] + self.offsets, _qmul(self.prerotations, _euler_xyz(jp[:, 3:6])), np.exp2(jp[:, 6:7])], -1
        )
        out = local.copy()
        for j, p in enumerate(self.parents):
            if p >= 0:
                out[j] = state_multiply(out[p], local[j])
        return out

    def skin(self, state: np.ndarray, rest: np.ndarray) -> np.ndarray:
        """Linear blend skinning in MHR space, exactly as MHR does it (no correctives)."""
        js = state_multiply(state, self.inverse_bind)  # (J, 8)
        sel = js[self.skin_indices]  # (V, 8, 8)
        moved = sel[..., :3] + _qrot(sel[..., 3:7], sel[..., 7:] * rest[:, None, :])
        return np.einsum("vk,vkd->vd", self.skin_weights, moved)

    def posed_vertices(self, identity=None, model_params=None) -> np.ndarray:
        return self.skin(self.skeleton_state(model_params), self.rest_vertices(identity))

    # --- package space (m, Z up)
    def ground_lift(self, identity=None) -> float:
        """Metres to lift the converted rest body so its lowest point is on Z = 0."""
        return -float((self.rest_vertices(identity) @ CONVERT.T)[:, 2].min())

    def to_package_points(self, v_mhr: np.ndarray, lift: float) -> np.ndarray:
        return v_mhr @ CONVERT.T + np.array([0.0, 0.0, lift])

    def to_package_matrices(self, m_mhr: np.ndarray, lift: float) -> np.ndarray:
        """World matrices in MHR space -> package space: L C M C^-1 (C = rotation and cm->m, L = lift)."""
        C = np.eye(4)
        C[:3, :3] = CONVERT
        Ci = np.eye(4)
        Ci[:3, :3] = np.linalg.inv(CONVERT)
        L = np.eye(4)
        L[2, 3] = lift
        return L @ C @ m_mhr @ Ci

    def world_matrices(self, model_params=None, lift: float = 0.0) -> np.ndarray:
        """(J, 4, 4) posed joint world matrices in package space."""
        return self.to_package_matrices(state_to_matrix(self.skeleton_state(model_params)), lift)

    def bind_matrices(self, lift: float = 0.0) -> np.ndarray:
        """(J, 4, 4) bind matrices in package space: inverses of MHR's inverse bind pose."""
        ib = state_to_matrix(self.inverse_bind)
        return self.to_package_matrices(np.linalg.inv(ib), lift)

    def skeleton(self, lift: float = 0.0) -> Skeleton:
        return Skeleton(list(self.joint_names), [int(p) for p in self.parents], self.bind_matrices(lift))

    def arm_angle_deg(self, side: str = "l") -> float:
        """Upper arm angle below horizontal in the rest pose (A-pose check; 0 is a T-pose)."""
        s = self.skeleton_state()
        a, b = s[self.joint_names.index(f"{side}_uparm"), :3], s[self.joint_names.index(f"{side}_lowarm"), :3]
        d = b - a
        return float(np.degrees(np.arctan2(-d[1], np.hypot(d[0], d[2]))))

    def character(self, name: str = "MHRBody", identity: np.ndarray | None = None) -> Character:
        """The MHR body as a package character (rest = MHR's zero pose, which is an A-pose)."""
        lift = self.ground_lift(identity)
        pts = self.to_package_points(self.rest_vertices(identity), lift)
        w = self.skin_weights / np.maximum(self.skin_weights.sum(1, keepdims=True), 1e-12)
        body = Body(
            points=pts,
            face_counts=np.full(len(self.faces), 3),
            face_indices=self.faces.ravel(),
            joint_indices=self.skin_indices,
            joint_weights=w,
        )
        height = float(pts[:, 2].max() - pts[:, 2].min())
        return Character(
            name,
            body,
            self.skeleton(lift),
            [],
            body_model="mhr",
            measurements={"height_cm": round(height * 100, 2)},
            source=f"Meta MHR (Apache-2.0), LOD {self.lod}, linear model without pose correctives",
        )

    def vertex_uv(self) -> tuple[np.ndarray, np.ndarray]:
        """(texcoords, texcoord_faces): MHR's own UVs, used only for test patterns, never by splats."""
        return self.texcoords, self.texcoord_faces

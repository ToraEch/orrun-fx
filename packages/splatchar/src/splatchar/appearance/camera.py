# SPDX-License-Identifier: GPL-3.0-or-later
"""Pinhole cameras in the OpenCV convention (x right, y down, z forward), as gsplat uses.

``world_to_camera`` is a 4x4 column-vector matrix (gsplat's ``viewmats``), ``K``
the 3x3 intrinsics in pixels. Cameras are stored in captures.json as
``{"K": [[...]], "world_to_camera": [[...]], "width": W, "height": H}``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Camera:
    K: np.ndarray
    world_to_camera: np.ndarray
    width: int
    height: int
    name: str = ""

    def __post_init__(self):
        self.K = np.asarray(self.K, np.float64)
        self.world_to_camera = np.asarray(self.world_to_camera, np.float64)

    @property
    def center(self) -> np.ndarray:
        R, t = self.world_to_camera[:3, :3], self.world_to_camera[:3, 3]
        return -R.T @ t

    def to_camera(self, p: np.ndarray) -> np.ndarray:
        return np.asarray(p) @ self.world_to_camera[:3, :3].T + self.world_to_camera[:3, 3]

    def project(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World points -> (pixel xy (N, 2), depth (N,))."""
        c = self.to_camera(p)
        z = c[:, 2]
        uv = c[:, :2] / np.where(np.abs(z) < 1e-9, 1e-9, z)[:, None]
        return uv * np.diag(self.K)[:2] + self.K[:2, 2], z

    def to_json(self) -> dict:
        return {
            "name": self.name,
            "K": self.K.tolist(),
            "world_to_camera": self.world_to_camera.tolist(),
            "width": int(self.width),
            "height": int(self.height),
        }

    @classmethod
    def from_json(cls, d: dict) -> Camera:
        return cls(
            np.asarray(d["K"]), np.asarray(d["world_to_camera"]), int(d["width"]), int(d["height"]), d.get("name", "")
        )


def look_at(eye, target, width: int, height: int, fov_deg: float = 30.0, up=(0.0, 0.0, 1.0), name: str = "") -> Camera:
    eye, target, up = (np.asarray(a, np.float64) for a in (eye, target, up))
    f = target - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    if np.linalg.norm(r) < 1e-6:
        r = np.cross(f, [0.0, 1.0, 0.0])
    r /= np.linalg.norm(r)
    d = np.cross(f, r)  # image down
    R = np.stack([r, d, f])  # rows: camera axes in world
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = -R @ eye
    fy = 0.5 * height / np.tan(np.radians(fov_deg) / 2)
    K = np.array([[fy, 0, width / 2], [0, fy, height / 2], [0, 0, 1.0]])
    return Camera(K, M, width, height, name)


def frame_points(
    points: np.ndarray,
    azimuth_deg: float,
    elevation_deg: float = 5.0,
    width: int = 256,
    height: int = 256,
    fov_deg: float = 30.0,
    margin: float = 1.15,
    name: str = "",
) -> Camera:
    """A camera orbiting the points' bounding sphere. Azimuth 0 looks at the character's
    front (from -Y), 90 at its left side (from +X)."""
    lo, hi = points.min(0), points.max(0)
    c = (lo + hi) / 2
    radius = np.linalg.norm(hi - lo) / 2 * margin
    fov = np.radians(fov_deg) * min(1.0, width / height)
    dist = radius / np.sin(fov / 2)
    a, e = np.radians(azimuth_deg), np.radians(elevation_deg)
    eye = c + dist * np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)])
    return look_at(eye, c, width, height, fov_deg, name=name or f"az{azimuth_deg:g}")


def orbit(points: np.ndarray, n: int, width: int = 256, height: int = 256, elevations=(5.0,), **kw) -> list[Camera]:
    """n cameras evenly around the character at each elevation."""
    return [frame_points(points, 360.0 * i / n, e, width, height, **kw) for e in elevations for i in range(n)]

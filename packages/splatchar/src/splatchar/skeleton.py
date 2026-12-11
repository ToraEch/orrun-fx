# SPDX-License-Identifier: GPL-3.0-or-later
"""The reference skeleton and joint naming.

Joint names are Anny's default rig bone names (``upperarm01.L``), the same 104
bones InsideOut builds. In USD they become slash paths of sanitised names
(``root/spine05/.../upperarm01_L``) and the original names are kept in
``insideout:jointNames``, exactly as InsideOut writes them.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import cache
from importlib import resources

import numpy as np

_IDENT = re.compile(r"[^A-Za-z0-9_]")


def prim_name(name: str) -> str:
    """A valid USD prim name for any bone or object name (InsideOut's rule)."""
    n = _IDENT.sub("_", name) or "_"
    return "_" + n if n[0].isdigit() else n


@dataclass
class Skeleton:
    joints: list[str]  # original names, parents before children
    parents: list[int]  # -1 for roots
    bind: np.ndarray  # (J, 4, 4) world-space bind matrices, column vectors (M @ p)

    def __post_init__(self):
        self.bind = np.asarray(self.bind, dtype=np.float64)
        if len(self.parents) != len(self.joints) or self.bind.shape != (len(self.joints), 4, 4):
            raise ValueError("skeleton arrays disagree")
        for i, p in enumerate(self.parents):
            if p >= i:
                raise ValueError(f"joint {self.joints[i]!r} comes before its parent")

    def index(self, name: str) -> int:
        return self.joints.index(name)

    def paths(self) -> list[str]:
        return joint_paths(self.joints, self.parents)

    def rest_local(self) -> np.ndarray:
        """Parent-relative rest transforms (UsdSkel restTransforms)."""
        out = np.empty_like(self.bind)
        for i, p in enumerate(self.parents):
            out[i] = self.bind[i] if p < 0 else np.linalg.inv(self.bind[p]) @ self.bind[i]
        return out


def joint_paths(joints: list[str], parents: list[int]) -> list[str]:
    """UsdSkel joint tokens: slash paths of sanitised names, parents first."""
    names = [prim_name(j) for j in joints]
    if len(set(names)) != len(names):
        raise ValueError("joint names collide after sanitising")
    paths: list[str] = []
    for i, p in enumerate(parents):
        paths.append(names[i] if p < 0 else paths[p] + "/" + names[i])
    return paths


@cache
def anny_joints() -> tuple[tuple[str, str | None], ...]:
    """(name, parent) for the 104 reference joints, parents first."""
    data = json.loads(resources.files("splatchar").joinpath("data/anny_skeleton.json").read_text())
    return tuple((n, p) for n, p in data["joints"])


def anny_joint_names() -> list[str]:
    return [n for n, _ in anny_joints()]


def mirror_name(name: str) -> str:
    """``upperarm01.L`` <-> ``upperarm01.R``; centre joints map to themselves."""
    if name.endswith(".L"):
        return name[:-2] + ".R"
    if name.endswith(".R"):
        return name[:-2] + ".L"
    return name

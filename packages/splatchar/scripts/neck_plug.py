# SPDX-License-Identifier: GPL-3.0-or-later
"""A rigid implant on the MHR body: a metal data plug in the back of the neck (Tora, 2026-12-12).

Builds the plug as a field recipe with gestures (pull, bevel, cut), seats it on the neutral MHR body
at the back of the neck, and writes what the fat and skin solver needs to treat it as a rigid part:

- ``neck_plug.splatmodel.json``: the plug recipe, in body coordinates (metres, Z up, -Y front).
- ``neck_plug_implant.json``: joint (c_neck) and its bind matrix, the plug frame, the collider as
  primitives in the joint's frame, and the skin rim as a closed curve (where the skin meets the
  flange), in body and joint coordinates.
- renders of the plug and of the plug seated in the neck (the body here is the LOD 4 skin mesh as a
  signed field, with the socket cut out of it).

    python scripts/neck_plug.py OUT_DIR
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from splatchar.model import gesture, sdf, view
from splatchar.model.cage import MeshField
from splatchar.model.gesture import _euler_xyz
from splatchar.model.recipe import Recipe

DATA = Path(__file__).resolve().parents[1] / "src" / "splatchar" / "data" / "mhr_neutral.json"


def body():
    d = json.loads(DATA.read_text())
    P, F = np.asarray(d["points"], np.float64), np.asarray(d["faces"], np.int64)
    if F.shape[1] == 4:
        F = np.concatenate([F[:, [0, 1, 2]], F[:, [0, 2, 3]]])
    j = d["joints"].index("c_neck")
    return P, F, d["joints"][j], np.asarray(d["bind"][j], np.float64)


def seat(P: np.ndarray, F: np.ndarray, field: MeshField):
    """Back of the neck: the skin point furthest back (+Y) a little above the neck joint, centred."""
    m = (P[:, 2] > 1.47) & (P[:, 2] < 1.52) & (np.abs(P[:, 0]) < 0.03)
    p0 = P[m][np.argmax(P[m][:, 1])].copy()
    p0[0] = 0.0
    p0[2] = 1.49
    for _ in range(5):  # onto the skin
        p0 = p0 - field(p0[None])[0] * _grad(field, p0)
    # the plug sits on the skin's mean plane over its footprint (2 cm), not on one bump
    q = p0 + np.random.default_rng(0).normal(size=(300, 3)) * 0.01
    for _ in range(4):
        q = q - field(q)[:, None] * np.array([_grad(field, x) for x in q])
    q = q[np.linalg.norm(q - p0, axis=1) < 0.02]
    n = np.mean([_grad(field, x) for x in q], axis=0)
    return p0, n / np.linalg.norm(n)


def _grad(f, p, eps=1e-5):
    k = np.array([[1, -1, -1], [-1, -1, 1], [-1, 1, -1], [1, 1, 1]], np.float64)
    d = f(p[None] + eps * k)
    g = (d[:, None] * k).sum(0)
    return g / np.linalg.norm(g)


def plug_recipe(origin: np.ndarray, normal: np.ndarray) -> tuple[Recipe, np.ndarray]:
    """Plug in a local frame (z out of the skin), placed at origin. Sizes in metres."""
    up = np.array([0.0, 0.0, 1.0])
    a = np.cross(up, normal)
    a /= np.linalg.norm(a)
    R = np.stack([a, np.cross(normal, a), normal], 1)  # local x across the neck, y up the neck, z out
    rot = _euler_xyz(R)

    def place(local):
        return [float(v) for v in origin + R @ np.asarray(local, np.float64)]

    r = Recipe()
    # housing: sits 12 mm deep, stands 4 mm proud; flange flush with the skin
    r.add("housing", {"kind": "cylinder", "radius": 0.009, "height": 0.016, "round": 0.0015,
                      "transform": {"translate": place([0, 0, -0.004]), "rotate": rot}})  # fmt: skip
    r.add("flange", {"kind": "cylinder", "radius": 0.013, "height": 0.003,
                     "transform": {"translate": place([0, 0, -0.0005]), "rotate": rot}})  # fmt: skip
    r.add("plug", {"kind": "union", "children": ["housing", "flange"], "blend": "round", "radius": 0.0015})
    r.add("port", {"kind": "box", "size": [0.009, 0.0035, 0.012],
                   "transform": {"translate": place([0, 0, 0.004]), "rotate": rot}})  # fmt: skip
    r.add("body", {"kind": "subtract", "children": ["plug", "port"]}, make_root=True)
    return r, R


def gestures_on_plug(r: Recipe, origin, R, out: Path) -> list[dict]:
    """Detail added the new way: by pointing at the rendered plug, not by typing nodes."""
    log = []
    vw = (tuple(-R[:, 2]), tuple(R[:, 1]))  # look straight down the plug axis, up the neck
    size = 256
    lo, hi = r.bounds()
    fwd, upv, right, c, rad, ext = view.camera(vw, lo, hi, size)

    def px(local):
        w = origin + R @ np.asarray(local, np.float64)
        v = w - c
        return [float((v @ right / ext + 1) / 2 * size - 0.5), float((-(v @ upv) / ext + 1) / 2 * size - 0.5)]

    view.render(r, out / "plug_before_gestures.png", vw, 384)
    # 1. pull the port floor up 2 mm (the pocket gets shallower)
    log.append({"pull_port_floor": gesture.pull(r, *px([0.0, 0.0, 0.0]), -0.002, view=vw, size=size)})
    # 2. chamfer the port's rim, where the port cuts the housing (a seam)
    log.append({"bevel_port_rim": gesture.bevel(r, *px([0.0045, 0.0, 0.004]), 0.0006, "chamfer", view=vw,
                                                size=size)})  # fmt: skip
    # 3. two cooling grooves across the flange: cut gestures along strokes
    for yy in (-0.0105, 0.0105):
        log.append({"cut_groove": gesture.cut(r, [px([-0.006, yy, 0.001]), px([0.006, yy, 0.001])], 0.001,
                                              0.0006, view=vw, size=size)})  # fmt: skip
    return log


class GridSkin:
    """The project's field body (Z-Anatomy on MHR, fitted skin) sampled once on a 1 mm grid around the
    neck and interpolated: the same outer surface the fat and skin solver rides."""

    def __init__(self, centre: np.ndarray, half: float = 0.06, voxel: float = 0.001):
        from scipy.interpolate import RegularGridInterpolator

        from splatchar.body import BodyField
        from splatchar.full_body import zanatomy_body

        pb = BodyField(zanatomy_body()).at_pose()
        ax = [np.arange(c - half, c + half + voxel, voxel) for c in centre]
        g = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
        d = np.concatenate([pb.sdf(g[i : i + 200_000]) for i in range(0, len(g), 200_000)])
        self.f = RegularGridInterpolator(ax, d.reshape([len(a) for a in ax]), bounds_error=False, fill_value=0.05)

    def __call__(self, p):
        return self.f(np.asarray(p, np.float64))


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    P, F, joint, bind = body()
    guess, _ = seat(P, F, MeshField(P, F))  # rough spot from the LOD 4 skin mesh
    skin = GridSkin(guess)
    origin, normal = seat(P, F, skin)
    r, R = plug_recipe(origin, normal)
    log = gestures_on_plug(r, origin, R, out)
    r.save(out / "neck_plug.splatmodel.json")

    # collider for the skin: capped cylinders (exact, flat caps; a round cone would bulge past a short,
    # wide housing). The recipe itself also runs in Warp: splatchar.model.gpu.field (a wp.func).
    def cyl(z0, z1, radius):
        a, b = origin + R @ np.array([0, 0, z0]), origin + R @ np.array([0, 0, z1])
        return {"kind": "cylinder", "a": [float(v) for v in a], "b": [float(v) for v in b], "radius": radius}

    collider_world = [cyl(-0.012, 0.004, 0.009), cyl(-0.002, 0.001, 0.013)]
    rim = np.array([origin + R @ np.array([0.013 * np.cos(t), 0.013 * np.sin(t), 0.0])
                    for t in np.linspace(0, 2 * np.pi, 48, endpoint=False)])  # fmt: skip
    rim = rim - skin(rim)[:, None] * np.array([_grad(skin, q) for q in rim])  # onto the skin
    Bi = np.linalg.inv(np.vstack([bind, [0, 0, 0, 1]]))  # body -> joint frame

    def to_joint(x):
        x = np.asarray(x, np.float64)
        return (Bi[:3, :3] @ x.T).T + Bi[:3, 3]

    implant = {
        "name": "neck_plug",
        "joint": joint,
        "joint_bind_body_from_joint": bind.tolist(),
        "frame_body": {"origin": origin.tolist(), "rotation": R.tolist()},
        "collider_body": collider_world,
        "collider_joint": [
            {**c, "a": to_joint(c["a"]).tolist(), "b": to_joint(c["b"]).tolist()} for c in collider_world
        ],
        "rim_body": rim.round(7).tolist(),
        "rim_joint": to_joint(rim).round(7).tolist(),
        "recipe": "neck_plug.splatmodel.json",
        "gestures": log,
    }
    (out / "neck_plug_implant.json").write_text(json.dumps(implant, indent=1))

    # render: skin mesh field (head and neck only) with the socket cut, plus the plug
    view.render(r, out / "plug.png", (tuple(-R[:, 2] * 0.8 + R[:, 0] * 0.4 - R[:, 1] * 0.45), tuple(R[:, 1])), 512,
                by_shape=True)  # fmt: skip
    socket = Recipe()
    socket.add("s", {"kind": "cylinder", "radius": 0.0132, "height": 0.03, "transform": r.nodes["flange"]["transform"]})
    seated = _Seated(skin, socket, r, origin)
    side = R[:, 2] * 0.9 + R[:, 0] * 0.55 + np.array([0, 0, 0.25])
    view.render(seated, out / "plug_seated.png", (tuple(-side / np.linalg.norm(side)), (0.0, 0.0, 1.0)), 512)
    print(json.dumps({"origin": origin.round(4).tolist(), "normal": normal.round(3).tolist(), "joint": joint,
                      "gestures": [list(g)[0] for g in log]}))  # fmt: skip


class _Seated:
    """Just enough of the Recipe interface for view.render: skin minus socket, plus plug, near the neck."""

    def __init__(self, skin, socket, plug, origin):
        self.skin, self.socket, self.plug, self.o = skin, socket, plug, origin

    def bounds(self):
        return self.o - 0.06, self.o + 0.06

    def lipschitz(self):
        return self.plug.lipschitz()

    def distance(self, p):
        d = np.maximum(self.skin(p), -self.socket.distance(p))
        d = np.maximum(d, np.max(np.abs(p - self.o), axis=1) - 0.055)  # crop to a block around the neck
        return np.minimum(d, self.plug.distance(p))

    def gradient(self, p, eps=1e-5):
        k = np.array([[1, -1, -1], [-1, -1, 1], [-1, 1, -1], [1, 1, 1]], np.float64)
        d = self.distance((p[None] + eps * k[:, None]).reshape(-1, 3)).reshape(4, len(p))
        g = np.einsum("kn,kj->nj", d, k)
        return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)


if __name__ == "__main__":
    _ = sdf
    main()

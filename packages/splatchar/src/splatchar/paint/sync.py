# SPDX-License-Identifier: GPL-3.0-or-later
"""One layer stack for a character's mesh and its splats, kept in step.

A ``PaintLink`` holds the two paint domains of one object: the mesh's UDIM texels
(``TexelScene``) and its surfels (``PaintScene``). Every layer exists in both, paired by
``layer.meta["uid"]``. Changes go to both:

- Fill layers and generator masks are functions of rest position, normal, bakes and uv,
  so the same layer gives the same look on both domains with nothing copied.
- Brush strokes and projections are screen-space, so each dab is applied to both domains
  through the same view: what is under the cursor gets paint on the mesh and the splats.
- Painted arrays made on one side only (an import, an AI layer, an old project) are
  carried across by ``push``, which resamples them through a nearest-sample map that
  respects normals (so paint does not jump across a lip or an eyelid).
- Surfels get the mesh's uv (nearest texel), so UDIM maps reach them too.
"""

from __future__ import annotations

import copy
import uuid

import numpy as np

from .brush import ViewCam, brush_weights, paint_dab, paint_mask_dab, project_image, stencil_values, visible_splats
from .layers import Layer, Mask, evaluate

DOMAINS = ("texels", "surfels")


def nearest(src: np.ndarray, dst: np.ndarray, k: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """(dst N, k) indices into src of the k nearest points, and their distances."""
    k = max(1, min(int(k), len(src)))
    try:
        from scipy.spatial import cKDTree

        d, i = cKDTree(src).query(dst, k=k)
        return np.asarray(i).reshape(len(dst), k), np.asarray(d).reshape(len(dst), k)
    except ImportError:  # Blender's Python: plain numpy, in blocks
        idx = np.empty((len(dst), k), np.int64)
        dist = np.empty((len(dst), k))
        s2 = (src * src).sum(1)
        for a in range(0, len(dst), 2048):
            q = dst[a : a + 2048]
            d2 = s2[None] - 2 * q @ src.T + (q * q).sum(1)[:, None]
            part = np.argpartition(d2, k - 1, axis=1)[:, :k]
            dd = np.take_along_axis(d2, part, 1)
            o = np.argsort(dd, 1)
            idx[a : a + 2048] = np.take_along_axis(part, o, 1)
            dist[a : a + 2048] = np.sqrt(np.maximum(np.take_along_axis(dd, o, 1), 0))
        return idx, dist


class Resampler:
    """Carries per-sample values from one domain to another (rest pose)."""

    def __init__(self, src, dst, k: int = 4):
        idx, dist = nearest(src.positions, dst.positions, k)
        facing = np.einsum("nkd,nd->nk", src.normals[idx], dst.normals)
        h = np.maximum(np.median(dst.radius) if len(dst) else 0.0, 1e-6)
        w = np.clip(facing, 0, 1) ** 2 / (dist + 0.5 * h)
        none = w.sum(1) <= 1e-12
        w[none, 0] = 1.0  # nothing faces the same way: take the nearest anyway
        self.idx, self.w = idx, w / w.sum(1, keepdims=True)

    def __call__(self, values: np.ndarray) -> np.ndarray:
        v = np.asarray(values, np.float64)
        if v.ndim == 1:
            return (v[self.idx] * self.w).sum(1)
        return np.einsum("nkc,nk->nc", v[self.idx], self.w)


def transfer_layer(layer: Layer, rs: Resampler, n_dst: int) -> Layer:
    """A copy of a layer for another domain: painted values and paint masks resampled."""
    out = Layer(
        name=layer.name,
        kind=layer.kind,
        enabled=layer.enabled,
        opacity=layer.opacity,
        channels=copy.deepcopy(layer.channels),
        blend=dict(layer.blend),
        masks=[],
        meta=copy.deepcopy(layer.meta),
    )
    for ch, v in layer.painted.items():
        p = rs(v)
        if ch == "normal":
            p = p / np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-12)
        out.painted[ch] = p
        out.alpha[ch] = rs(layer.alpha[ch]) if ch in layer.alpha else np.ones(n_dst)
    for m in layer.masks:
        mm = Mask(m.kind, copy.deepcopy(m.params), m.op, m.lo, m.hi, m.contrast, m.invert, m.opacity, m.enabled)
        if m.kind == "paint" and m.values is not None:
            mm.values = rs(m.values)
        out.masks.append(mm)
    return out


class PaintLink:
    """The mesh and surfel paint of one object, edited as one stack."""

    def __init__(self, texels, surfels, k: int = 4):
        self.texels, self.surfels, self.k = texels, surfels, k
        self._rs: dict = {}
        i, _ = nearest(texels.positions, surfels.positions, 1)
        surfels.uv = texels.uv[i[:, 0]].copy()
        # pair the stacks: layers already in both (same uid) stay; others are carried across
        for src, dst in (("texels", "surfels"), ("surfels", "texels")):
            have = {ly.meta.get("uid") for ly in self.scene(dst).layers}
            for ly in self.scene(src).layers:
                ly.meta.setdefault("uid", uuid.uuid4().hex[:12])
                if ly.meta["uid"] not in have:
                    self.scene(dst).layers.append(transfer_layer(ly, self.resampler(src, dst), len(self.scene(dst))))

    def scene(self, domain: str):
        if domain not in DOMAINS:
            raise ValueError(f"domain must be one of {DOMAINS}")
        return self.texels if domain == "texels" else self.surfels

    def other(self, domain: str) -> str:
        return "surfels" if domain == "texels" else "texels"

    def resampler(self, src: str, dst: str) -> Resampler:
        if (src, dst) not in self._rs:
            self._rs[(src, dst)] = Resampler(self.scene(src), self.scene(dst), self.k)
        return self._rs[(src, dst)]

    # ------------------------------------------------------------ the stack
    def _find(self, domain: str, uid: str) -> int:
        for i, ly in enumerate(self.scene(domain).layers):
            if ly.meta.get("uid") == uid:
                return i
        raise KeyError(f"no layer {uid!r}")

    def layer(self, uid: str, domain: str = "texels") -> Layer:
        return self.scene(domain).layers[self._find(domain, uid)]

    def uids(self) -> list[str]:
        return [ly.meta["uid"] for ly in self.texels.layers]

    def add_layer(self, layer: Layer, index: int = -1, domain: str = "texels") -> str:
        """Add a layer (made for ``domain``; painted arrays sized for it) to both stacks."""
        layer.meta.setdefault("uid", uuid.uuid4().hex[:12])
        other = self.other(domain)
        twin = transfer_layer(layer, self.resampler(domain, other), len(self.scene(other)))
        for d, ly in ((domain, layer), (other, twin)):
            st = self.scene(d).layers
            st.insert(len(st) if index < 0 else index, ly)
        return layer.meta["uid"]

    def remove_layer(self, uid: str):
        for d in DOMAINS:
            del self.scene(d).layers[self._find(d, uid)]

    def move_layer(self, uid: str, index: int):
        for d in DOMAINS:
            st = self.scene(d).layers
            st.insert(index, st.pop(self._find(d, uid)))

    def set_layer(self, uid: str, **changes):
        """name, enabled, opacity, blend, channels, meta: the same on both sides."""
        for d in DOMAINS:
            ly = self.layer(uid, d)
            for k, v in changes.items():
                if k not in ("name", "enabled", "opacity", "blend", "channels", "meta"):
                    raise ValueError(f"set_layer cannot change {k!r}")
                setattr(ly, k, copy.deepcopy(v))

    def add_mask(self, uid: str, mask: Mask, domain: str = "texels"):
        other = self.other(domain)
        self.layer(uid, domain).masks.append(mask)
        twin = Mask(mask.kind, copy.deepcopy(mask.params), mask.op, mask.lo, mask.hi, mask.contrast, mask.invert,
                    mask.opacity, mask.enabled)  # fmt: skip
        if mask.values is not None:
            twin.values = self.resampler(domain, other)(mask.values)
        self.layer(uid, other).masks.append(twin)

    def push(self, uid: str, src: str = "texels"):
        """Make the other side's copy of a layer match this side (resampled)."""
        dst = self.other(src)
        i = self._find(dst, uid)
        self.scene(dst).layers[i] = transfer_layer(self.layer(uid, src), self.resampler(src, dst), len(self.scene(dst)))

    def share_bakes(self, names=("curvature", "ao", "cavity", "thickness"), src: str = "texels"):
        """Use one side's bakes on both (the mesh bakes by default), so generators agree."""
        from .layers import ensure_bake

        rs = self.resampler(src, self.other(src))
        for nm in names:
            self.scene(self.other(src)).bakes[nm] = rs(ensure_bake(self.scene(src), nm))

    # ------------------------------------------------------------ painting
    def stroke(
        self,
        uid: str,
        cam: ViewCam,
        points_px,
        channel: str = "albedo",
        value=(1.0, 1.0, 1.0),
        radius_px: float = 20.0,
        strength: float = 1.0,
        hardness: float = 0.5,
        erase: bool = False,
        mask: bool = False,
        stencil=None,
    ) -> dict:
        """Dabs along a screen path on both domains. ``mask`` paints the layer's paint mask;
        ``stencil`` = (image, rect or None) takes colours from an image laid over the view."""
        counts = {}
        for d in DOMAINS:
            sc = self.scene(d)
            ly = self.layer(uid, d)
            vis = visible_splats(sc, cam)
            hit = 0
            for p in np.atleast_2d(np.asarray(points_px, np.float64)):
                idx, w = brush_weights(sc, cam, p, radius_px, strength, hardness, visible=vis)
                if not len(idx):
                    continue
                hit += len(idx)
                if mask:
                    paint_mask_dab(ly.paint_mask(), len(sc), idx, w, erase=erase)
                    continue
                v = value
                if stencil is not None:
                    v = stencil_values(sc, cam, stencil[0], idx, stencil[1] if len(stencil) > 1 else None)
                    v = v[:, :3] if channel in ("albedo", "normal") else v[:, :3].mean(1)
                if ly.kind != "paint":
                    raise ValueError(f"layer {ly.name!r} is a fill layer: paint its mask (mask=True) or a paint layer")
                paint_dab(ly, sc, channel, v, idx, w, erase=erase)
            counts[d] = hit
        return counts

    def project(self, uid: str, cam: ViewCam, image: np.ndarray, channel: str = "albedo", alpha=None) -> dict:
        """Project an image through the view onto both domains (projection painting)."""
        return {d: project_image(self.scene(d), cam, image, self.layer(uid, d), channel, alpha=alpha) for d in DOMAINS}

    # ------------------------------------------------------------ checking
    def parity(self, channels=None) -> dict:
        """How far the two domains' final channels are apart, per channel: the mesh result
        resampled onto the surfels against the surfels' own result (mean and 95th percentile
        absolute difference). Small numbers mean the two outputs look the same."""
        a = evaluate(self.texels)
        b = evaluate(self.surfels)
        rs = self.resampler("texels", "surfels")
        out = {}
        for ch in channels or [c for c in a if c in b]:
            d = np.abs(rs(a[ch]) - b[ch])
            d = d.max(1) if d.ndim == 2 else d
            out[ch] = {"mean": float(d.mean()), "p95": float(np.percentile(d, 95))}
        return out

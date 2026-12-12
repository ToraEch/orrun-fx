# SPDX-License-Identifier: GPL-3.0-or-later
"""Body and face sliders that set identity coefficients.

A slider is a measurement of the rest body (height, chest girth, nose length, ...). Its value is
in population sigmas: 0 is the average body, +-1 is one in three people, +-3 is rare. Setting
sliders solves for the coefficients: the moved sliders go to their targets, every other slider
holds where it was, and the coefficients move as little as possible, only inside the blocks the
moved sliders may use (a face slider never touches the body). With 45 coefficients and 25
sliders the system is underdetermined, so most targets are hit exactly; when they are not (two
sliders pulling against each other, or a target past what the shape space can do) the result is
the closest body and ``achieved`` says where each slider landed.

The measurements are fixed vertex sets picked once on the base body, so evaluating them only
touches those vertices: a whole solve on MHR LOD 1 (18k points, 45 modes) takes a few
milliseconds, well inside a slider drag.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import numpy as np

from .identity import IdentityBasis

CLAMP = 3.5  # coefficients stay within +-3.5 sigma: past that MHR's shapes stop looking human
SAMPLES = 512


@dataclass
class Selection:
    index: np.ndarray  # (n,) vertex indices
    weight: np.ndarray  # (n,) weights for centroids, sum 1


def _select(basis: IdentityBasis, spec: dict) -> Selection:
    sp = basis.species
    p = basis.base
    w = np.ones(len(p))
    if "group" in spec:
        names = [spec["group"]] if isinstance(spec["group"], str) else spec["group"]
        w = w * sum(sp.groups[sp.group_names.index(n)] for n in names)
    if "region" in spec:
        w = w * sp.masks[spec["region"]]
    keep = w >= float(spec.get("min", 0.5)) * max(float(w.max()), 1e-12)
    if "band" in spec:
        h0, h1 = p[:, 2].min(), p[:, 2].max()
        lo, hi = (h0 + f * (h1 - h0) for f in spec["band"])
        keep &= (p[:, 2] >= lo) & (p[:, 2] <= hi)
    side = spec.get("side")
    if side == "l":
        keep &= p[:, 0] > 1e-4
    elif side == "r":
        keep &= p[:, 0] < -1e-4
    elif side == "c":
        x = np.abs(p[keep, 0])
        keep &= np.abs(p[:, 0]) <= (np.quantile(x, 0.3) if len(x) else 0.0) + 1e-9
    idx = np.flatnonzero(keep)
    if len(idx) < 3:
        raise ValueError(f"selector {spec} picks {len(idx)} points on this body; it needs at least 3")
    ww = w[idx]
    return Selection(idx, ww / ww.sum())


class Measure:
    """One measurement, compiled to its vertex sets; ``value(points_of)`` reads them."""

    def __init__(self, basis: IdentityBasis, spec: dict):
        self.spec = spec
        self.type = spec["type"]
        p = basis.base
        if self.type == "height":
            z = p[:, 2]
            span = z.max() - z.min()
            self.sels = [
                Selection(np.flatnonzero(z >= z.max() - 0.03 * span), np.zeros(0)),
                Selection(np.flatnonzero(z <= z.min() + 0.03 * span), np.zeros(0)),
            ]
        elif self.type in ("extent", "girth"):
            self.sels = [_select(basis, spec["of"])]
        elif self.type in ("distance", "offset"):
            self.sels = [_select(basis, spec["a"]), _select(basis, spec["b"])]
        else:
            raise ValueError(f"unknown measure type {self.type!r}")
        self.axis = spec.get("axis", 2)
        if self.type == "girth":
            s = self.sels[0]
            if self.axis == "principal":
                q = p[s.index] - p[s.index].mean(0)
                self.dir = np.linalg.svd(q, full_matrices=False)[2][0]
            else:
                self.dir = np.eye(3)[{"x": 0, "y": 1, "z": 2}.get(self.axis, self.axis)]
        self.index = np.unique(np.concatenate([s.index for s in self.sels]))

    def compile(self, where: dict[int, int]) -> None:
        """Map each selection's vertices to columns of the shared point block (``where``: vertex -> column)."""
        self._cols = [np.array([where[int(i)] for i in s.index], np.int64) for s in self.sels]

    def value(self, pts: np.ndarray) -> np.ndarray:
        """``pts`` (..., n, 3) holds the points of the shared block ``compile`` was given."""
        cols = {id(s): c for s, c in zip(self.sels, self._cols, strict=True)}

        def take(s):
            return pts[..., cols[id(s)], :]

        if self.type == "height":
            return take(self.sels[0])[..., 2].max(-1) - take(self.sels[1])[..., 2].min(-1)
        if self.type == "extent":
            x = take(self.sels[0])[..., self.axis]
            return x.max(-1) - x.min(-1)
        if self.type == "girth":
            s = self.sels[0]
            q = take(s)
            c = np.einsum("...nd,n->...d", q, s.weight)
            d = q - c[..., None, :]
            d = d - (d @ self.dir)[..., None] * self.dir
            return 2 * np.pi * np.linalg.norm(d, axis=-1).mean(-1)
        a, b = (np.einsum("...nd,n->...d", take(s), s.weight) for s in self.sels)
        if self.type == "distance":
            return np.linalg.norm(a - b, axis=-1)
        return a[..., self.axis] - b[..., self.axis]  # front is -Y: 'a' behind 'b' reads positive on Y


def slider_specs(path: str | Path | None = None) -> list[dict]:
    """The slider definitions: the bundled table, or a JSON file with the same layout."""
    text = (
        Path(path).read_text()
        if path
        else resources.files("splatchar").joinpath("data/create/sliders.json").read_text()
    )
    specs = json.loads(text)["sliders"]
    ids = [s["id"] for s in specs]
    if len(set(ids)) != len(ids):
        raise ValueError("slider ids must be unique")
    for s in specs:
        bad = set(s.get("frees", ())) - set(ids)
        if bad:
            raise ValueError(f"slider {s['id']} frees unknown sliders {sorted(bad)}")
    return specs


class SliderSet:
    """The sliders compiled for one basis: measuring, population statistics and the solve."""

    def __init__(self, basis: IdentityBasis, specs: list[dict] | None = None):
        self.basis = basis
        self.specs = specs if specs is not None else slider_specs()
        self.ids = [s["id"] for s in self.specs]
        self.measures = [Measure(basis, s["measure"]) for s in self.specs]
        self.index = np.unique(np.concatenate([m.index for m in self.measures]))
        where = {int(v): i for i, v in enumerate(self.index)}
        for m in self.measures:
            m.compile(where)
        self._base = basis.base[self.index]
        self._modes = basis.modes[:, self.index].reshape(basis.size, -1)  # (K, n*3) for one matmul
        self._blocks = [basis.indices(s.get("blocks")) for s in self.specs]
        rng = np.random.default_rng(12345)  # fixed: the same body always reads the same slider values
        samples = rng.standard_normal((SAMPLES, basis.size))
        m = self.measure(samples)
        self.mean = m.mean(0)
        self.sd = np.maximum(m.std(0), 1e-6)
        self.neutral = self.measure(np.zeros(basis.size))

    # --- reading
    def measure(self, identity) -> np.ndarray:
        """Raw measurements in metres, (S,) or (N, S) for a batch of coefficient vectors."""
        c = np.asarray(identity, np.float64)
        one = c.ndim == 1
        c = np.atleast_2d(c)
        if c.shape[1] < self.basis.size:
            c = np.pad(c, ((0, 0), (0, self.basis.size - c.shape[1])))
        pts = self._base + (c @ self._modes).reshape(len(c), -1, 3)
        out = np.stack([m.value(pts) for m in self.measures], -1)
        return out[0] if one else out

    def values(self, identity) -> np.ndarray:
        """Slider values (sigmas) of some coefficients."""
        return (self.measure(self.basis.coefficients(identity)) - self.mean) / self.sd

    def read(self, identity=None) -> dict[str, float]:
        return {i: round(float(v), 4) for i, v in zip(self.ids, self.values(identity), strict=True)}

    def describe(self, identity=None) -> list[dict]:
        """Everything a slider panel needs: id, label, panel, range, default, value and the measurement in cm."""
        vals = self.values(identity)
        raw = self.measure(self.basis.coefficients(identity))
        out = []
        for k, s in enumerate(self.specs):
            lo, hi = s.get("range", [-3.0, 3.0])
            out.append(
                {
                    "id": s["id"],
                    "label": s["label"],
                    "panel": s.get("panel", "body"),
                    "blocks": list(s.get("blocks") or self.basis.blocks),
                    "min": lo,
                    "max": hi,
                    "default": round(float((self.neutral[k] - self.mean[k]) / self.sd[k]), 4),
                    "value": round(float(vals[k]), 4),
                    "cm": round(float(raw[k]) * 100, 2),
                    "cm_per_unit": round(float(self.sd[k]) * 100, 3),
                }
            )
        return out

    # --- setting
    def _jacobian(self, c: np.ndarray, cols: np.ndarray, h: float = 1e-3) -> np.ndarray:
        """d(slider value)/d(coefficient) for the given columns, by central differences (exact for the
        linear measures, and robust at the corners of extents)."""
        steps = np.zeros((2 * len(cols), len(c))) + c
        steps[np.arange(len(cols)), cols] += h
        steps[len(cols) + np.arange(len(cols)), cols] -= h
        v = (self.measure(steps) - self.mean) / self.sd
        return ((v[: len(cols)] - v[len(cols) :]) / (2 * h)).T

    @staticmethod
    def _step(J, r, weight, tidx, c, lam: float = 1e-4, mu: float = 1e-3) -> np.ndarray:
        """One Gauss-Newton step: the targets are hard constraints (reached whenever the shape space
        can), the held sliders are least squares inside what is left, and a little damping plus a weak
        pull to 0 keeps the step small and the body plausible."""
        Jt, rt = J[tidx], r[tidx]
        U, sv, Vt = np.linalg.svd(Jt, full_matrices=True)
        rank = int((sv > 1e-6 * max(sv.max(), 1e-12)).sum())
        d0 = Vt[:rank].T @ ((U[:, :rank].T @ rt) / sv[:rank])  # min-norm step that reaches the targets
        N = Vt[rank:].T  # moves that leave the targets where they are
        if N.shape[1] == 0:
            return d0
        hold = np.flatnonzero(weight > 0)
        hold = hold[~np.isin(hold, tidx)]
        w = weight[hold][:, None]
        A = np.concatenate([w * (J[hold] @ N), np.sqrt(lam + mu) * N])
        b = np.concatenate([w[:, 0] * (r[hold] - J[hold] @ d0), -np.sqrt(lam) * d0 - mu / np.sqrt(lam + mu) * (c + d0)])
        z = np.linalg.lstsq(A, b, rcond=None)[0]
        return d0 + N @ z

    def solve(
        self, identity, targets: dict[str, float], hold: bool = True, iterations: int = 4, hold_weight: float = 1.0
    ) -> dict:
        """New coefficients with the ``targets`` sliders (sigmas) reached and, with ``hold``, the rest kept.

        Returns ``identity`` (full list), ``achieved`` (every slider's value) and ``error`` (largest miss
        among the targets, sigmas)."""
        unknown = set(targets) - set(self.ids)
        targets = dict(targets)
        if unknown:
            raise ValueError(f"unknown sliders {sorted(unknown)}; known: {self.ids}")
        c = self.basis.coefficients(identity)
        start = self.values(c)
        want = start.copy()
        weight = np.full(len(self.ids), hold_weight if hold else 0.0)
        for sid, v in targets.items():
            k = self.ids.index(sid)
            lo, hi = self.specs[k].get("range", [-3.0, 3.0])
            if not np.isfinite(v):
                raise ValueError(f"slider {sid}: value must be finite")
            want[k] = float(np.clip(v, lo, hi))
            weight[k] = 10.0
        for sid in targets:  # sliders that naturally follow a moved one are left free
            for f in self.specs[self.ids.index(sid)].get("frees", ()):
                if f in self.ids and f not in targets:
                    weight[self.ids.index(f)] = 0.0
        if targets:
            cols = np.unique(np.concatenate([self._blocks[self.ids.index(s)] for s in targets]))
        else:
            cols = np.zeros(0, np.int64)
        tidx = np.array([self.ids.index(t) for t in targets], np.int64)
        c0, best = c, None
        # Holding every other slider still can ask for a body outside the shape space (a much bigger
        # chest with the same waist and hips). Then the holds give way, step by step, until the target
        # is reached inside the coefficient limits; the closest attempt wins if none reaches it.
        for relax in (1.0, 0.5, 0.25, 0.1, 0.0) if len(cols) else (1.0,):
            c = c0.copy()
            w = weight * relax
            w[tidx] = weight[tidx]
            for _ in range(iterations):
                J = self._jacobian(c, cols)
                r = want - self.values(c)
                if np.abs(r * (w > 0)).max() < 1e-5:
                    break
                c[cols] = np.clip(c[cols] + self._step(J, r, w, tidx, c[cols]), -CLAMP, CLAMP)
            got = self.values(c)
            err = max((abs(got[k] - want[k]) for k in tidx), default=0.0)
            if best is None or err < best[0] - 1e-6:
                best = (err, c, got)
            if err < 0.02:
                break
        err, c, got = best
        return {
            "identity": [round(float(x), 6) for x in c],
            "achieved": {i: round(float(v), 4) for i, v in zip(self.ids, got, strict=True)},
            "error": round(float(err), 4),
        }

    def sample(
        self, rng: np.random.Generator, ranges: dict[str, list[float]] | None = None, spread: float = 1.0, blocks=None
    ) -> np.ndarray:
        """Random coefficients: a population draw (``spread`` sigmas) in ``blocks``, then any slider
        ``ranges`` ({id: [lo, hi]} in sigmas) enforced by a solve from that draw."""
        c = np.zeros(self.basis.size)
        idx = self.basis.indices(blocks)
        c[idx] = np.clip(rng.standard_normal(len(idx)) * float(spread), -CLAMP, CLAMP)
        if ranges:
            targets = {}
            for sid, (lo, hi) in ranges.items():
                targets[sid] = float(rng.uniform(float(lo), float(hi)))
            c = np.asarray(self.solve(c, targets, hold=True, hold_weight=0.3)["identity"])
        return c


_SETS: dict[tuple, SliderSet] = {}


def slider_set(basis: IdentityBasis) -> SliderSet:
    """The compiled sliders for a basis, cached (compiling samples the population once)."""
    key = (id(basis), basis.key)
    if key not in _SETS:
        _SETS[key] = SliderSet(basis)
    return _SETS[key]

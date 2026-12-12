# SPDX-License-Identifier: GPL-3.0-or-later
"""Training samples: random garments drafted, sewn and settled by our own cloth engine.

Each sample is one garment (a top, skirt, trousers or cape in a random cut and fabric) on a mannequin of
random measurements. It runs through the normal dressing path (cloth/outfit.py) and the chosen cloth
backend (ZOZO for real training data), and its positions are saved at evenly spaced moments: the
start layout, then ``steps`` snapshots up to the settled drape. The network learns one snapshot to the
next. Samples are numbered and seeded, so a run can stop and pick up where it left off, and two machines
can split one dataset by index range.

A sample file (``sample_000123.npz``):
    rest, triangles, seams, material, panel   the garment's graph (graph.ClothGraph)
    layout (N, 3)                              where the pattern is laid around the body at t = 0
    snapshots (K, N, 3), times (K,)            the drape over time; snapshots[-1] is the settled garment
    body_points, body_normals (P, 3)           the mannequin's surface (graph.BodyCloud)
    spec                                       the outfit spec, JSON
    info                                       backend, seconds simulated, wall time, final seam gap, ok
"""

from __future__ import annotations

import glob
import json
import os
import time
from dataclasses import dataclass

import numpy as np

from .graph import BodyCloud, ClothGraph

KINDS = {"top": 0.45, "skirt": 0.2, "pants": 0.2, "cape": 0.15}
FABRICS = {"cotton": 0.25, "linen": 0.15, "silk": 0.1, "wool": 0.15, "denim": 0.1, "canvas": 0.07, "spandex": 0.08, "leather": 0.1}
LENGTHS = {
    "top": ("waist", "hip", "thigh", "knee", "calf", "ankle"),
    "skirt": ("thigh", "knee", "calf", "ankle"),
    "pants": ("thigh", "knee", "calf", "ankle"),
    "cape": ("hip", "thigh", "knee", "calf", "ankle"),
}
SAMPLE_GLOB = "sample_*.npz"
OK_SEAM_GAP = 0.015  # a settled sample whose seams are wider than this is kept but marked not ok


def _pick(rng: np.random.Generator, table: dict | tuple):
    if isinstance(table, dict):
        keys = list(table)
        p = np.array([table[k] for k in keys], float)
        return keys[int(rng.choice(len(keys), p=p / p.sum()))]
    return table[int(rng.integers(len(table)))]


def random_outfit(seed: int, name: str = "d") -> dict:
    """A random, valid one-garment outfit spec (see cloth/outfit.py), the same for the same seed."""
    from ..outfit import Outfit, OutfitError

    rng = np.random.default_rng(seed)
    for _ in range(50):
        height = float(rng.uniform(1.55, 1.95))
        chest = height * float(rng.uniform(0.50, 0.60))
        body = {
            "height": round(height, 3),
            "chest": round(chest, 3),
            "waist": round(chest * float(rng.uniform(0.74, 0.95)), 3),
            "hips": round(chest * float(rng.uniform(0.96, 1.12)), 3),
            "arm_angle": round(float(rng.uniform(35.0, 60.0)), 1),
        }
        kind = _pick(rng, KINDS)
        piece = {"kind": kind, "material": _pick(rng, FABRICS), "length": _pick(rng, LENGTHS[kind]),
                 "fit": _pick(rng, ("fitted", "regular", "regular", "loose"))}  # fmt: skip
        if kind == "top":
            piece.update(sleeves=_pick(rng, ("none", "short", "elbow", "long", "long")),
                         neckline=_pick(rng, ("round", "round", "v", "boat")),
                         collar=_pick(rng, ("none", "none", "none", "stand")), hood=bool(rng.random() < 0.1))  # fmt: skip
            if rng.random() < 0.3:
                piece["sleeve_fit"] = _pick(rng, ("fitted", "regular", "loose"))
        if kind in ("skirt", "pants"):
            piece["rise"] = _pick(rng, ("low", "mid", "high"))
        if kind in ("top", "skirt", "cape") and rng.random() < 0.35:
            piece["flare"] = round(float(rng.uniform(0.0, 0.35)), 3)
        spec = {"name": name, "body": body, "pieces": [piece], "resolution": round(float(rng.uniform(0.03, 0.045)), 4),
                "motion": "still"}  # fmt: skip
        try:
            Outfit.from_dict(spec)
        except (OutfitError, ValueError, TypeError):
            continue
        return spec
    raise RuntimeError(f"no valid outfit for seed {seed}")  # pragma: no cover


@dataclass
class Sample:
    graph: ClothGraph
    layout: np.ndarray
    snapshots: np.ndarray
    times: np.ndarray
    body: BodyCloud
    spec: dict
    info: dict

    @property
    def frames(self) -> np.ndarray:
        """Start layout followed by every snapshot: (K + 1, N, 3)."""
        return np.concatenate([self.layout[None], self.snapshots])

    def save(self, path: str) -> None:
        g = self.graph
        tmp = f"{path}.part.npz"
        np.savez_compressed(
            tmp, rest=g.rest.astype(np.float32), triangles=g.triangles.astype(np.int32), seams=g.seams.astype(np.int32),
            material=g.material, panel=g.panel.astype(np.int32), layout=self.layout.astype(np.float32),
            snapshots=self.snapshots.astype(np.float32), times=self.times.astype(np.float32),
            body_points=self.body.points.astype(np.float32), body_normals=self.body.normals.astype(np.float32),
            spec=np.array(json.dumps(self.spec)), info=np.array(json.dumps(self.info)),
        )  # fmt: skip
        os.replace(tmp, path)  # a stopped run never leaves a half-written sample behind

    @classmethod
    def load(cls, path: str) -> Sample:
        with np.load(path, allow_pickle=False) as z:
            g = ClothGraph(z["rest"], z["triangles"], z["seams"], z["material"], z["panel"])
            return cls(g, z["layout"].astype(np.float64), z["snapshots"].astype(np.float64), z["times"].astype(np.float64),
                       BodyCloud(z["body_points"], z["body_normals"]), json.loads(str(z["spec"])), json.loads(str(z["info"])))  # fmt: skip


SPACING = 2.5  # [m] between mannequins when several garments share one simulation
TIME_LIMIT = 600.0  # [s] wall time for one simulation; a run past it is stopped and its samples dropped


def simulate(spec: dict, backend: str = "zozo", seconds: float = 3.0, steps: int = 8, device: str | None = None,
             time_limit: float = TIME_LIMIT) -> Sample:  # fmt: skip
    """Dress the mannequin in ``spec``, run the cloth engine and keep ``steps`` evenly spaced snapshots."""
    return simulate_batch([spec], backend, seconds, steps, device, time_limit)[0]


def simulate_batch(specs: list[dict], backend: str = "zozo", seconds: float = 3.0, steps: int = 8,
                   device: str | None = None, time_limit: float = TIME_LIMIT) -> list[Sample]:  # fmt: skip
    """Several garments in one simulation, each on its own mannequin ``SPACING`` apart along x.

    A GPU solver spends most of a small garment's frame on fixed costs, so sharing one run between a few
    garments makes data several times faster. ZOZO also allows one run per machine, so this is how one
    machine makes several samples at once. Raises ``TimeoutError`` past ``time_limit`` seconds.
    """
    from ...core.simulation import Simulation
    from ...scene.scene import Scene
    from ..outfit import Outfit, dress

    scene = Scene()
    scene.settings.cloth_backend = backend
    if device:
        scene.settings.device = device
    names, x_of = [], []
    for j, spec in enumerate(specs):
        o = Outfit.from_dict({**spec, "name": f"{spec.get('name', 'd')}{j}"})
        o.body.position = (j * SPACING, 0.0)
        before = len(scene.garments)
        dress(scene, o)
        if len(scene.garments) != before + 1:
            raise ValueError("a training sample holds exactly one garment")
        names.append(scene.garments[-1].name)
        x_of.append(j * SPACING)
    parts = []
    for name, spec, x in zip(names, specs, x_of, strict=True):
        garment = next(g for g in scene.garments if g.name == name)
        graph, layout = ClothGraph.from_garment(garment)
        prefix = name.rsplit("_", 1)[0] + "_"
        boxes = [b for b in scene.animated_boxes if b.name.startswith(prefix)]
        # samples are stored as if the mannequin stood at the origin, the same for every batch slot
        shift = np.array([x, 0.0, 0.0])
        body = BodyCloud.from_boxes(boxes, 0.0)
        parts.append((name, spec, graph, layout - shift, BodyCloud(body.points - shift, body.normals), shift))
    t0 = time.time()
    sim = Simulation(scene)
    try:
        cloth = sim.solvers["cloth"]
        starts = [np.asarray(cloth.positions(n), np.float64) - sh for n, _, _, _, _, sh in parts]
        for (n, _, _g, layout, _, _), st in zip(parts, starts, strict=True):
            if st.shape != layout.shape:
                raise RuntimeError(f"solver holds {len(st)} vertices of {n}, the pattern {len(layout)}")
        total = max(steps, int(round(seconds * scene.settings.fps)))
        marks = {int(round(k * total / steps)): k for k in range(1, steps + 1)}
        snaps = [np.zeros((steps, *p[3].shape)) for p in parts]
        times = np.zeros(steps)
        for f in range(1, total + 1):
            if time.time() - t0 > time_limit:
                raise TimeoutError(f"stopped after {time.time() - t0:.0f} s at frame {f} of {total}")
            sim.step(1)
            if f in marks:
                times[marks[f] - 1] = f / scene.settings.fps
                for (n, *_, sh), sn in zip(parts, snaps, strict=True):
                    sn[marks[f] - 1] = np.asarray(cloth.positions(n), np.float64) - sh
        gaps = [float(cloth.seam_gap(p[0])) for p in parts]
    finally:
        sim.close()
    wall = (time.time() - t0) / len(parts)
    out = []
    for (_n, spec, g, layout, body, _), st, sn, gap in zip(parts, starts, snaps, gaps, strict=True):
        finite = bool(np.isfinite(sn).all())
        gap = gap if finite else float("inf")
        info = {"backend": type(cloth).__name__, "seconds": total / scene.settings.fps, "wall_seconds": round(wall, 2),
                "batch": len(parts), "seam_gap": gap, "vertices": len(layout), "start_offset": float(np.abs(st - layout).max()),
                "ok": bool(finite and gap < OK_SEAM_GAP)}  # fmt: skip
        out.append(Sample(g, st, sn, times.copy(), body, spec, info))
    return out


def sample_path(folder: str, index: int) -> str:
    return os.path.join(folder, f"sample_{index:06d}.npz")


def generate(folder: str, start: int, count: int, seed: int = 0, backend: str = "zozo", seconds: float = 3.0,
             steps: int = 8, device: str | None = None, batch: int = 1, time_limit: float = TIME_LIMIT, log=None) -> dict:  # fmt: skip
    """Simulate samples ``start`` .. ``start + count - 1`` into ``folder``; ones already there are kept.

    Sample i always uses outfit seed ``seed * 1_000_003 + i``, so a split or resumed run makes the same data.
    ``batch`` garments share each simulation. A batch that fails or runs past ``time_limit`` is retried one
    garment at a time, so one bad garment costs only itself.
    """
    log = log or (lambda m: print(m, flush=True))  # flushed, so a CI log shows each sample as it lands
    os.makedirs(folder, exist_ok=True)
    made, failed, t0 = 0, [], time.time()
    todo = [i for i in range(start, start + count) if not os.path.exists(sample_path(folder, i))]
    skipped = count - len(todo)

    def run(ids: list[int]) -> None:
        nonlocal made
        specs = [random_outfit(seed * 1_000_003 + i) for i in ids]
        try:
            samples = simulate_batch(specs, backend, seconds, steps, device, time_limit * len(ids) ** 0.5)
        except Exception as e:  # a garment the engine refuses is logged and skipped, not fatal to the run
            if len(ids) > 1:
                log(f"samples {ids[0]}-{ids[-1]}: {type(e).__name__}: {e}; retrying one at a time")
                for i in ids:
                    run([i])
                return
            failed.append({"index": ids[0], "error": f"{type(e).__name__}: {e}"})
            log(f"sample {ids[0]}: failed ({type(e).__name__}: {e})")
            return
        for i, s in zip(ids, samples, strict=True):
            s.info["index"] = i
            s.save(sample_path(folder, i))
            made += 1
            p = s.spec["pieces"][0]
            flag = "" if s.info["ok"] else " (not ok)"
            log(f"sample {i}: {p['kind']} {p.get('length')} {p['material']}, {s.info['vertices']} vertices, "
                f"{s.info['wall_seconds']:.1f} s, seam gap {s.info['seam_gap'] * 1000:.1f} mm{flag}")  # fmt: skip

    for k in range(0, len(todo), max(1, batch)):
        run(todo[k : k + max(1, batch)])
    report = {"made": made, "skipped": skipped, "failed": failed, "seconds": round(time.time() - t0, 1),
              "seconds_per_sample": round((time.time() - t0) / max(1, made), 1), "batch": batch}  # fmt: skip
    with open(os.path.join(folder, f"generate_{start:06d}_{start + count - 1:06d}.json"), "w") as f:
        json.dump(report, f, indent=1)
    return report


def list_samples(folder: str, only_ok: bool = True) -> list[str]:
    out = []
    for p in sorted(glob.glob(os.path.join(folder, SAMPLE_GLOB))):
        if only_ok:
            with np.load(p, allow_pickle=False) as z:
                if not json.loads(str(z["info"])).get("ok", False):
                    continue
        out.append(p)
    return out

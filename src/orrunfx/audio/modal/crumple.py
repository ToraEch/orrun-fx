# SPDX-License-Identifier: GPL-3.0-or-later
"""The sound of sheet metal crumpling, from the motion of a deforming mesh.

When thin metal is crushed it does not bend smoothly: it folds along sharp creases, and each
crease forms in a burst of small snaps as the sheet buckles and yields. Every snap is a tiny
hammer blow that rings the sheet. The sound is the sum of thousands of them.

This module listens to a mesh animation (from the cloth solver, a destruction solver, or a
Blender cache) and works out, crease by crease:

1. the fold angle across every interior edge, frame by frame;
2. the plastic work done where an edge folds (or unfolds) beyond its elastic range: a plastic hinge resists with
   the moment ``yield stress * t^2 / 4`` per metre of crease, so work = moment * length * angle;
3. a small share of that work goes into vibration, released as snaps whose energies follow a power
   law (many tiny ticks, few loud pops), as measured for crumpling sheets
   (Houle and Sethna 1996; Kramer and Lobkovsky 1996);
4. each snap strikes the shell's modes where it happened, with exactly its energy (the body of
   the sound: the sheet's wobble and ring);
5. each snap is also heard directly as a click. A thin plate pushed at a point radiates a copy of
   the push itself, ``p(t) = rho_air f(t) / (2 pi m r)`` with ``m`` the plate's mass per square metre
   (Cremer and Heckl, sound radiated by a point-driven plate below coincidence), and takes in the
   energy ``integral f^2 dt / (8 sqrt(D m))``. So the click's strength follows from the snap's energy,
   and its length from the size of the patch that snapped: a bending wave has to cross it.
   Small snaps are short, bright ticks; large ones are duller pops. This is the crackle.

A crumpled sheet also rings less than a flat one: folds stiffen it and its faces touch. The
render adds damping in step with how far the sheet has folded.

The idea of driving sound from buckling events in a coarse simulation follows Cirio et al. 2016,
"Crumpling Sound Synthesis". Their per-event shell simulations are replaced here by the modal
model of the whole sheet, which is far cheaper and is an approximation: the modes are those of the
undeformed sheet.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

import warp as wp

from .materials import AcousticMaterial
from .model import SAMPLE_RATE, ModalModel
from .shell import ShellMesh
from .synth import C_AIR, RHO_AIR, Hit, ring

# Yield stress (Pa) of common sheet stock; other materials use 0.2 % of Young's modulus.
YIELD_STRESS = {"steel": 2.5e8, "iron": 1.3e8, "aluminium": 1.5e8, "titanium": 8.0e8, "brass": 2.0e8}


def yield_stress(material: AcousticMaterial) -> float:
    return YIELD_STRESS.get(material.name, 0.002 * material.youngs)


@dataclass
class CrumpleSettings:
    yield_stress: float = 0.0  # Pa; 0 looks the material up
    acoustic_fraction: float = 1e-2  # share of the plastic work that ends up as vibration (a guess, tuned by ear)
    exponent: float = 1.3  # snap energies follow E^-exponent
    # Fitted (2026-12-12) to a recording of tinfoil crumpled by hand that Tora picked: ~22 clear clicks a
    # second, spaced almost at random (gap CV 1.4, Fano 1.3), 30 % of the sound above 1 kHz in clicks and
    # 70 % in rustle. Earlier guesses failed by ear: 1e4 / 0.2 rad made ~10k snaps a second ("static"), and
    # avalanches of 20 snaps in 3 ms sounded like fireworks.
    energy_range: float = 1e3  # the loudest possible snap on an edge has this many times the energy of the quietest
    snap_angle: float = 2.0  # rad: the fold a single loudest snap can release at once (fitted, see above)
    # Snaps come in avalanches (one ridge giving way sets off its neighbours): each click heard in the
    # real foil is about 20 small snaps within a few ms (its clicks decay over ~5 ms), and the avalanches
    # themselves come almost at random. Fitted together with the numbers above.
    burst_size: float = 20.0  # snaps per avalanche, on average (1 = no grouping)
    burst_spread: float = 0.003  # s: how long one avalanche lasts (exponential)
    max_events: int = 200_000  # in one clip; beyond this the quietest are merged into fewer, louder ones
    damping_per_radian: float = 40.0  # 1/s of extra decay per radian of average fold
    clicks: bool = True  # the direct sound of each snap (the crackle)
    click_gain: float = 1.0
    # Facets rubbing past each other hiss under the snaps: energy of that rustle for each joule of clicks
    # (tinfoil crumpled by hand, 2026-12-12: 70 % of the sound above 1 kHz is rustle, 30 % clicks).
    rustle: float = 0.7  # fitted with the settings above: with it, 30 % of the energy above 1 kHz is in clicks
    # Crumpling is intermittent (crackling noise): the sheet jams, then gives way in a rush, so the snap rate
    # swings from one moment to the next even under a steady squeeze. Spread (log-normal sigma) of the
    # activity per frame step; the real foil goes 30 dB quiet between rushes and bunches its clicks.
    intermittency: float = 0.0  # off until Tora picks by ear (2026-12-12); 1.2 matches the whole real clip
    seed: int = 0


def interior_edges(faces: np.ndarray):
    """Edges shared by two triangles: (e, 2) end vertices, (e, 2) the two opposite vertices."""
    faces = np.asarray(faces, dtype=np.int64)
    seen: dict[tuple[int, int], tuple[int, int, int]] = {}
    ends, opposite = [], []
    for tri in faces:
        for k in range(3):
            i, j, o = int(tri[k]), int(tri[(k + 1) % 3]), int(tri[(k + 2) % 3])
            key = (min(i, j), max(i, j))
            if key in seen:
                pi, pj, po = seen.pop(key)
                ends.append((pi, pj))
                opposite.append((po, o))
            else:
                seen[key] = (i, j, o)
    return np.array(ends, dtype=np.int64).reshape(-1, 2), np.array(opposite, dtype=np.int64).reshape(-1, 2)


def fold_angles(vertices: np.ndarray, ends: np.ndarray, opposite: np.ndarray) -> np.ndarray:
    """Signed fold angle (rad) across each interior edge; 0 where the two triangles are coplanar.

    ``vertices`` may be (n, 3) or (frames, n, 3).
    """
    v = np.asarray(vertices, dtype=np.float64)
    pi, pj = v[..., ends[:, 0], :], v[..., ends[:, 1], :]
    pa, pb = v[..., opposite[:, 0], :], v[..., opposite[:, 1], :]
    e = pj - pi
    n1 = np.cross(e, pa - pi)
    n2 = np.cross(pb - pi, e)
    ln = np.maximum(np.linalg.norm(e, axis=-1), 1e-300)
    return np.arctan2(np.einsum("...d,...d->...", np.cross(n1, n2), e) / ln, np.einsum("...d,...d->...", n1, n2))


def hinge_width(thickness: float, spacing, length):
    """Width (m) of the strip that actually bends where a sheet folds along an edge.

    A coarse mesh spreads a fold over the distance between triangle centres (``spacing``), but a thin
    sheet does not: it focuses the bend into a ridge whose width scales as ``t^(1/3) L^(2/3)`` for a ridge
    of length ``L`` (Witten's stretching ridges). The narrower of the two is used, so thin foil creases
    and yields where the mesh alone would say it only flexes.
    """
    return np.minimum(spacing, thickness ** (1.0 / 3.0) * np.asarray(length) ** (2.0 / 3.0))


@dataclass
class CrumpleEvents:
    """Snaps of a crumpling sheet."""

    time: np.ndarray = field(default_factory=lambda: np.zeros(0))  # (n,) s
    vertex: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))  # (n,) where it struck
    direction: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))  # (n, 3) unit vectors
    energy: np.ndarray = field(default_factory=lambda: np.zeros(0))  # (n,) J of vibration
    size: np.ndarray = field(default_factory=lambda: np.zeros(0))  # (n,) m: length of the patch that snapped
    fold: np.ndarray = field(default_factory=lambda: np.zeros(0))  # (frames,) average fold angle beyond rest, rad
    work: np.ndarray = field(default_factory=lambda: np.zeros(0))  # (frames - 1,) plastic work per frame step, J
    fps: float = 24.0
    activity: np.ndarray = field(default_factory=lambda: np.zeros(0))  # (frames - 1,) how busy each step is, mean 1
    facet: float = 0.0  # m: typical width of the flat facets beside the snapping creases (sets how clicks radiate)

    def __len__(self) -> int:
        return len(self.time)

    def to_dict(self) -> dict:
        return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, d: dict) -> CrumpleEvents:
        return cls(np.asarray(d["time"], float), np.asarray(d["vertex"], np.int64),
                   np.asarray(d["direction"], float).reshape(-1, 3), np.asarray(d["energy"], float),
                   np.asarray(d["size"], float), np.asarray(d["fold"], float), np.asarray(d["work"], float), float(d["fps"]),
                   np.asarray(d.get("activity", []), float), float(d.get("facet", 0.0)))  # fmt: skip


def _power_law(rng, n: int, lo, hi, exponent: float) -> np.ndarray:
    """``n`` draws from p(E) ~ E^-exponent on [lo, hi] (arrays allowed)."""
    u = rng.random(n)
    if abs(exponent - 1.0) < 1e-9:
        return lo * (hi / lo) ** u
    a = 1.0 - exponent
    return (lo**a + u * (hi**a - lo**a)) ** (1.0 / a)


def _power_law_mean(ratio: float, exponent: float) -> float:
    """Mean of the power law on [1, ratio]."""
    a, b = 1.0 - exponent, 2.0 - exponent
    norm = np.log(ratio) if abs(a) < 1e-9 else (ratio**a - 1.0) / a
    first = np.log(ratio) if abs(b) < 1e-9 else (ratio**b - 1.0) / b
    return float(first / norm)



def _avalanche_times(rng, step: np.ndarray, fps: float, burst_size: float, spread: float) -> np.ndarray:
    """Times of snaps that happen during frame steps ``step``, grouped into avalanches.

    Each step's snaps are shared among about ``count / burst_size`` avalanches that start at random moments
    in the step; each snap follows its avalanche's start by an exponential delay of mean ``spread``.
    """
    n = len(step)
    if burst_size <= 1.0 or n == 0:
        return (step + rng.random(n)) / fps
    steps, inverse, counts = np.unique(step, return_inverse=True, return_counts=True)
    bursts = np.maximum(1, rng.poisson(counts / burst_size))
    first = np.concatenate([[0], np.cumsum(bursts)[:-1]])
    starts = (np.repeat(steps, bursts) + rng.random(bursts.sum())) / fps
    which = first[inverse] + (rng.random(n) * bursts[inverse]).astype(np.int64)
    return starts[which] + rng.exponential(spread, n) if spread > 0 else starts[which]

def crumple_events(frames: np.ndarray, faces: np.ndarray, fps: float, material: AcousticMaterial, thickness: float,
                   settings: CrumpleSettings | None = None, rest: np.ndarray | None = None) -> CrumpleEvents:  # fmt: skip
    """Snaps made by a sheet whose vertices move through ``frames`` (frames, n, 3) at ``fps``.

    ``rest`` is the unfolded shape (default: the first frame). The same input always gives the same events.
    """
    cfg = settings or CrumpleSettings()
    frames = np.asarray(frames, dtype=np.float64)
    if frames.ndim != 3 or frames.shape[-1] != 3 or len(frames) < 1:
        raise ValueError("frames must be (frames, vertices, 3)")
    if not np.isfinite(frames).all():
        raise ValueError("frames must be finite")
    if not (fps > 0 and thickness > 0):
        raise ValueError("fps and thickness must be positive")
    if not (cfg.acoustic_fraction >= 0 and cfg.energy_range > 1 and cfg.snap_angle > 0 and cfg.exponent > 0
            and cfg.burst_size >= 1 and cfg.burst_spread >= 0 and cfg.intermittency >= 0):
        raise ValueError("crumple settings are out of range")
    rest = frames[0] if rest is None else np.asarray(rest, dtype=np.float64)
    if rest.shape != frames.shape[1:]:
        raise ValueError("frames and rest shape have different vertex counts")
    mesh = ShellMesh(rest, faces)
    ends, opposite = interior_edges(mesh.faces)
    out = CrumpleEvents(fps=float(fps), fold=np.zeros(len(frames)), work=np.zeros(max(len(frames) - 1, 0)))
    if len(ends) == 0 or len(frames) < 2:
        return out
    theta0 = fold_angles(rest, ends, opposite)
    theta = fold_angles(frames, ends, opposite)  # (F, e)
    bend = theta - theta0[None, :]
    bend = (bend + np.pi) % (2 * np.pi) - np.pi  # the short way round
    out.fold = np.abs(bend).mean(axis=1)
    length = np.linalg.norm(rest[ends[:, 1]] - rest[ends[:, 0]], axis=1)
    # the strip that folds at an edge is about as wide as the triangles beside it
    p = rest[np.concatenate([ends, opposite], axis=1)]
    area2 = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1) + np.linalg.norm(
        np.cross(p[:, 3] - p[:, 0], p[:, 1] - p[:, 0]), axis=1
    )
    facet = area2 / (3.0 * np.maximum(length, 1e-300))  # width of the strip beside each crease
    width = hinge_width(thickness, facet, length)
    sy = cfg.yield_stress or yield_stress(material)
    elastic = 2.0 * sy / (material.youngs * thickness) * width  # fold angle the strip takes before it yields
    moment = sy * thickness**2 / 4.0  # N: plastic moment per metre of crease
    # each edge is a hinge that springs back within its elastic range and yields beyond it, either way:
    # the plastic angle follows the fold at that distance, and every radian it moves costs the plastic moment
    plastic = np.zeros(len(ends))
    d_plastic = np.zeros((len(frames) - 1, len(ends)))
    for f in range(1, len(frames)):
        d = bend[f] - plastic
        step_ = np.sign(d) * np.maximum(np.abs(d) - elastic, 0.0)
        plastic += step_
        d_plastic[f - 1] = np.abs(step_)
    work = moment * length[None, :] * d_plastic  # J
    out.work = work.sum(axis=1)
    budget = cfg.acoustic_fraction * work
    e_hi = cfg.acoustic_fraction * moment * length * cfg.snap_angle
    e_lo = e_hi / cfg.energy_range
    mean = e_lo * _power_law_mean(cfg.energy_range, cfg.exponent)
    expected = budget / np.maximum(mean[None, :], 1e-300)
    total = float(expected.sum())
    if total <= 0:
        return out
    if total > cfg.max_events:  # fewer, louder snaps carrying the same energy
        squeeze = total / cfg.max_events
        expected, e_lo, e_hi = expected / squeeze, e_lo * squeeze, e_hi * squeeze
    rng = np.random.default_rng(cfg.seed)
    sigma = cfg.intermittency
    activity = np.ones(len(expected))
    if sigma > 0:  # mean 1: the same energy on average
        activity = np.exp(sigma * rng.standard_normal(len(expected)) - 0.5 * sigma**2)
    out.activity = activity
    count = rng.poisson(expected * activity[:, None])
    step, edge = np.nonzero(count)
    reps = count[step, edge]
    step, edge = np.repeat(step, reps), np.repeat(edge, reps)
    n = len(step)
    if n == 0:
        return out
    energy = _power_law(rng, n, e_lo[edge], e_hi[edge], cfg.exponent)
    time = _avalanche_times(rng, step, fps, cfg.burst_size, cfg.burst_spread)
    which = rng.integers(0, 2, n)
    vertex = ends[edge, which]
    # the snap pushes along the sheet's normal there, either way
    at = frames[step]
    a, b, c = at[np.arange(n), ends[edge, 0]], at[np.arange(n), ends[edge, 1]], at[np.arange(n), opposite[edge, 0]]
    normal = np.cross(b - a, c - a)
    normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-300)[:, None]
    normal *= rng.choice([-1.0, 1.0], n)[:, None]
    order = np.argsort(time, kind="stable")
    out.time, out.vertex, out.direction, out.energy = time[order], vertex[order], normal[order], energy[order]
    # a snap with the edge's top energy folds the whole edge; smaller ones fold a shorter stretch by a smaller angle
    out.size = (length[edge] * np.sqrt(energy / e_hi[edge]))[order]
    out.facet = float(np.median(facet[edge]))
    return out


def fold_damping(events: CrumpleEvents, n_samples: int, rate: int, per_radian: float) -> np.ndarray:
    """Per-sample decay factors: the further the sheet has folded, the faster it stops ringing."""
    if per_radian <= 0 or len(events.fold) == 0 or n_samples <= 0:
        return np.ones(max(n_samples, 1), dtype=np.float32)
    t = np.arange(n_samples) / rate
    fold = np.interp(t, np.arange(len(events.fold)) / events.fps, events.fold)
    return np.exp(-per_radian * fold / rate).astype(np.float32)


def crumple_hits(model: ModalModel, events: CrumpleEvents) -> list[Hit]:
    """One hit per snap, scaled so the vibration energy it gives the modes is the snap's energy."""
    if len(events) == 0 or model.count == 0:
        return []
    if events.vertex.max() >= len(model.surface_points):
        raise ValueError("events name vertices the model does not have: build both from the same mesh")
    gains = np.einsum("nkd,nd->nk", model.shapes[events.vertex], events.direction)  # (n, k) per unit impulse
    per_unit = 0.5 * (gains**2).sum(axis=1)  # J per (N s)^2
    impulse = np.sqrt(events.energy / np.maximum(per_unit, 1e-300))
    impulse[per_unit <= 0] = 0.0  # a snap on a clamped vertex moves nothing
    return [Hit(float(t), g * j) for t, g, j in zip(events.time, gains, impulse, strict=True) if j > 0]


@wp.kernel
def _clicks(start: wp.array[wp.int32], length: wp.array[wp.int32], amplitude: wp.array[wp.float32],
            n_samples: int, out: wp.array[wp.float32]):  # fmt: skip
    """One thread per snap: a half-sine pressure pulse."""
    i = wp.tid()
    n = length[i]
    for j in range(n):
        k = start[i] + j
        if k >= 0 and k < n_samples:
            wp.atomic_add(out, k, amplitude[i] * wp.sin(wp.pi * (float(j) + 0.5) / float(n)))


def snap_pulses(model: ModalModel, events: CrumpleEvents, rate: int = SAMPLE_RATE, distance: float = 1.0):
    """Length (s) and peak pressure (Pa at ``distance``, averaged over directions) of each snap's click."""
    m = model.material
    if model.thickness <= 0:
        raise ValueError("clicks need a shell model (one with a thickness)")
    D = m.youngs * model.thickness**3 / (12.0 * (1.0 - m.poisson**2))
    mass = m.density * model.thickness  # kg/m^2
    # half a period of the bending wave whose half wavelength is the patch
    tau = events.size**2 / (np.pi * np.sqrt(D / mass))
    heard = np.minimum(1.0, tau * rate)  # a pulse shorter than a sample is mostly above hearing
    tau = np.maximum(tau, 1.0 / rate)
    # the plate takes in  integral f^2 dt / (8 sqrt(D m)); a half-sine of peak F lasting tau has integral F^2 tau / 2
    force = np.sqrt(16.0 * events.energy * heard * np.sqrt(D * mass) / tau)
    return tau, RHO_AIR * force / (2.0 * np.pi * mass * distance) / np.sqrt(3.0)


def render_clicks(model: ModalModel, events: CrumpleEvents, n_samples: int, rate: int = SAMPLE_RATE,
                  distance: float = 1.0, seed: int = 0, device: str = "cpu") -> np.ndarray:  # fmt: skip
    """The direct sound of the snaps: one short pressure pulse each."""
    out = wp.zeros(max(n_samples, 1), dtype=wp.float32, device=device)
    if len(events) == 0 or n_samples <= 0:
        return out.numpy()[:n_samples]
    tau, peak = snap_pulses(model, events, rate, distance)
    sign = np.random.default_rng(seed).choice([-1.0, 1.0], len(events))
    wp.launch(_clicks, len(events),
              [wp.array(np.round(events.time * rate).astype(np.int32), dtype=wp.int32, device=device),
               wp.array(np.maximum(np.round(tau * rate), 1).astype(np.int32), dtype=wp.int32, device=device),
               wp.array((peak * sign).astype(np.float32), dtype=wp.float32, device=device), int(n_samples), out],
              device=device)  # fmt: skip
    x = out.numpy()[:n_samples]
    if model.two_sided and events.facet > 0:
        x = facet_dipole(x, events.facet, rate)
    return x


def facet_dipole(x: np.ndarray, facet: float, rate: int = SAMPLE_RATE) -> np.ndarray:
    """A snapping facet of a loose sheet pushes air from both faces at once: front and back cancel for
    wavelengths longer than the facet, so its click loses 6 dB per octave below c / (2 pi facet).

    Checked against a recording of tinfoil crumpled by hand (2026-12-12): its spectrum climbs from
    -22 dB at 125 Hz to a top at 8 kHz, which a first-order roll-off at about 3 to 4 kHz matches within
    3 dB per octave band, where the flat clicks were 20 dB too strong in the bass."""
    from scipy import signal

    fc = min(C_AIR / (2.0 * np.pi * facet), 0.45 * rate)
    return signal.sosfilt(signal.butter(1, fc, "highpass", fs=rate, output="sos"), x).astype(np.float32)


def render_crumple(model: ModalModel, events: CrumpleEvents, n_samples: int, rate: int = SAMPLE_RATE,
                   distance: float = 1.0, settings: CrumpleSettings | None = None, device: str = "cpu") -> np.ndarray:  # fmt: skip
    """Pressure (Pa, float32) at ``distance`` of the sheet ``model`` crumpling through ``events``."""
    cfg = settings or CrumpleSettings()
    decay = fold_damping(events, n_samples, rate, cfg.damping_per_radian)
    out = ring(model, crumple_hits(model, events), n_samples, rate, distance, device, decay=decay)
    if cfg.clicks and cfg.click_gain > 0 and len(events):
        clicks = render_clicks(model, events, n_samples, rate, distance, cfg.seed, device)
        out = out + cfg.click_gain * clicks
        if cfg.rustle > 0:
            out = out + cfg.click_gain * render_rustle(events, clicks, n_samples, rate, cfg.rustle, cfg.seed)
    return out


def render_rustle(events: CrumpleEvents, clicks: np.ndarray, n_samples: int, rate: int, ratio: float,
                  seed: int = 0) -> np.ndarray:  # fmt: skip
    """Hiss of facets rubbing while the sheet folds: noise that swells and fades with the plastic work,
    with ``ratio`` times the energy of the ``clicks`` and the same spectrum (both come off the same facets)."""
    from scipy import signal

    if n_samples <= 0 or len(events.work) == 0 or events.work.sum() <= 0:
        return np.zeros(max(n_samples, 0), np.float32)
    # friction noise power grows with the square of the sliding speed, which follows the work rate and the
    # sheet's moment-to-moment activity (the rushes of the snaps); smoothed between frames
    busy = events.work * (events.activity if len(events.activity) == len(events.work) else 1.0)
    t_frames = (np.arange(len(events.work)) + 0.5) / events.fps
    power = np.interp(np.arange(n_samples) / rate, t_frames, busy**2, left=0.0, right=0.0)
    rng = np.random.default_rng(seed + 7)
    noise = rng.normal(0.0, 1.0, n_samples) * np.sqrt(power)
    # same colour as the clicks: match their long-term spectrum with a smooth filter
    f, pc = signal.welch(clicks, rate, nperseg=2048)
    _, pn = signal.welch(noise, rate, nperseg=2048)
    gain = np.sqrt(signal.savgol_filter(pc, 31, 2).clip(1e-30) / np.maximum(pn, 1e-30))
    taps = signal.firwin2(511, f / (rate / 2), gain / max(gain.max(), 1e-30), fs=2.0)
    shaped = signal.fftconvolve(noise, taps, mode="same")
    e_c, e_r = float((clicks.astype(np.float64) ** 2).sum()), float((shaped**2).sum())
    if e_c <= 0 or e_r <= 0:
        return np.zeros(n_samples, np.float32)
    return (shaped * np.sqrt(ratio * e_c / e_r)).astype(np.float32)


def crush_frames(mesh: ShellMesh, seconds: float, fps: float = 24.0, folds: int = 12, angle: float = 0.6,
                 seed: int = 0) -> np.ndarray:  # fmt: skip
    """A test animation: the sheet is creased along ``folds`` random lines, one after another.

    Each crease is a sharp fold of up to ``angle`` radians that forms over a short time. It stands in
    for a real crush simulation in tests and the listening gate; it does not keep the sheet's area.
    """
    if seconds <= 0 or fps <= 0 or folds < 0:
        raise ValueError("seconds and fps must be positive")
    rng = np.random.default_rng(seed)
    v = mesh.vertices
    centre, normal = v.mean(0), mesh.vertex_normals().sum(0)
    normal = normal / max(np.linalg.norm(normal), 1e-300)
    ref = np.cross(normal, [1.0, 0.0, 0.0])
    if np.linalg.norm(ref) < 0.3:
        ref = np.cross(normal, [0.0, 1.0, 0.0])
    u = ref / np.linalg.norm(ref)
    w = np.cross(normal, u)
    flat = np.stack([(v - centre) @ u, (v - centre) @ w], 1)
    span = np.ptp(flat, axis=0)
    n_frames = max(2, round(seconds * fps) + 1)
    t = np.arange(n_frames) / fps
    out = np.repeat(v[None], n_frames, axis=0).astype(np.float64)
    for k in range(folds):
        point = (rng.random(2) - 0.5) * span * 0.8
        a = rng.random() * np.pi
        across = np.array([np.cos(a), np.sin(a)])
        start = seconds * (k + rng.random() * 0.5) / (folds + 0.5)
        ramp = np.clip((t - start) / (0.15 + 0.2 * rng.random()), 0.0, 1.0)
        tent = -np.abs((flat - point) @ across) * angle * (0.4 + 0.6 * rng.random()) * rng.choice([-1.0, 1.0])
        out += ramp[:, None, None] * tent[None, :, None] * normal[None, None, :]
    return out


__all__ = ["CrumpleEvents", "CrumpleSettings", "crumple_events", "crumple_hits", "crush_frames", "fold_angles",
           "fold_damping", "hinge_width", "interior_edges", "render_clicks", "render_crumple", "snap_pulses", "yield_stress"]  # fmt: skip

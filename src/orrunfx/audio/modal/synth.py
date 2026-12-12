# SPDX-License-Identifier: GPL-3.0-or-later
"""Modal synthesis: contact impulses ring the modes; a Warp kernel writes the samples.

**Excitation.** An impulse ``J`` (N*s) along direction ``d`` at surface vertex ``v``
starts mode ``k`` with velocity ``phi_k[v] . d * J`` (mass-normalised shapes). A
real hit is not instant: it lasts the Hertz contact time ``tau`` and acts as a
half-sine force pulse, which low-passes the hit. Mode ``k`` is scaled by the
pulse's spectrum ``|cos(w tau / 2) / (1 - (w tau / pi)^2)|``, so soft or slow
hits sound duller, as they do in life.

**Ringing.** Each mode is a damped oscillator,
``q(t) = A exp(-xi w t) sin(w_d t) / w_d``. The kernel runs one thread per mode
through the samples as an exact two-pole recurrence; hits add the free response
at their sub-sample onset, so timing is exact and nothing is aliased.

**Radiation.** Pressure at distance ``r`` uses a low-frequency multipole estimate
(monopole and dipole moments of the mode's normal surface velocity), limited by
the high-frequency piston bound ``rho c <v_n^2> S``. Stems are in pascals at
``r`` (1 m by default). It is a phase-1 stand-in for precomputed acoustic
transfer (pbrAudio-style), which is on the roadmap.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import warp as wp

from .materials import AcousticMaterial
from .model import ModalModel

RHO_AIR = 1.204  # kg/m^3 at 20 C
C_AIR = 343.0  # m/s
SAMPLE_RATE = 48_000


# -- contact ------------------------------------------------------------------


def hertz_contact_time(mass: float, speed: float, mat_a: AcousticMaterial, mat_b: AcousticMaterial | None = None,
                       radius: float = 0.01, rate: int = SAMPLE_RATE) -> float:  # fmt: skip
    """Duration (s) of a Hertz impact: sphere-like contact of ``radius`` at closing ``speed``.

    ``mass`` is the effective (reduced) mass. Clamped to [1 sample, 10 ms].
    """
    inv = (1 - mat_a.poisson**2) / mat_a.youngs
    if mat_b is not None:
        inv += (1 - mat_b.poisson**2) / mat_b.youngs
    e_eff = 1.0 / inv
    v = max(float(speed), 1e-3)
    tau = 2.87 * (mass**2 / (radius * e_eff**2 * v)) ** 0.2
    return float(np.clip(tau, 1.0 / rate, 0.01))


def pulse_spectrum(omega: np.ndarray, tau: float) -> np.ndarray:
    """|F(w)| / |F(0)| of a half-sine force pulse lasting ``tau``."""
    x = np.asarray(omega, dtype=np.float64) * tau / np.pi
    near = np.abs(1.0 - x) < 1e-6
    out = np.abs(np.cos(np.pi * x / 2.0) / np.where(near, 1.0, 1.0 - x * x))
    return np.where(near, np.pi / 4.0, out)


def excitation(model: ModalModel, point_local, direction_local, impulse: float, tau: float = 0.0) -> np.ndarray:
    """Initial modal velocities (k,) for an impulse into the body at a body-frame point."""
    v = int(model.nearest_surface(np.asarray(point_local, dtype=np.float64))[0])
    d = np.asarray(direction_local, dtype=np.float64)
    d = d / max(np.linalg.norm(d), 1e-12)
    a = model.shapes[v] @ d * float(impulse)
    if tau > 0:
        a = a * pulse_spectrum(model.omega, tau)
    return a


# -- radiation -------------------------------------------------------------------


def radiation_weights(model: ModalModel, distance: float = 1.0, rho: float = RHO_AIR, c: float = C_AIR) -> np.ndarray:
    """Far-field pressure amplitude (Pa) at ``distance`` per unit modal displacement, one per mode.

    Multiply by the modal displacement ``q_k(t)`` to get pressure.
    """
    if model.thickness > 0:
        key = ("radiation", float(distance), float(rho), float(c))
        if key not in model._cache:
            model._cache[key] = _shell_radiation(model, distance, rho, c)
        return model._cache[key]
    w = model.omega
    k = w / c
    An = model.surface_normals  # (s, 3) normal * area
    area = np.linalg.norm(An, axis=1)
    vn = np.einsum("skd,sd->ks", model.shapes, An)  # (k, s) normal displacement * area
    mono = vn.sum(1)
    x = model.surface_points - model.centroid
    dip = np.linalg.norm(vn @ x, axis=1)
    # radiated power per unit modal displacement amplitude (velocity = w * displacement)
    p_lf = rho * w**4 / (8 * np.pi * c) * mono**2 + rho * w**6 / (24 * np.pi * c**3) * dip**2
    vn_unit = vn / np.maximum(area, 1e-30)[None, :]
    p_hf = 0.5 * rho * c * w**2 * (vn_unit**2 * area[None, :]).sum(1)
    power = np.minimum(p_lf, p_hf)
    # far-field pressure amplitude of a source of that power radiating into a full sphere
    return np.sqrt(2.0 * rho * c * power / (4 * np.pi * distance**2))


MAX_SOURCES = 1200  # radiating patches a shell is gathered into for its radiated power


def _patches(model: ModalModel, limit: int = MAX_SOURCES):
    """Patch centres (p, 3) and the volume each mode moves there (k, p), gathering vertices on a grid."""
    vn = np.einsum("skd,sd->ks", model.shapes, model.surface_normals)
    x = model.surface_points
    if len(x) <= limit:
        return x, vn
    lo, span = x.min(0), np.maximum(np.ptp(x, axis=0), 1e-12)
    cells = 4
    while True:
        cell = span.max() / cells
        ids = np.floor((x - lo) / cell).astype(np.int64)
        _, inv = np.unique(ids, axis=0, return_inverse=True)
        inv = inv.ravel()
        n = int(inv.max()) + 1
        if n > limit or cells > 4096:
            break
        best = (inv, n)
        cells *= 2
    inv, n = best
    count = np.bincount(inv, minlength=n)[:, None]
    centres = np.zeros((n, 3))
    np.add.at(centres, inv, x)
    out = np.zeros((vn.shape[0], n))
    np.add.at(out.T, inv, vn.T)
    return centres / count, out


def _shell_radiation(model: ModalModel, distance: float, rho: float, c: float) -> np.ndarray:
    """Far-field pressure per unit modal displacement for a thin shell.

    The surface is cut into patches, each a small source pumping the volume it moves. The power of
    many small sources is ``rho c k^2 w^2 / (8 pi) * sum_ij V_i V_j sin(k r_ij) / (k r_ij)``: patches
    that move in opposite directions less than a wavelength apart cancel, which is why a panel is a
    poor radiator below its coincidence frequency. It is capped by the plane-wave limit.

    A loose sheet also radiates from its back, in opposite phase. Each lobe of the mode then acts as
    a dipole, weaker than the one-faced source by ``(8 k a / 3 pi)^2 / 3`` for a lobe of radius ``a``
    (a quarter of the bending wavelength, or the sheet itself if smaller).
    """
    w = model.omega
    k = w / c
    centres, vol = _patches(model)
    r = np.linalg.norm(centres[:, None, :] - centres[None, :, :], axis=-1)
    area = np.linalg.norm(model.surface_normals, axis=1)
    vn = np.einsum("skd,sd->ks", model.shapes, model.surface_normals)
    p_hf = 0.5 * rho * c * w**2 * (vn**2 / np.maximum(area, 1e-30)[None, :]).sum(1)
    power = np.empty(len(w))
    for i in range(len(w)):
        s = np.sinc(k[i] * r / np.pi)  # sin(kr)/(kr)
        power[i] = rho * c * k[i] ** 2 * w[i] ** 2 / (8 * np.pi) * max(float(vol[i] @ s @ vol[i]), 0.0)
    if model.two_sided:
        m = model.material
        D = m.youngs * model.thickness**3 / (12.0 * (1.0 - m.poisson**2))
        bending_wavelength = 2 * np.pi * (D / (m.density * model.thickness * np.maximum(w, 1e-9) ** 2)) ** 0.25
        a = np.minimum(bending_wavelength / 4.0, np.sqrt(area.sum() / np.pi))
        power = power * np.minimum(1.0, (8.0 * k * a / (3.0 * np.pi)) ** 2 / 3.0)
        p_hf = 2.0 * p_hf
    power = np.minimum(power, p_hf)
    return np.sqrt(2.0 * rho * c * power / (4 * np.pi * distance**2))


# -- the kernel -----------------------------------------------------------------------


@wp.kernel
def _ring(
    coef_r: wp.array[wp.float64], coef_c: wp.array[wp.float64], weight: wp.array[wp.float64],
    hit_sample: wp.array[wp.int32], init0: wp.array2d[wp.float64], init1: wp.array2d[wp.float64],
    n_hits: int, damp: wp.array[wp.float32], drive: wp.array[wp.float32], drive_gain: wp.array[wp.float64],
    has_drive: int, n_samples: int, out: wp.array[wp.float32],
):  # fmt: skip
    k = wp.tid()
    a1 = wp.float64(2.0) * coef_c[k]  # 2 r cos(theta)
    a2 = coef_r[k] * coef_r[k]
    w = weight[k]
    g = drive_gain[k]
    y0 = wp.float64(0.0)  # q at the current sample
    y1 = wp.float64(0.0)  # q one sample earlier
    h = int(0)
    for n in range(n_samples):
        while h < n_hits and hit_sample[h] <= n:
            y0 = y0 + init0[h, k]
            y1 = y1 + init1[h, k]
            h = h + 1
        f = wp.float64(0.0)
        if has_drive == 1:
            f = g * wp.float64(drive[n])
        if wp.abs(y0) < wp.float64(1.0e-30) and wp.abs(y1) < wp.float64(1.0e-30) and f == wp.float64(0.0):
            # decayed to nothing: the mode stays silent (and costs nothing) until the next hit
            y0 = wp.float64(0.0)
            y1 = wp.float64(0.0)
            continue
        wp.atomic_add(out, n, wp.float32(w * y0))
        d = wp.float64(damp[n])  # extra decay over this sample while the object is held by a contact
        y2 = d * (a1 * y0 - d * a2 * y1) + f
        y1 = y0
        y0 = y2


@dataclass
class Hit:
    time: float  # s
    amplitudes: np.ndarray  # (k,) initial modal velocities
    gain: float = 1.0  # e.g. 1/r for a listener at distance r (relative to the stem's reference distance)


@dataclass
class Drive:
    """A continuous force (N, one value per output sample) pushing on the object, e.g. friction while sliding."""

    force: np.ndarray  # (n_samples,)
    gains: np.ndarray  # (k,) how strongly a unit force moves each mode: phi_k[v] . direction
    gain: float = 1.0


def contact_decay(intervals, n_samples: int, rate: int, rate_per_s: float) -> np.ndarray:
    """Per-sample decay factors for an object damped at ``rate_per_s`` (1/s) while touching something.

    ``intervals`` are (start, end) times in seconds. A ringing object held against the floor or
    another object loses energy into it; in free flight it rings on.
    """
    d = np.ones(max(n_samples, 1), dtype=np.float32)
    if rate_per_s <= 0:
        return d
    k = np.float32(np.exp(-rate_per_s / rate))
    for t0, t1 in intervals:
        i0, i1 = max(int(np.floor(t0 * rate)), 0), min(int(np.ceil(t1 * rate)), n_samples)
        if i1 > i0:
            d[i0:i1] = k
    return d


def ring(model: ModalModel, hits: list[Hit], n_samples: int, rate: int = SAMPLE_RATE, distance: float = 1.0,
         device: str = "cpu", decay: np.ndarray | None = None, drives: list[Drive] | None = None) -> np.ndarray:  # fmt: skip
    """Pressure (Pa, float32, ``n_samples``) of ``model`` struck by ``hits`` and pushed by ``drives``.

    ``decay`` (from :func:`contact_decay`) adds damping while the object is in contact.
    """
    K = model.count
    out = wp.zeros(max(n_samples, 1), dtype=wp.float32, device=device)
    hits = sorted((h for h in hits if 0.0 <= h.time < n_samples / rate), key=lambda h: h.time)
    drives = [d for d in (drives or []) if np.any(d.force)]
    if K == 0 or (not hits and not drives) or n_samples <= 0:
        return out.numpy()[:n_samples]
    T = 1.0 / rate
    w = model.omega
    xi = model.damping
    wd = w * np.sqrt(np.maximum(1.0 - xi**2, 1e-12))
    sigma = xi * w
    r = np.exp(-sigma * T)
    c = r * np.cos(wd * T)
    dev = device
    f64 = lambda a: wp.array(np.ascontiguousarray(a, dtype=np.float64), dtype=wp.float64, device=dev)  # noqa: E731
    coef_r, coef_c, weight = f64(r), f64(c), f64(radiation_weights(model, distance))
    if decay is None:
        decay = np.ones(n_samples, dtype=np.float32)
    if len(decay) < n_samples:
        raise ValueError("decay must have one value per output sample")
    damp = wp.array(np.ascontiguousarray(decay[:n_samples], dtype=np.float32), dtype=wp.float32, device=dev)
    zeros_k = f64(np.zeros(K))
    no_drive = wp.zeros(1, dtype=wp.float32, device=dev)
    if hits:
        t = np.array([h.time for h in hits])
        n0 = np.ceil(t * rate - 1e-9).astype(np.int64)
        delta = n0 * T - t  # (H,) >= 0, time since the hit at sample n0

        def q(dt):  # free response per unit initial velocity, (H, K)
            dt = dt[:, None]
            return np.exp(-sigma * dt) * np.sin(wd * dt) / wd

        amp = np.stack([h.amplitudes * h.gain for h in hits])  # (H, K)
        keep = n0 < n_samples
        wp.launch(
            _ring, K,
            [coef_r, coef_c, weight, wp.array(n0[keep].astype(np.int32), dtype=wp.int32, device=dev),
             wp.array((amp * q(delta))[keep], dtype=wp.float64, ndim=2, device=dev),
             wp.array((amp * q(delta - T))[keep], dtype=wp.float64, ndim=2, device=dev),
             int(keep.sum()), damp, no_drive, zeros_k, 0, int(n_samples), out],
            device=dev,
        )  # fmt: skip
    # a force f held for one sample is an impulse f*T: one sample later the mode has moved by f*T*r*sin(wd T)/wd
    b = T * r * np.sin(wd * T) / wd
    none_i = wp.zeros(1, dtype=wp.int32, device=dev)
    none_2d = wp.zeros((1, K), dtype=wp.float64, device=dev)
    for d in drives:
        if len(d.force) < n_samples:
            raise ValueError("a drive needs one force value per output sample")
        wp.launch(
            _ring, K,
            [coef_r, coef_c, weight, none_i, none_2d, none_2d, 0, damp,
             wp.array(np.ascontiguousarray(d.force[:n_samples], dtype=np.float32), dtype=wp.float32, device=dev),
             f64(d.gains * d.gain * b), 1, int(n_samples), out],
            device=dev,
        )  # fmt: skip
    return out.numpy()


# -- contact click (acceleration noise) -------------------------------------------------


def click(impulse: float, mass: float, radius: float, tau: float, n_samples: int, time: float, rate: int = SAMPLE_RATE,
          distance: float = 1.0, rho: float = RHO_AIR, c: float = C_AIR,
          lowest_hz: float | None = None) -> tuple[int, np.ndarray]:  # fmt: skip
    """The click of a rigid body being knocked: (first sample, pressure samples in Pa at ``distance``).

    A hit changes the whole body's velocity within the contact time, and the air it shoves aside
    radiates a short pulse, the "acceleration noise" of Chadwick, Zheng and James (2012). For a
    compact sphere of radius R with acceleration a(t) along the hit, the far field is
    ``p = rho R^3 cos(angle) / (2 c r) * da/dt``; we use the rms over directions (1/sqrt(3)).
    The force is a Hann pulse (smooth, so little aliasing) lasting the Hertz contact time, stretched
    by the time sound takes to cross the body, since a body that is not small against the
    wavelength cannot radiate a sharper pulse than that.

    Only a body that stays rigid during the contact is knocked as a whole. One whose lowest
    vibration (``lowest_hz``) is slow against the contact time bends instead, and that energy
    is already in its modes, so the click is scaled by ``x^2 / (1 + x^2)`` with
    ``x = lowest_hz * contact time``: full for a pebble, almost nothing for a plank.
    """
    if impulse <= 0 or mass <= 0 or radius <= 0:
        return 0, np.zeros(0, dtype=np.float32)
    tau = float(np.hypot(tau, np.pi * radius / c))
    n = max(int(np.ceil(tau * rate)) + 2, 4)
    i0 = int(np.floor(time * rate))
    t = (i0 + np.arange(n)) / rate - time
    inside = (t >= 0) & (t <= tau)
    # force F = (J/tau) (1 - cos(2 pi t/tau)); acceleration F/m; jerk = (J/(m tau)) (2 pi/tau) sin(2 pi t/tau)
    jerk = np.where(inside, impulse / (mass * tau) * (2 * np.pi / tau) * np.sin(2 * np.pi * t / tau), 0.0)
    p = rho * radius**3 / (2.0 * c * distance) / np.sqrt(3.0) * jerk
    if lowest_hz is not None:
        x2 = (lowest_hz * tau) ** 2
        p = p * x2 / (1.0 + x2)
    keep = (i0 + np.arange(n) >= 0) & (i0 + np.arange(n) < n_samples)
    return max(i0, 0), p[keep].astype(np.float32)


# -- friction ------------------------------------------------------------------------------

_PROFILE_STEP = 2.0e-5  # m between samples of the surface profile
_PROFILE_N = 1 << 18  # 5.2 m of surface, looped


def surface_profile(seed: int = 0, slope: float = 1.0, smooth: float = 0.0) -> np.ndarray:
    """A unit-rms fractal surface height profile: power ~ 1/(spatial frequency)^slope.

    ``smooth`` (m) averages it over a contact patch of that length, which is what turns a
    scrape into a rumble when something rolls.
    """
    rng = np.random.default_rng(seed)
    spec = np.fft.rfft(rng.standard_normal(_PROFILE_N))
    k = np.fft.rfftfreq(_PROFILE_N, _PROFILE_STEP)
    shape = np.zeros_like(k)
    shape[1:] = k[1:] ** (-slope / 2.0)
    if smooth > 0:
        shape *= np.sinc(k * smooth)
    h = np.fft.irfft(spec * shape, _PROFILE_N)
    return (h / h.std()).astype(np.float32)


def friction_force(times, speeds, forces, n_samples: int, rate: int = SAMPLE_RATE, roughness: float = 0.1,
                   profile: np.ndarray | None = None) -> np.ndarray:  # fmt: skip
    """Force (N per sample) of a contact dragged over a rough surface.

    ``times``, ``speeds`` (m/s along the surface) and ``forces`` (normal force, N) are the contact's
    track from the simulation. The contact reads the surface profile at the distance travelled,
    so pitch rises with speed; the push scales with the normal force and ``roughness``.
    """
    times, speeds, forces = (np.asarray(a, dtype=np.float64) for a in (times, speeds, forces))
    out = np.zeros(n_samples, dtype=np.float32)
    if len(times) == 0:
        return out
    profile = surface_profile() if profile is None else profile
    i0 = max(int(np.ceil(times[0] * rate)), 0)
    i1 = min(int(np.floor(times[-1] * rate)) + 1, n_samples)
    if i1 <= i0:
        return out
    t = np.arange(i0, i1) / rate
    v = np.interp(t, times, speeds)
    f = np.interp(t, times, forces)
    x = np.cumsum(v) / rate / _PROFILE_STEP
    j = np.floor(x).astype(np.int64)
    frac = (x - j).astype(np.float32)
    h = profile[j % _PROFILE_N] * (1 - frac) + profile[(j + 1) % _PROFILE_N] * frac
    env = np.ones(len(t))
    ramp = min(len(t) // 2, int(0.005 * rate))  # 5 ms fades: a slide starts and stops without a click
    if ramp > 0:
        env[:ramp] = np.linspace(0, 1, ramp)
        env[-ramp:] = np.linspace(1, 0, ramp)
    out[i0:i1] = (roughness * f * h * env).astype(np.float32)
    return out


def ring_time(model: ModalModel, db: float = 60.0) -> float:
    """Seconds until the slowest-decaying mode has dropped by ``db``."""
    if model.count == 0:
        return 0.0
    sigma = model.damping * model.omega
    return float(np.log(10 ** (db / 20.0)) / max(sigma.min(), 1e-6))

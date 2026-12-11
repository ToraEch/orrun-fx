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


# -- the kernel -----------------------------------------------------------------------


@wp.kernel
def _ring(
    coef_r: wp.array[wp.float64], coef_c: wp.array[wp.float64], weight: wp.array[wp.float64],
    hit_sample: wp.array[wp.int32], init0: wp.array2d[wp.float64], init1: wp.array2d[wp.float64],
    n_hits: int, n_samples: int, out: wp.array[wp.float32],
):  # fmt: skip
    k = wp.tid()
    a1 = wp.float64(2.0) * coef_c[k]  # 2 r cos(theta)
    a2 = coef_r[k] * coef_r[k]
    w = weight[k]
    y0 = wp.float64(0.0)  # q at the current sample
    y1 = wp.float64(0.0)  # q one sample earlier
    h = int(0)
    for n in range(n_samples):
        while h < n_hits and hit_sample[h] <= n:
            y0 = y0 + init0[h, k]
            y1 = y1 + init1[h, k]
            h = h + 1
        if wp.abs(y0) < wp.float64(1.0e-30) and wp.abs(y1) < wp.float64(1.0e-30):
            # decayed to nothing: the mode stays silent (and costs nothing) until the next hit
            y0 = wp.float64(0.0)
            y1 = wp.float64(0.0)
            continue
        wp.atomic_add(out, n, wp.float32(w * y0))
        y2 = a1 * y0 - a2 * y1
        y1 = y0
        y0 = y2


@dataclass
class Hit:
    time: float  # s
    amplitudes: np.ndarray  # (k,) initial modal velocities
    gain: float = 1.0  # e.g. 1/r for a listener at distance r (relative to the stem's reference distance)


def ring(model: ModalModel, hits: list[Hit], n_samples: int, rate: int = SAMPLE_RATE, distance: float = 1.0,
         device: str = "cpu") -> np.ndarray:  # fmt: skip
    """Pressure (Pa, float32, ``n_samples``) of ``model`` struck by ``hits``, heard at ``distance`` m."""
    K = model.count
    out = wp.zeros(max(n_samples, 1), dtype=wp.float32, device=device)
    hits = sorted((h for h in hits if 0.0 <= h.time < n_samples / rate), key=lambda h: h.time)
    if K == 0 or not hits or n_samples <= 0:
        return out.numpy()[:n_samples]
    T = 1.0 / rate
    w = model.omega
    xi = model.damping
    wd = w * np.sqrt(np.maximum(1.0 - xi**2, 1e-12))
    sigma = xi * w
    r = np.exp(-sigma * T)
    c = r * np.cos(wd * T)
    t = np.array([h.time for h in hits])
    n0 = np.ceil(t * rate - 1e-9).astype(np.int64)
    delta = n0 * T - t  # (H,) >= 0, time since the hit at sample n0

    def q(dt):  # free response per unit initial velocity, (H, K)
        dt = dt[:, None]
        return np.exp(-sigma * dt) * np.sin(wd * dt) / wd

    amp = np.stack([h.amplitudes * h.gain for h in hits])  # (H, K)
    init0 = amp * q(delta)
    init1 = amp * q(delta - T)
    weight = radiation_weights(model, distance)
    keep = n0 < n_samples
    dev = device
    wp.launch(
        _ring, K,
        [wp.array(r, dtype=wp.float64, device=dev), wp.array(c, dtype=wp.float64, device=dev),
         wp.array(weight, dtype=wp.float64, device=dev), wp.array(n0[keep].astype(np.int32), dtype=wp.int32, device=dev),
         wp.array(init0[keep], dtype=wp.float64, device=dev), wp.array(init1[keep], dtype=wp.float64, device=dev),
         int(keep.sum()), int(n_samples), out],
        device=dev,
    )  # fmt: skip
    return out.numpy()


def ring_time(model: ModalModel, db: float = 60.0) -> float:
    """Seconds until the slowest-decaying mode has dropped by ``db``."""
    if model.count == 0:
        return 0.0
    sigma = model.damping * model.omega
    return float(np.log(10 ** (db / 20.0)) / max(sigma.min(), 1e-6))

# SPDX-License-Identifier: GPL-3.0-or-later
"""Bake impulse responses of a set with Steam Audio.

For every (source, listener) pair the baker traces the scene's reflections (Steam Audio's ray tracer,
Embree when available), adds the direct sound (distance, air absorption, occlusion and transmission through
the tagged materials) and returns the response as Ambisonics plus ready decodes:

* ``mono``      omnidirectional pressure response (what a measurement mic would record)
* ``stereo``    a stereo decode facing the listener's ``ahead``
* ``binaural``  a headphone decode with Steam Audio's built-in HRTF
* ``ambix``     first-order Ambisonics, ACN / SN3D, rotated to the listener (for a DAW Ambisonics bus)

Convolve dry dialogue or foley with ``mono`` or ``stereo`` to place it in the set (``convolve``).
Steam Audio itself is Y up; conversion happens in ``steam`` and nowhere else.
"""

from __future__ import annotations

import ctypes as C
import math
import os
from dataclasses import dataclass, field

import numpy as np

from . import steam as S
from .geometry import AcousticScene, Endpoint, SceneError

FORMATS = ("mono", "stereo", "binaural", "ambix")
SQRT_4PI = math.sqrt(4.0 * math.pi)


@dataclass
class BakeSettings:
    sample_rate: int = 48_000
    duration: float | None = None  # seconds; None = from the Eyring estimate (see estimate.suggested_duration)
    order: int = 1  # Ambisonics order of the reflections (1 to 3)
    rays: int = 16_384
    bounces: int = 1024  # cheap: rays stop when the IR duration is used up
    diffuse_samples: int = 1024
    threads: int = 0  # 0 = every core
    frame_size: int = 1024
    occlusion_radius: float = 0.1  # metres; volumetric occlusion around each source
    occlusion_samples: int = 32
    transmission_rays: int = 4
    air_absorption: bool = True
    seed_note: str = "Steam Audio's ray tracer is stochastic: expect small run-to-run differences in the tail"

    def check(self) -> None:
        if not 8_000 <= self.sample_rate <= 192_000:
            raise SceneError("sample_rate must be between 8000 and 192000")
        if self.duration is not None and not 0.05 <= self.duration <= 30.0:
            raise SceneError("duration must be between 0.05 and 30 seconds")
        if not 1 <= self.order <= 3:
            raise SceneError("order must be 1, 2 or 3")
        if not 64 <= self.rays <= 1_000_000:
            raise SceneError("rays must be between 64 and 1,000,000")
        if not 1 <= self.bounces <= 4096:
            raise SceneError("bounces must be between 1 and 4096")
        if self.frame_size not in (256, 512, 1024, 2048):
            raise SceneError("frame_size must be 256, 512, 1024 or 2048")
        if not 1 <= self.diffuse_samples <= 65_536:
            raise SceneError("diffuse_samples must be between 1 and 65536")


@dataclass
class ImpulseResponse:
    source: str
    listener: str
    sample_rate: int
    ambisonic: np.ndarray  # (channels, samples) world frame, orthonormal SH (Steam Audio's native)
    direct: dict = field(default_factory=dict)
    decodes: dict = field(default_factory=dict)  # format -> (channels, samples) float32

    @property
    def mono(self) -> np.ndarray:
        return self.ambisonic[0] * SQRT_4PI


class Baker:
    """Holds a Steam Audio context, scene and simulator for one acoustic scene."""

    def __init__(self, scene: AcousticScene, settings: BakeSettings | None = None):
        self.settings = settings or BakeSettings()
        self.settings.check()
        if not len(scene.triangles):
            raise SceneError("the scene has no geometry")
        if self.settings.duration is None:
            from .estimate import suggested_duration

            self.settings.duration = suggested_duration(scene)
        self.scene = scene
        self.L = S.lib()
        self._handles: list[tuple[str, C.c_void_p]] = []
        self._keep: list = []
        self._build()

    # -- lifetime -----------------------------------------------------------------------------------------------
    def _own(self, release: str, h: C.c_void_p) -> C.c_void_p:
        self._handles.append((release, h))
        return h

    def close(self) -> None:
        for release, h in reversed(self._handles):
            if h:
                getattr(self.L, release)(C.byref(h))
        self._handles.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -- setup --------------------------------------------------------------------------------------------------
    def _build(self) -> None:
        L, st = self.L, self.settings
        self.ctx = C.c_void_p()
        S.check(L.iplContextCreate(C.byref(S.ContextSettings(version=_version())), C.byref(self.ctx)), "context")
        self._own("iplContextRelease", self.ctx)

        self.scene_type = S.SCENE_DEFAULT
        self.embree = C.c_void_p()
        if os.environ.get("ORRUNFX_STEAM_NO_EMBREE") != "1" and L.iplEmbreeDeviceCreate(self.ctx, None, C.byref(self.embree)) == 0:
            self._own("iplEmbreeDeviceRelease", self.embree)
            self.scene_type = S.SCENE_EMBREE
        ss = S.SceneSettings(type=self.scene_type, embreeDevice=self.embree if self.scene_type == S.SCENE_EMBREE else None)
        self.ipl_scene = C.c_void_p()
        S.check(L.iplSceneCreate(self.ctx, C.byref(ss), C.byref(self.ipl_scene)), "scene")
        self._own("iplSceneRelease", self.ipl_scene)

        mats, self.material_report = self.scene.resolve()
        v = self.scene.vertices
        verts = (S.Vec3 * len(v))(*[S.Vec3(float(x), float(z), -float(y)) for x, y, z in v])
        tris = (S.Triangle * len(self.scene.triangles))()
        np.ctypeslib.as_array(tris).view(np.int32).reshape(-1, 3)[:] = self.scene.triangles
        midx = (S.i32 * len(self.scene.label_index))()
        np.ctypeslib.as_array(midx)[:] = self.scene.label_index
        imats = (S.Material * max(1, len(mats)))(*[S.Material((S.f32 * 3)(*m.absorption), m.scattering,
                                                               (S.f32 * 3)(*m.transmission)) for m in mats])
        self._keep += [verts, tris, midx, imats]
        ms = S.StaticMeshSettings(len(v), len(self.scene.triangles), len(mats), verts, tris, midx, imats)
        self.mesh = C.c_void_p()
        S.check(L.iplStaticMeshCreate(self.ipl_scene, C.byref(ms), C.byref(self.mesh)), "static mesh")
        self._own("iplStaticMeshRelease", self.mesh)
        L.iplStaticMeshAdd(self.mesh, self.ipl_scene)
        L.iplSceneCommit(self.ipl_scene)

        self.audio = S.AudioSettings(st.sample_rate, st.frame_size)
        self.channels = (st.order + 1) ** 2
        self.ir_size = int(math.ceil(st.duration * st.sample_rate))
        sim = S.SimulationSettings(
            flags=S.SIM_DIRECT | S.SIM_REFLECTIONS, sceneType=self.scene_type, reflectionType=S.REFLECTION_CONVOLUTION,
            maxNumOcclusionSamples=max(1, st.occlusion_samples), maxNumRays=st.rays,
            numDiffuseSamples=st.diffuse_samples, maxDuration=st.duration, maxOrder=st.order,
            maxNumSources=max(1, len(self.scene.sources)), numThreads=st.threads or (os.cpu_count() or 1),
            samplingRate=st.sample_rate, frameSize=st.frame_size)
        self.sim = C.c_void_p()
        S.check(L.iplSimulatorCreate(self.ctx, C.byref(sim), C.byref(self.sim)), "simulator")
        self._own("iplSimulatorRelease", self.sim)
        L.iplSimulatorSetScene(self.sim, self.ipl_scene)
        L.iplSimulatorCommit(self.sim)

        self.hrtf = C.c_void_p()
        hs = S.HRTFSettings(type=0, volume=1.0, normType=0)
        S.check(L.iplHRTFCreate(self.ctx, C.byref(self.audio), C.byref(hs), C.byref(self.hrtf)), "HRTF")
        self._own("iplHRTFRelease", self.hrtf)

    # -- baking -------------------------------------------------------------------------------------------------
    def bake(self, sources: list[str] | None = None, listeners: list[str] | None = None,
             formats: tuple[str, ...] = ("mono", "stereo")) -> list[ImpulseResponse]:
        """Impulse responses for every named source x listener (all of them by default)."""
        bad = sorted(set(formats) - set(FORMATS))
        if bad:
            raise SceneError(f"unknown formats {bad}; choose from {list(FORMATS)}")
        srcs = [self.scene.endpoint(n) for n in sources] if sources else list(self.scene.sources)
        lis = [self.scene.endpoint(n) for n in listeners] if listeners else list(self.scene.listeners)
        if not srcs or not lis:
            raise SceneError("the scene needs at least one source and one listener")
        out = []
        for listener in lis:
            out += self._bake_listener(listener, srcs, formats)
        return out

    def _bake_listener(self, listener: Endpoint, srcs: list[Endpoint], formats) -> list[ImpulseResponse]:
        L, st = self.L, self.settings
        flags = S.SIM_DIRECT | S.SIM_REFLECTIONS
        handles = []
        try:
            for src in srcs:
                h = C.c_void_p()
                S.check(L.iplSourceCreate(self.sim, C.byref(S.i32(flags)), C.byref(h)), "source")
                handles.append(h)
                L.iplSourceAdd(h, self.sim)
                inp = S.SimulationInputs()
                inp.flags = flags
                inp.directFlags = (S.DIRECT_DISTANCE | S.DIRECT_OCCLUSION | S.DIRECT_TRANSMISSION
                                   | (S.DIRECT_AIR if st.air_absorption else 0))
                inp.source = S.coord_space(src.position, src.ahead, src.up)
                inp.distanceAttenuationModel.type = 0
                inp.airAbsorptionModel.type = 0
                inp.occlusionType = S.OCCLUSION_VOLUMETRIC
                inp.occlusionRadius = st.occlusion_radius
                inp.numOcclusionSamples = st.occlusion_samples
                inp.reverbScale = (S.f32 * 3)(1.0, 1.0, 1.0)
                inp.numTransmissionRays = st.transmission_rays
                L.iplSourceSetInputs(h, flags, C.byref(inp))
            L.iplSimulatorCommit(self.sim)
            shared = S.SharedInputs(listener=S.coord_space(listener.position, listener.ahead, listener.up),
                                    numRays=st.rays, numBounces=st.bounces, duration=st.duration, order=st.order,
                                    irradianceMinDistance=1.0)
            L.iplSimulatorSetSharedInputs(self.sim, flags, C.byref(shared))
            L.iplSimulatorRunDirect(self.sim)
            L.iplSimulatorRunReflections(self.sim)
            results = []
            for src, h in zip(srcs, handles, strict=True):
                outs = S.SimulationOutputs()
                L.iplSourceGetOutputs(h, flags, C.byref(outs))
                refl = self._render_reflections(outs.reflections)
                direct = self._direct(src, listener, outs.direct)
                amb = causal(refl, direct["delay_s"] * st.sample_rate, st.sample_rate)
                amb[:, : direct["ambisonic"].shape[1]] += direct.pop("ambisonic")
                ir = ImpulseResponse(src.name, listener.name, st.sample_rate, amb, direct)
                for fmt in formats:
                    ir.decodes[fmt] = self._decode(amb, listener, fmt)
                results.append(ir)
            return results
        finally:
            for h in handles:
                L.iplSourceRemove(h, self.sim)
                L.iplSourceRelease(C.byref(h))
            L.iplSimulatorCommit(self.sim)

    def _frames(self, n: int) -> int:
        return int(math.ceil(n / self.settings.frame_size))

    def _render_reflections(self, params: S.ReflectionEffectParams) -> np.ndarray:
        """Run Steam Audio's convolution reflection effect on a unit impulse: the reflections IR."""
        L, fs = self.L, self.settings.frame_size
        eff = C.c_void_p()
        es = S.ReflectionEffectSettings(S.REFLECTION_CONVOLUTION, self.ir_size, self.channels)
        S.check(L.iplReflectionEffectCreate(self.ctx, C.byref(self.audio), C.byref(es), C.byref(eff)), "reflection effect")
        try:
            p = S.ReflectionEffectParams()
            C.memmove(C.byref(p), C.byref(params), C.sizeof(p))
            p.type, p.numChannels, p.irSize = S.REFLECTION_CONVOLUTION, self.channels, self.ir_size
            inb, outb = S.AudioBuf(1, fs), S.AudioBuf(self.channels, fs)
            L.iplReflectionEffectApply(eff, C.byref(p), inb.ref, outb.ref, None)  # prime: no crossfade from silence
            n = self._frames(self.ir_size) + 1
            out = np.zeros((self.channels, n * fs), np.float32)
            for k in range(n):
                inb.array[:] = 0.0
                if k == 0:
                    inb.array[0, 0] = 1.0
                L.iplReflectionEffectApply(eff, C.byref(p), inb.ref, outb.ref, None)
                out[:, k * fs:(k + 1) * fs] = outb.array
            return out[:, : self.ir_size].astype(np.float64)
        finally:
            L.iplReflectionEffectRelease(C.byref(eff))

    def _sh(self, direction_world) -> np.ndarray:
        """Orthonormal real SH coefficients (Steam Audio's ACN basis) for a world direction (Z up)."""
        L, fs = self.L, self.settings.frame_size
        eff = C.c_void_p()
        S.check(L.iplAmbisonicsEncodeEffectCreate(self.ctx, C.byref(self.audio),
                                                  C.byref(S.AmbisonicsEncodeEffectSettings(self.settings.order)),
                                                  C.byref(eff)), "encode effect")
        try:
            inb, outb = S.AudioBuf(1, fs), S.AudioBuf(self.channels, fs)
            inb.array[:] = 1.0
            prm = S.AmbisonicsEncodeEffectParams(S.to_steam(direction_world), self.settings.order)
            for _ in range(2):  # the first frame glides from the default direction
                L.iplAmbisonicsEncodeEffectApply(eff, C.byref(prm), inb.ref, outb.ref)
            return outb.array[:, -1].astype(np.float64)
        finally:
            L.iplAmbisonicsEncodeEffectRelease(C.byref(eff))

    def _direct(self, src: Endpoint, lis: Endpoint, d: S.DirectEffectParams) -> dict:
        st = self.settings
        vec = np.subtract(src.position, lis.position)
        dist = float(np.linalg.norm(vec))
        from .estimate import SPEED_OF_SOUND

        occl = float(d.occlusion)
        trans = np.array(d.transmission[:], float)
        air = np.array(d.airAbsorption[:], float) if st.air_absorption else np.ones(3)
        gains = float(d.distanceAttenuation) * air * (occl + (1.0 - occl) * trans)
        delay = dist / SPEED_OF_SOUND * st.sample_rate
        fir = band_impulse(gains, delay, st.sample_rate, self.ir_size)
        sh = self._sh(vec if dist > 1e-6 else (0.0, 1.0, 0.0))
        return {"distance_m": dist, "delay_s": dist / SPEED_OF_SOUND, "distance_attenuation": float(d.distanceAttenuation),
                "occlusion": occl, "transmission": trans.tolist(), "air_absorption": air.tolist(),
                "band_gains": gains.tolist(), "ambisonic": sh[:, None] * fir[None, :]}

    def _decode(self, amb: np.ndarray, lis: Endpoint, fmt: str) -> np.ndarray:
        if fmt == "mono":
            return (amb[0] * SQRT_4PI).astype(np.float32)[None, :]
        if fmt == "ambix":
            return ambix_foa(amb, lis).astype(np.float32)
        L, fs = self.L, self.settings.frame_size
        order = self.settings.order
        layout = S.SpeakerLayout(S.SPEAKERS_STEREO, 2, None)
        eff = C.c_void_p()
        es = S.AmbisonicsDecodeEffectSettings(layout, self.hrtf, order)
        S.check(L.iplAmbisonicsDecodeEffectCreate(self.ctx, C.byref(self.audio), C.byref(es), C.byref(eff)), "decode")
        try:
            prm = S.AmbisonicsDecodeEffectParams(order, self.hrtf, S.coord_space(lis.position, lis.ahead, lis.up),
                                                 1 if fmt == "binaural" else 0)
            inb, outb = S.AudioBuf(self.channels, fs), S.AudioBuf(2, fs)
            L.iplAmbisonicsDecodeEffectApply(eff, C.byref(prm), inb.ref, outb.ref)  # prime
            n = self._frames(amb.shape[1]) + 1  # one extra frame for the HRTF tail
            out = np.zeros((2, n * fs), np.float32)
            for k in range(n):
                chunk = amb[:, k * fs:(k + 1) * fs]
                inb.array[:] = 0.0
                inb.array[:, : chunk.shape[1]] = chunk
                L.iplAmbisonicsDecodeEffectApply(eff, C.byref(prm), inb.ref, outb.ref)
                out[:, k * fs:(k + 1) * fs] = outb.array
            return out[:, : amb.shape[1]]
        finally:
            L.iplAmbisonicsDecodeEffectRelease(C.byref(eff))


def causal(refl: np.ndarray, direct_sample: float, sample_rate: int, ramp_ms: float = 1.0) -> np.ndarray:
    """No reflection can arrive before the direct sound. Steam Audio builds reflections from an energy
    histogram (about 10 ms bins), which smears some energy ahead of the direct arrival; silence it, with a
    short fade-in so the cut does not click."""
    n0 = int(math.floor(direct_sample))
    if n0 <= 0:
        return refl
    out = refl.copy()
    ramp = max(1, int(ramp_ms * sample_rate / 1000))
    out[:, : min(n0, out.shape[1])] = 0.0
    seg = out[:, n0:n0 + ramp]
    seg *= np.linspace(0.0, 1.0, ramp, endpoint=False)[: seg.shape[1]]
    return out


def _version() -> int:
    a, b, c = S.VERSION
    return (a << 16) | (b << 8) | c


def band_impulse(gains, delay_samples: float, sample_rate: int, length: int, taps: int = 255) -> np.ndarray:
    """A linear-phase impulse with Steam Audio's 3-band gains, centred on a fractional delay."""
    gains = np.asarray(gains, float)
    out = np.zeros(length)
    if not np.all(np.isfinite(gains)) or delay_samples >= length:
        return out
    n = np.arange(taps) - (taps - 1) / 2.0
    frac = delay_samples - math.floor(delay_samples)
    t = n - frac
    nyq = sample_rate / 2.0
    lo, hi = (min(S.BAND_EDGES[0] / nyq, 0.99), min(S.BAND_EDGES[1] / nyq, 0.995))
    win = np.hanning(taps + 2)[1:-1]
    low = lo * np.sinc(lo * t)
    mid = hi * np.sinc(hi * t) - low
    full = np.sinc(t)
    high = full - hi * np.sinc(hi * t)
    h = (gains[0] * low + gains[1] * mid + gains[2] * high) * win
    start = math.floor(delay_samples) - (taps - 1) // 2
    a, b = max(0, start), min(length, start + taps)
    if b > a:
        out[a:b] = h[a - start:b - start]
    return out


def ambix_foa(amb: np.ndarray, lis: Endpoint) -> np.ndarray:
    """First-order ambiX (ACN W, Y, Z, X; SN3D) relative to the listener, from world-frame orthonormal SH.

    Steam Audio's first-order channels are (W, left, up, front) in its own frame; in Orrun FX world axes
    front is +Y, left is -X and up is +Z. Rotating to the listener means projecting onto its axes.
    """
    w = amb[0] * SQRT_4PI
    vec = amb[1:4] * SQRT_4PI / math.sqrt(3.0)  # N3D l=1 -> SN3D
    # world components (x, y, z) of the l=1 vector: left = -x, up = z, front = y
    world = np.stack([-vec[0], vec[2], vec[1]])
    a = np.asarray(lis.ahead, float)
    a /= np.linalg.norm(a)
    u = np.asarray(lis.up, float)
    r = np.cross(a, u)
    if np.linalg.norm(r) < 1e-9:
        r = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
    r /= np.linalg.norm(r)
    u = np.cross(r, a)
    X, Y, Z = a @ world, (-r) @ world, u @ world  # front, left, up of the listener
    return np.stack([w, Y, Z, X])


def convolve(dry: np.ndarray, ir: np.ndarray, wet: float = 1.0, dry_mix: float = 0.0) -> np.ndarray:
    """Place a dry recording in the set: dry (samples,) or (channels, samples) convolved with an IR
    (channels, samples). A mono dry with a stereo IR gives stereo."""
    from scipy.signal import fftconvolve

    dry = np.atleast_2d(np.asarray(dry, float))
    ir = np.atleast_2d(np.asarray(ir, float))
    if dry.shape[0] not in (1, ir.shape[0]) and ir.shape[0] != 1:
        raise ValueError(f"cannot convolve {dry.shape[0]} channels with a {ir.shape[0]}-channel IR")
    ch = max(dry.shape[0], ir.shape[0])
    n = dry.shape[1] + ir.shape[1] - 1
    out = np.zeros((ch, n))
    for c in range(ch):
        out[c] = wet * fftconvolve(dry[min(c, dry.shape[0] - 1)], ir[min(c, ir.shape[0] - 1)])
        out[c, : dry.shape[1]] += dry_mix * dry[min(c, dry.shape[0] - 1)]
    return out

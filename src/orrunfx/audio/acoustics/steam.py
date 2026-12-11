# SPDX-License-Identifier: GPL-3.0-or-later
"""A small ctypes binding to Steam Audio (Valve, Apache 2.0), enough to bake impulse responses.

Steam Audio is not bundled: ``fetch()`` (or ``orrunfx-audio fetch-steam-audio``) downloads the pinned
release from GitHub into ``~/.orrunfx/steamaudio``, and ``ORRUNFX_PHONON`` can point at a library
elsewhere. Only the calls the acoustics baker needs are bound, and the struct layouts follow
``phonon.h`` of the pinned version exactly (checked by ``tests/audio/test_steam.py``).

Coordinates: Orrun FX is Z up, X right, Y forward. Steam Audio is Y up, X right, -Z forward, so a point
(x, y, z) here is (x, z, -y) there (a rotation, so triangle winding is kept).
"""

from __future__ import annotations

import ctypes as C
import hashlib
import os
import platform
import sys
import urllib.request
import zipfile
from pathlib import Path

VERSION = (4, 8, 1)
VERSION_STR = ".".join(map(str, VERSION))
URL = f"https://github.com/ValveSoftware/steam-audio/releases/download/v{VERSION_STR}/steamaudio_{VERSION_STR}.zip"
SHA256 = "4a0aa5ec1176f38f0b0993a37c2259d9e86f27e22d5e24f83ec4c3cb9a1d5449"  # of the release zip, checked on download
NUM_BANDS = 3
BAND_CENTRES = (400.0, 2500.0, 15000.0)  # Hz, Steam Audio's three bands
BAND_EDGES = (800.0, 8000.0)  # Hz, where one band hands over to the next

# --- types --------------------------------------------------------------------------------------------------------
f32, i32, u32, vp = C.c_float, C.c_int32, C.c_uint32, C.c_void_p
Handle = C.c_void_p


class Vec3(C.Structure):
    _fields_ = [("x", f32), ("y", f32), ("z", f32)]


class CoordSpace(C.Structure):
    _fields_ = [("right", Vec3), ("up", Vec3), ("ahead", Vec3), ("origin", Vec3)]


class ContextSettings(C.Structure):
    _fields_ = [("version", u32), ("logCallback", vp), ("allocateCallback", vp), ("freeCallback", vp),
                ("simdLevel", i32), ("flags", i32)]


class SceneSettings(C.Structure):
    _fields_ = [("type", i32), ("closestHitCallback", vp), ("anyHitCallback", vp), ("batchedClosestHitCallback", vp),
                ("batchedAnyHitCallback", vp), ("userData", vp), ("embreeDevice", vp), ("radeonRaysDevice", vp)]


class Triangle(C.Structure):
    _fields_ = [("indices", i32 * 3)]


class Material(C.Structure):
    _fields_ = [("absorption", f32 * NUM_BANDS), ("scattering", f32), ("transmission", f32 * NUM_BANDS)]


class StaticMeshSettings(C.Structure):
    _fields_ = [("numVertices", i32), ("numTriangles", i32), ("numMaterials", i32), ("vertices", C.POINTER(Vec3)),
                ("triangles", C.POINTER(Triangle)), ("materialIndices", C.POINTER(i32)),
                ("materials", C.POINTER(Material))]


class SimulationSettings(C.Structure):
    _fields_ = [("flags", i32), ("sceneType", i32), ("reflectionType", i32), ("maxNumOcclusionSamples", i32),
                ("maxNumRays", i32), ("numDiffuseSamples", i32), ("maxDuration", f32), ("maxOrder", i32),
                ("maxNumSources", i32), ("numThreads", i32), ("rayBatchSize", i32), ("numVisSamples", i32),
                ("samplingRate", i32), ("frameSize", i32), ("openCLDevice", vp), ("radeonRaysDevice", vp),
                ("tanDevice", vp)]


class DistanceAttenuationModel(C.Structure):
    _fields_ = [("type", i32), ("minDistance", f32), ("callback", vp), ("userData", vp), ("dirty", i32)]


class AirAbsorptionModel(C.Structure):
    _fields_ = [("type", i32), ("coefficients", f32 * NUM_BANDS), ("callback", vp), ("userData", vp), ("dirty", i32)]


class Directivity(C.Structure):
    _fields_ = [("dipoleWeight", f32), ("dipolePower", f32), ("callback", vp), ("userData", vp)]


class Sphere(C.Structure):
    _fields_ = [("center", Vec3), ("radius", f32)]


class BakedDataIdentifier(C.Structure):
    _fields_ = [("type", i32), ("variation", i32), ("endpointInfluence", Sphere)]


class SimulationInputs(C.Structure):
    _fields_ = [("flags", i32), ("directFlags", i32), ("source", CoordSpace),
                ("distanceAttenuationModel", DistanceAttenuationModel), ("airAbsorptionModel", AirAbsorptionModel),
                ("directivity", Directivity), ("occlusionType", i32), ("occlusionRadius", f32),
                ("numOcclusionSamples", i32), ("reverbScale", f32 * NUM_BANDS), ("hybridReverbTransitionTime", f32),
                ("hybridReverbOverlapPercent", f32), ("baked", i32), ("bakedDataIdentifier", BakedDataIdentifier),
                ("pathingProbes", vp), ("visRadius", f32), ("visThreshold", f32), ("visRange", f32),
                ("pathingOrder", i32), ("enableValidation", i32), ("findAlternatePaths", i32),
                ("numTransmissionRays", i32), ("deviationModel", vp)]


class SharedInputs(C.Structure):
    _fields_ = [("listener", CoordSpace), ("numRays", i32), ("numBounces", i32), ("duration", f32), ("order", i32),
                ("irradianceMinDistance", f32), ("pathingVisCallback", vp), ("pathingUserData", vp)]


class DirectEffectParams(C.Structure):
    _fields_ = [("flags", i32), ("transmissionType", i32), ("distanceAttenuation", f32),
                ("airAbsorption", f32 * NUM_BANDS), ("directivity", f32), ("occlusion", f32),
                ("transmission", f32 * NUM_BANDS)]


class ReflectionEffectParams(C.Structure):
    _fields_ = [("type", i32), ("ir", vp), ("reverbTimes", f32 * NUM_BANDS), ("eq", f32 * NUM_BANDS),
                ("delay", i32), ("numChannels", i32), ("irSize", i32), ("tanDevice", vp), ("tanSlot", i32)]


class PathEffectParams(C.Structure):
    _fields_ = [("eqCoeffs", f32 * NUM_BANDS), ("shCoeffs", vp), ("order", i32), ("binaural", i32), ("hrtf", vp),
                ("listener", CoordSpace), ("normalizeEQ", i32)]


class SimulationOutputs(C.Structure):
    _fields_ = [("direct", DirectEffectParams), ("reflections", ReflectionEffectParams), ("pathing", PathEffectParams)]


class AudioSettings(C.Structure):
    _fields_ = [("samplingRate", i32), ("frameSize", i32)]


class AudioBuffer(C.Structure):
    _fields_ = [("numChannels", i32), ("numSamples", i32), ("data", C.POINTER(C.POINTER(f32)))]


class ReflectionEffectSettings(C.Structure):
    _fields_ = [("type", i32), ("irSize", i32), ("numChannels", i32)]


class SpeakerLayout(C.Structure):
    _fields_ = [("type", i32), ("numSpeakers", i32), ("speakers", vp)]


class HRTFSettings(C.Structure):
    _fields_ = [("type", i32), ("sofaFileName", C.c_char_p), ("sofaData", vp), ("sofaDataSize", C.c_int),
                ("volume", f32), ("normType", i32)]


class AmbisonicsDecodeEffectSettings(C.Structure):
    _fields_ = [("speakerLayout", SpeakerLayout), ("hrtf", vp), ("maxOrder", i32)]


class AmbisonicsDecodeEffectParams(C.Structure):
    _fields_ = [("order", i32), ("hrtf", vp), ("orientation", CoordSpace), ("binaural", i32)]


class AmbisonicsEncodeEffectSettings(C.Structure):
    _fields_ = [("maxOrder", i32)]


class AmbisonicsEncodeEffectParams(C.Structure):
    _fields_ = [("direction", Vec3), ("order", i32)]


class AmbisonicsRotationEffectSettings(C.Structure):
    _fields_ = [("maxOrder", i32)]


class AmbisonicsRotationEffectParams(C.Structure):
    _fields_ = [("orientation", CoordSpace), ("order", i32)]


# enums
SCENE_DEFAULT, SCENE_EMBREE = 0, 1
SIM_DIRECT, SIM_REFLECTIONS = 1, 2
REFLECTION_CONVOLUTION = 0
DIRECT_DISTANCE, DIRECT_AIR, DIRECT_DIRECTIVITY, DIRECT_OCCLUSION, DIRECT_TRANSMISSION = 1, 2, 4, 8, 16
OCCLUSION_VOLUMETRIC = 1
SPEAKERS_MONO, SPEAKERS_STEREO = 0, 1
AMBI_N3D, AMBI_SN3D = 0, 1


class SteamAudioError(RuntimeError):
    pass


# --- finding and fetching the library ------------------------------------------------------------------------------
def _platform_dir() -> tuple[str, str]:
    m = platform.machine().lower()
    if sys.platform.startswith("win"):
        return "windows-x64", "phonon.dll"
    if sys.platform == "darwin":
        return "osx", "libphonon.dylib"
    if m in ("aarch64", "arm64"):
        raise SteamAudioError("Steam Audio ships no Linux ARM library")
    return "linux-x64", "libphonon.so"


def home() -> Path:
    return Path(os.environ.get("ORRUNFX_STEAMAUDIO_HOME", Path.home() / ".orrunfx" / "steamaudio")) / VERSION_STR


def library_path() -> Path | None:
    """Where the Steam Audio library is, or None when it is not installed."""
    env = os.environ.get("ORRUNFX_PHONON")
    if env:
        return Path(env) if Path(env).is_file() else None
    sub, name = _platform_dir()
    p = home() / "lib" / sub / name
    return p if p.is_file() else None


def available() -> bool:
    try:
        return library_path() is not None
    except SteamAudioError:
        return False


def fetch(url: str = URL, sha256: str | None = SHA256, force: bool = False) -> Path:
    """Download the pinned Steam Audio release and unpack this platform's library. Returns its path."""
    existing = None if force else library_path()
    if existing:
        return existing
    sub, name = _platform_dir()
    dest = home()
    dest.mkdir(parents=True, exist_ok=True)
    zpath = dest / "steamaudio.zip"
    with urllib.request.urlopen(url, timeout=600) as r, open(zpath, "wb") as f:  # noqa: S310 (fixed https URL)
        while chunk := r.read(1 << 20):
            f.write(chunk)
    digest = hashlib.sha256(zpath.read_bytes()).hexdigest()
    if sha256 and digest != sha256:
        zpath.unlink()
        raise SteamAudioError(f"Steam Audio download has sha256 {digest}, expected {sha256}")
    with zipfile.ZipFile(zpath) as z:
        wanted = [n for n in z.namelist() if f"/lib/{sub}/" in n or n.endswith(("LICENSE.md", "THIRDPARTY.md"))]
        for n in wanted:
            rel = n.split("steamaudio/", 1)[-1]
            if not rel or rel.endswith("/"):
                continue
            out = dest / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(z.read(n))
    zpath.unlink()
    p = dest / "lib" / sub / name
    if not p.is_file():
        raise SteamAudioError(f"the Steam Audio archive has no {sub}/{name}")
    return p


# --- the library --------------------------------------------------------------------------------------------------
_LIB = None


def _bind(lib) -> None:
    P = C.POINTER

    def fn(name, res, *args):
        f = getattr(lib, name)
        f.restype, f.argtypes = res, list(args)

    H, PH = Handle, P(Handle)
    fn("iplContextCreate", i32, P(ContextSettings), PH)
    fn("iplContextRelease", None, PH)
    fn("iplEmbreeDeviceCreate", i32, H, vp, PH)
    fn("iplEmbreeDeviceRelease", None, PH)
    fn("iplSceneCreate", i32, H, P(SceneSettings), PH)
    fn("iplSceneRelease", None, PH)
    fn("iplSceneCommit", None, H)
    fn("iplStaticMeshCreate", i32, H, P(StaticMeshSettings), PH)
    fn("iplStaticMeshRelease", None, PH)
    fn("iplStaticMeshAdd", None, H, H)
    fn("iplSimulatorCreate", i32, H, P(SimulationSettings), PH)
    fn("iplSimulatorRelease", None, PH)
    fn("iplSimulatorSetScene", None, H, H)
    fn("iplSimulatorCommit", None, H)
    fn("iplSimulatorSetSharedInputs", None, H, i32, P(SharedInputs))
    fn("iplSimulatorRunDirect", None, H)
    fn("iplSimulatorRunReflections", None, H)
    fn("iplSourceCreate", i32, H, P(i32), PH)
    fn("iplSourceRelease", None, PH)
    fn("iplSourceAdd", None, H, H)
    fn("iplSourceRemove", None, H, H)
    fn("iplSourceSetInputs", None, H, i32, P(SimulationInputs))
    fn("iplSourceGetOutputs", None, H, i32, P(SimulationOutputs))
    fn("iplReflectionEffectCreate", i32, H, P(AudioSettings), P(ReflectionEffectSettings), PH)
    fn("iplReflectionEffectRelease", None, PH)
    fn("iplReflectionEffectApply", i32, H, P(ReflectionEffectParams), P(AudioBuffer), P(AudioBuffer), H)
    fn("iplHRTFCreate", i32, H, P(AudioSettings), P(HRTFSettings), PH)
    fn("iplHRTFRelease", None, PH)
    fn("iplAmbisonicsDecodeEffectCreate", i32, H, P(AudioSettings), P(AmbisonicsDecodeEffectSettings), PH)
    fn("iplAmbisonicsDecodeEffectRelease", None, PH)
    fn("iplAmbisonicsDecodeEffectApply", i32, H, P(AmbisonicsDecodeEffectParams), P(AudioBuffer), P(AudioBuffer))
    fn("iplAmbisonicsEncodeEffectCreate", i32, H, P(AudioSettings), P(AmbisonicsEncodeEffectSettings), PH)
    fn("iplAmbisonicsEncodeEffectRelease", None, PH)
    fn("iplAmbisonicsEncodeEffectApply", i32, H, P(AmbisonicsEncodeEffectParams), P(AudioBuffer), P(AudioBuffer))
    fn("iplAmbisonicsRotationEffectCreate", i32, H, P(AudioSettings), P(AmbisonicsRotationEffectSettings), PH)
    fn("iplAmbisonicsRotationEffectRelease", None, PH)
    fn("iplAmbisonicsRotationEffectApply", i32, H, P(AmbisonicsRotationEffectParams), P(AudioBuffer),
       P(AudioBuffer))


def lib():
    """The loaded Steam Audio library (raises SteamAudioError when it is not installed)."""
    global _LIB
    if _LIB is None:
        path = library_path()
        if path is None:
            raise SteamAudioError("Steam Audio is not installed: run `orrunfx-audio fetch-steam-audio` "
                                  "or set ORRUNFX_PHONON to phonon.dll / libphonon.so")
        loader = C.WinDLL if sys.platform.startswith("win") else C.CDLL  # IPLCALL is __stdcall on Windows
        if sys.platform.startswith("win"):
            os.add_dll_directory(str(path.parent))
        L = loader(str(path))
        _bind(L)
        _LIB = L
    return _LIB


def check(err: int, what: str) -> None:
    if err != 0:
        raise SteamAudioError(f"Steam Audio {what} failed (status {err})")


def to_steam(p) -> Vec3:
    """An Orrun FX (Z up) point or direction as a Steam Audio (Y up, -Z ahead) vector."""
    return Vec3(float(p[0]), float(p[2]), -float(p[1]))


def coord_space(origin, ahead, up) -> CoordSpace:
    """A Steam Audio frame from an Orrun FX origin, forward and up vector (made orthonormal here)."""
    import numpy as np

    a = np.asarray(ahead, float)
    u = np.asarray(up, float)
    a = a / np.linalg.norm(a)
    r = np.cross(a, u)
    if np.linalg.norm(r) < 1e-6:  # up parallel to ahead: pick any perpendicular
        r = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
    r /= np.linalg.norm(r)
    u = np.cross(r, a)
    return CoordSpace(to_steam(r), to_steam(u), to_steam(a), to_steam(origin))


class AudioBuf:
    """A deinterleaved float32 buffer that Steam Audio can read and write."""

    def __init__(self, channels: int, samples: int):
        import numpy as np

        self.array = np.zeros((channels, samples), dtype=np.float32)
        self._rows = (C.POINTER(f32) * channels)(*[self.array[c].ctypes.data_as(C.POINTER(f32))
                                                    for c in range(channels)])
        self.struct = AudioBuffer(channels, samples, C.cast(self._rows, C.POINTER(C.POINTER(f32))))

    @property
    def ref(self):
        return C.byref(self.struct)

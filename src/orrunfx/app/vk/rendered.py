# SPDX-License-Identifier: GPL-3.0-or-later
"""Rendered: Orrun Render's real-time path tracing in the Vulkan viewport (``orrunrender.slang.SlangViewport``:
FR4 light caches on brick facings, a cached 1-spp frame and the denoiser while the view moves, converging when it
is still; FR5 brick levels of detail by footprint and a frame-time budget).

The scene handed to the renderer is built from what the viewport shows: the displayed field node's brick store
(its full bake, read as the renderer's ``BrickSet`` without a copy of the distances) in the display colour, the
scene's Look (lamps and world) and the viewport's camera.
A field made only of textured imports (Field Import, moved or joined: ``import_nodes.textured_parts``) is drawn
from the imported stores themselves, with their surface tiles (colour, roughness + metal, occlusion, normals).
The renderer is made again when the store changes (a new bake), and only re-cameraed when the view moves.

Textures (preference ``render.textures``): "auto" keeps texel tiles until a scene's tiles pass the texture budget,
then the largest stores with a baked neural model go neural; stores the renderer wants neural but finds no model
for are baked in the background (:class:`NtcBaker`, on its own device) and the view is made again when one is
ready (one baker for the app, each bake in its own process). "full" never goes neural; "neural" bakes every
textured store first.

``register()`` makes the Rendered button appear (``view_modes.register_renderer``); ``make_viewport`` calls it when
the Vulkan viewport is the app's view.
"""

from __future__ import annotations

import math
import sys
import time

import numpy as np

from ...render.orrun import brickset_from_store, tile_channels, volume_grids  # noqa: F401 - Rendered's and the bakes' reader

FILM_SETTLE_S = 0.3  # a changed shot (frame, visibility, Look) waits this long before the film preview's rebuild
STILL_FRAMES = 256  # frames a still view keeps converging before the viewport stops asking for more
GAS_SETTLE_S = 0.4  # new gas frames this close together (playback) keep the traced scene; it takes the gas once still


def scene_camera(camera, width: int, height: int):
    """The renderer's camera for the viewport's orbit camera (its fov is vertical; the renderer's horizontal)."""
    from orrunrender.scene import Camera

    eye = np.asarray(camera.eye(), float)
    hfov = 2.0 * math.atan(math.tan(0.5 * camera.fov) * width / max(1, height))
    return Camera(position=tuple(eye), target=tuple(float(v) for v in camera.target), up=(0.0, 0.0, 1.0),
                  fov_deg=math.degrees(hfov), width=int(width), height=int(height))


def gas_looks() -> dict:
    """orrunrender.volume.GAS_LOOKS (the viewport's gas pass reads Orrun Render through this promoted module)."""
    from orrunrender.volume import GAS_LOOKS

    return GAS_LOOKS


def blackbody_table() -> np.ndarray:
    """Orrun Render's blackbody table (rgb of luminance 1, norm per 20 K), built once."""
    from orrunrender import volume as RV

    if RV._BB is None:
        RV._BB = RV._bb_table()
    return RV._BB


gas_grids = volume_grids  # the snapshot's gas volume as orrunrender.volume grids (render/orrun.py)


def build_scene(lives, look, colour, camera, width: int, height: int, gas: dict | None = None):
    """An orrunrender Scene of the traced fields ``lives`` (gl_field.LiveField) in ``colour`` (sRGB), lit by
    ``look``'s sun and world, with the simulated ``gas`` (the snapshot's gas volume) as a pyro volume: the film
    preview draws it (the real-time core has no volumes). Returns (scene, notes)."""
    from orrunrender.look import apply_look
    from orrunrender.scene import Material, Scene

    sc = Scene()
    sc.camera = scene_camera(camera, width, height)
    _, notes = apply_look(sc, look, names=[])
    w = getattr(look, "world", None)
    if w is not None and w.kind == "gradient":  # the renderer's worlds are constant for now: the sky's average
        avg = [(z + 2.0 * h + g) / 4.0 * w.strength for z, h, g in zip(w.zenith, w.horizon, w.ground, strict=True)]
        sc.environment = tuple(float(c) for c in avg)
        notes = [n for n in notes if "world" not in n] + ["gradient world: its average as a constant sky"]
    lin = tuple(float(c) ** 2.2 for c in colour)
    sc.materials = [Material(albedo=lin)]  # textured stores: their colour tiles replace it
    sets: dict[int, object] = {}  # one BrickSet a store, shared by its instances
    skin = None  # the scanned skins' material
    tiled = None  # the textured stores' material: Principled, whose colour, roughness and metal the tiles replace
    for i, live in enumerate(lives):
        parts = textured(live)
        if parts is None:
            sc.add_field(f"field{i}", brickset_from_store(live.store, tiles=False), material=0)
            continue
        for j, (st, m) in enumerate(parts):
            if id(st) not in sets:
                sets[id(st)] = brickset_from_store(st)
            from ...render.orrun import is_scan_skin, scan_skin_material

            if is_scan_skin(st):  # a scanned skin: the skin walk on its tiles (the final render also grows its hair)
                if skin is None:
                    skin = scan_skin_material(sc)
                sc.add_field(f"field{i}.{j}", sets[id(st)], material=skin, matrix=m)
                continue
            if tiled is None:
                from orrunrender.principled import Principled

                tiled = sc.add_material(albedo=lin, name="tiles", bsdf=Principled())
            sc.add_field(f"field{i}.{j}", sets[id(st)], material=tiled, matrix=m)
    if gas is not None:
        from orrunrender.volume import pyro_volume

        sc.add_volume(pyro_volume(gas_grids(gas), float(gas.get("ambient", 293.15)), look=gas.get("look", "soot")))
        notes.append("smoke and fire: in the film preview once the view is still (not in the moving frames)")
    return sc, notes


def textured(live) -> list | None:
    """The textured stores (each with its local-to-world matrix) a traced field is drawn from, or None to draw
    its own bake. Made once per field."""
    f = getattr(live, "field", None)
    if f is None or not hasattr(f, "cached"):
        return None

    def make():
        from ...core.import_nodes import store_instances, textured_parts

        parts = textured_parts(f)
        if parts is None:
            return None
        return [x for st, m in parts for x in store_instances(st, m)]

    return f.cached(("textured_parts",), make)


class NtcBaker:
    """Bakes neural texture models for the stores Rendered wants neural (``ntc.model_for``: cached on disk by
    content), one at a time, each in its own process (``ntc_bake``: SlangPy holds Python's lock while it waits on
    the GPU, so a bake on a thread would stall the window). One baker serves the app (:func:`shared_baker`): a
    store is baked once however many views (or rebuilt devices) want it, and leaving Rendered doesn't stop a bake
    (the model is cached for next time); quitting does. Views keep drawing full textures meanwhile; each view's
    ``on_baked`` runs on the baker's thread when a model it wanted is in the cache. A store is baked from its
    saved folder (imports always have one); one only in memory is skipped."""

    def __init__(self):
        import atexit
        import threading

        self._lock = threading.Lock()
        self._queue: list[tuple[str, dict | None, list]] = []
        self._seen: set[tuple[str, str]] = set()
        self._running = False  # a thread is draining the queue (set and cleared under the lock)
        self.proc = None
        self.baked = 0
        self.errors: list[str] = []
        atexit.register(self.stop)  # a bake never outlives the app

    def want(self, stores, settings=None, on_baked=None) -> int:
        """Queue the stores not queued before (with these settings); returns how many bakes are pending."""
        import dataclasses
        import json
        import threading

        cfg = dataclasses.asdict(settings) if settings is not None else None
        with self._lock:
            for bs in stores:
                folder = getattr(bs, "source_folder", None)
                if folder is None:
                    self.errors.append("a store only in memory: no neural bake (save or import it)")
                    continue
                k = (str(folder), json.dumps(cfg, sort_keys=True))
                if k not in self._seen:
                    self._seen.add(k)
                    self._queue.append((str(folder), cfg, [on_baked] if on_baked else []))
            n = len(self._queue) + (1 if self._running else 0)
            if self._queue and not self._running:
                self._running = True
                threading.Thread(target=self._run, name="ntc-bake", daemon=True).start()
        return n

    def busy(self) -> bool:
        with self._lock:
            return self._running

    def stop(self) -> None:
        with self._lock:
            self._queue.clear()
        p = self.proc
        if p is not None and p.poll() is None:
            p.kill()

    def _run(self) -> None:
        import subprocess

        from . import ntc_bake

        while True:
            with self._lock:
                if not self._queue:
                    self._running = False  # under the lock: a want() after this starts a new thread
                    return
                folder, cfg, calls = self._queue.pop(0)
            self.proc = subprocess.Popen(ntc_bake.command(folder, cfg), stdout=subprocess.PIPE,
                                         stderr=subprocess.PIPE, text=True)
            out, err = self.proc.communicate()
            if self.proc.returncode == 0:
                self.baked += 1
                for call in calls:
                    call()
            else:
                self.errors.append(f"{folder}: {(err or out).strip().splitlines()[-1:] or ['failed']}")


_BAKER: list[NtcBaker] = []


def shared_baker() -> NtcBaker:
    """The app's one neural texture baker."""
    if not _BAKER:
        _BAKER.append(NtcBaker())
    return _BAKER[0]


def bake_main(argv: list[str]) -> int:
    """``ntc_bake``'s body: bake the neural texture model of the store saved at ``argv[0]`` (settings JSON in
    ``argv[1]``) on this process's own GPU device, into the cache the renderer reads."""
    import json
    import sys

    from orrunrender.slang import backend
    from orrunrender.slang import ntc as NTC
    from orrunrender.slang.renderer import make_device

    from ...unified.bricks import open_store

    if not argv:
        print("usage: ntc_bake <store folder> [settings json]", file=sys.stderr)
        return 2
    settings = NTC.TrainSettings(**json.loads(argv[1])) if len(argv) > 1 and argv[1] else None
    bs = brickset_from_store(open_store(argv[0]))
    b = backend.pick()
    if not b.usable:
        print(f"no GPU: {b.reason}", file=sys.stderr)
        return 1
    dev = make_device("vulkan", luid=b.luid)
    try:
        m = NTC.model_for(bs, dev, settings)
    finally:
        dev.close()
    info = {k: v for k, v in m.info.items() if isinstance(v, (int, float, str))}
    print("NTC_BAKED " + json.dumps(info), flush=True)
    return 0


def film_command() -> list[str]:
    """The film preview's worker process: the app's own entry (components active; works frozen)."""
    if getattr(sys, "frozen", False):
        return [sys.executable, "--filmpreview"]
    return [sys.executable, "-m", "orrunfx.app", "--filmpreview"]


def film_worker_main() -> int:
    from orrunrender.slang.film_preview import serve

    return serve()


def can_bake() -> bool:
    """Background neural bakes and the film preview run on hardware GPUs only (lavapipe: hours a store, minutes a
    film sample)."""
    try:
        from orrunrender.slang import backend

        return backend.pick().kind == "vulkan"
    except Exception:  # noqa: BLE001
        return False


PREP_KIND = "rendered-scene"  # UiResults kind of the scene preparations (newest wins)
MIN_FREE_MB = 1024.0  # GPU memory Rendered leaves free besides its scene's estimate (frames, programs, the driver)
VRAM_MARGIN = 2.5  # the scene's bytes times this: its upload, acceleration structures, caches and textures
FRAME_BYTES_PX = 160  # the real-time frame's targets, caches and denoiser buffers per pixel


def free_vram_mb(adapter: str | None = None) -> tuple[float, float] | None:
    """(free, total) MB of the GPU named ``adapter`` (or the only one), from ``nvidia-smi``; None where that can't
    tell (no NVIDIA tool, two GPUs and no name match). Runs a program: call it off the window's thread."""
    import shutil
    import subprocess

    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=name,memory.free,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5.0,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    rows = []
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 3:
            try:
                rows.append((parts[0], float(parts[1]), float(parts[2])))
            except ValueError:
                continue
    named = [r for r in rows if adapter and r[0] and (r[0] in adapter or adapter in r[0])]
    pick = named[0] if named else (rows[0] if len(rows) == 1 else None)
    return None if pick is None else (pick[1], pick[2])


def scene_bytes(obj, depth: int = 6, seen: set | None = None) -> int:
    """Bytes of the arrays a scene holds (brick stores, meshes, tiles, volumes): what goes to the GPU."""
    seen = set() if seen is None else seen
    if depth < 0 or id(obj) in seen or obj is None or isinstance(obj, (str, bytes, int, float, bool)):
        return 0
    seen.add(id(obj))
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    if isinstance(obj, dict):
        items = list(obj.values())
    elif isinstance(obj, (list, tuple, set, frozenset)):
        items = list(obj)
    elif hasattr(obj, "__dict__"):
        items = list(vars(obj).values())
    elif hasattr(obj, "__slots__"):
        items = [getattr(obj, k, None) for k in obj.__slots__]
    else:
        return 0
    return sum(scene_bytes(v, depth - 1, seen) for v in items)


def vram_shortfall(scene, width: int, height: int, adapter: str | None = None) -> str | None:
    """Why Rendered shouldn't start on this GPU now (too little free memory: other programs hold it), or None.
    ``ORRUNFX_RENDERED_VRAM_CHECK=0`` skips the check."""
    import os

    if os.environ.get("ORRUNFX_RENDERED_VRAM_CHECK") == "0":
        return None
    mem = free_vram_mb(adapter)
    if mem is None:
        return None
    free, total = mem
    need = scene_bytes(scene) * VRAM_MARGIN / 2**20 + width * height * FRAME_BYTES_PX / 2**20 + MIN_FREE_MB
    if free >= need:
        return None
    return (f"Rendered needs about {need / 1024:.1f} GB of GPU memory, but only {free / 1024:.1f} of "
            f"{total / 1024:.1f} GB is free: other programs hold the rest. Close them and choose Rendered again.")


class RenderedView:
    """The renderer for one viewport: made per set of stores, re-cameraed per frame. ``textures`` and
    ``texture_budget`` (bytes) pick the surface tiles' memory tier (the renderer's ``textures``); stores the
    renderer wants neural are baked in the background (``NtcBaker``) and the view made again when one is ready.

    The window never waits for a scene: with ``results`` (a UiResults, the app's case) a new scene is prepared on a
    worker thread (the fields' scene, or the whole shot with its liquid surface) and the GPU renderer is made from
    it on the window's thread once it lands, without waiting for the GPU (SlangPy holds Python's lock while it
    waits, so no GPU wait may run anywhere while the window should answer). Meanwhile the view draws Solid's look
    with ``status`` over it; ``cancel`` (Esc) or leaving Rendered drops the job. A scene too big for the GPU's free
    memory (``vram_shortfall``) or a renderer that fails to start leaves ``status`` saying why, and the view stays
    Solid's look until what it shows changes or Rendered is chosen again. ``sync`` (pictures: ``render_to_image``,
    tests without ``results``) builds inline instead."""

    def __init__(self, device, textures: str = "auto", texture_budget: int | None = None, ntc_settings=None,
                 on_baked=None, results=None, film_preview: bool = True):
        self.dev = device
        self.film_preview = bool(film_preview)  # a still view refines into film mode (orrunrender film_preview.py)
        self.sv = None
        self.key = None
        self.notes: list[str] = []
        self.info = None
        self.textures = textures
        self.texture_budget = texture_budget
        self.ntc_settings = ntc_settings
        self.on_baked = on_baked  # called on the GUI thread (through ``results``, a UiResults) once a bake lands
        self.results = results  # UiResults: the bake thread's news reaches the window only through it
        self.baker: NtcBaker | None = None
        self._stale = False
        self.film_notes: list[str] = []
        self.status: str | None = None  # the line over the view while a scene is prepared, or why Rendered stopped
        self.failed = None  # the key whose scene could not start (no retry until the shot changes or a new click)
        self._prep: dict | None = None  # the scene job in flight: {"job", "key", "t0"}
        self._ready: tuple | None = None  # (key, scene, notes, shortfall, exposure): a prepared scene for the GPU
        self._wait: tuple | None = None  # (key, since): a changed shot waiting to settle before it is prepared
        self.prepared = 0  # scenes prepared off the window's thread (tests)

    def drop(self) -> None:
        self.cancel()
        if self.sv is not None:
            self.sv.close()  # the film preview's worker (returns at once) and device
        self.sv = None
        self.key = None
        self.failed = None
        self.status = None

    def cancel(self) -> None:
        """Drop the scene job in flight (its result is ignored when it lands)."""
        if self._prep is not None and self.results is not None:
            self.results.job(PREP_KIND)  # newer job id: the old one's post is dropped
        self._prep = None
        self._ready = None
        self._wait = None

    @property
    def preparing(self) -> bool:
        return self._prep is not None

    def set_film_preview(self, on: bool) -> None:
        if bool(on) != self.film_preview:
            self.film_preview = bool(on)
            self.drop()

    def set_textures(self, textures: str, budget: int | None = None) -> None:
        if textures not in ("auto", "full", "neural"):
            raise ValueError(f"textures={textures!r}: one of auto, full, neural")
        if (textures, budget) != (self.textures, self.texture_budget):
            self.textures, self.texture_budget = textures, budget
            self.drop()

    def model_baked(self) -> None:
        """A background bake finished (bake thread): on the GUI thread, via UiResults, mark the view stale so
        the next frame makes it again (picking the model up) and call ``on_baked``. Without ``results`` (tests,
        headless), it runs inline."""
        if self.results is not None:
            self.results.post(self._baked)
        else:
            self._baked()

    def _baked(self) -> None:
        self._stale = True
        if self.on_baked is not None:
            self.on_baked()

    def _wants(self) -> None:
        """Hand the stores the renderer wanted neural (auto, over budget, no model yet) to the baker."""
        wanted = list(getattr(getattr(self.sv, "r", None), "ntc_wanted", ()) or ())
        if not wanted:
            return
        if not can_bake():
            self.notes.append(f"textures auto: {len(wanted)} prop(s) over the texture budget stay full (neural "
                              "bakes need a hardware GPU)")
            return
        self.baker = shared_baker()
        n = self.baker.want(wanted, self.ntc_settings, self.model_baked)
        if n:
            self.notes.append(f"textures auto: baking {n} neural texture model(s) in the background")

    # -- what to draw ----------------------------------------------------------------------------------------------
    def scene_spec(self, viewport, width: int, height: int):
        """(key, make, settle_s, exposure) for what ``viewport`` shows now, or None for nothing to draw. Read on the
        window's thread each frame (cheap); ``make()`` (window's thread, once a job starts) reads what the scene
        needs from the view and returns ``build``, which makes the scene, (scene, notes), on any thread. With a frame (a snapshot), Rendered
        draws the whole shot (``orrunfx.render.orrun``: characters, cloth, boxes, sim output, smoke, every lamp,
        the gradient sky), as Render Image would; the real-time core takes what it can draw (``core_scene``: all
        but smoke and splats) and the still view's film preview all of it. Without one, the displayed fields."""
        snap = getattr(viewport, "snapshot", None)
        if snap is not None:
            from .. import final_render as FR

            look = FR.render_look(viewport)
            key = ("shot", snap, getattr(viewport, "overlay_field", None), getattr(viewport, "overlay_display", None),
                   look, frozenset(getattr(viewport, "hidden", ()) or ()))

            def make():
                win = viewport.window() if callable(getattr(viewport, "window", None)) else None
                shot = FR.shot_from_view(viewport, getattr(win, "engine", None))  # the engine: baked smoke frames

                def build():
                    from ...render import orrun as O

                    return O.build_scene(shot, width, height)

                return build

            return key, make, FILM_SETTLE_S, float(getattr(look, "exposure", 0.0) or 0.0)
        lives = [lv for lv in (viewport.traced_field(),) if lv is not None]
        if not lives:
            return None
        look = viewport.render_look()
        gas = viewport.gas_volume() if hasattr(viewport, "gas_volume") else None
        key = ("fields", *(lv.store for lv in lives), look, gas)

        def make():
            from .viewport import _rgb

            for lv in lives:
                textured(lv)  # the field's cache is filled here, on the window's thread
            colour, camera = _rgb("geo.display"), copy_camera(viewport.camera)

            def build():
                return build_scene(lives, look, colour, camera, width, height, gas)

            return build

        return key, make, GAS_SETTLE_S, float(getattr(look, "exposure", 0.0) or 0.0)

    def encode(self, enc, viewport, width: int, height: int, sync: bool = False):
        """Record the next path-traced frame of what ``viewport`` shows; returns its RGBA8 texture, or None when
        there is nothing to draw yet (no traced field, a scene still being prepared, or one that couldn't start:
        ``status`` says which). ``sync``: build a changed scene now (pictures)."""
        sync = sync or self.results is None
        spec = self.scene_spec(viewport, width, height)
        if spec is None:
            self.drop()
            return None
        key, make, settle, exposure = spec
        changed = self.key is None or not _same_key(self.key, key) or self._stale
        if changed and not (self.failed is not None and _same_key(self.failed, key)):
            if sync:
                self.cancel()
                self._stale = False
                self._adopt(key, *self._make(make(), width, height), exposure)
            elif self._ready is not None:
                ready, self._ready = self._ready, None
                self._stale = False
                self._adopt(*ready)
            elif self._prep is None or not _same_key(self._prep["key"], key):
                self._start(key, make, settle, width, height, exposure)
        if self.sv is None:
            return None
        self.sv.set_camera(scene_camera(viewport.camera, width, height))
        self.info = self.sv.encode(enc)
        return self.sv.image_texture

    def _make(self, build, width: int, height: int):
        """(scene, notes, shortfall): the scene and whether the GPU has room for it. Runs on any thread."""
        sc, notes = build()
        adapter = None
        try:
            adapter = self.dev.info.adapter_name if self.dev is not None else None
        except Exception:  # noqa: BLE001
            pass
        return sc, list(notes), vram_shortfall(sc, width, height, adapter)

    def _start(self, key, make, settle: float, width: int, height: int, exposure: float = 0.0) -> None:
        """Prepare ``key``'s scene on a worker thread. A shot that changed while a renderer is up waits ``settle``
        s of holding still first (playback, a scrub or a drag in the outliner never start a job a frame)."""
        import threading

        now = time.monotonic()
        if self.sv is not None and settle > 0:
            w = self._wait
            if w is None or not _same_key(w[0], key):
                self._wait = (key, now)
                return
            if now - w[1] < settle:
                return
        self._wait = None
        try:
            build = make()
        except Exception as e:  # noqa: BLE001 - the window says why and stays Solid
            self._fail(key, f"Rendered could not read the shot: {type(e).__name__}: {e}")
            return
        res = self.results
        assert res is not None, "background preparation needs a UiResults (encode builds inline without one)"
        job = res.job(PREP_KIND)
        self._prep = {"job": job, "key": key, "t0": now}
        if self.sv is None:
            self.status = "Preparing Rendered view: building the scene (Esc cancels)"

        def run():
            try:
                out = self._make(build, width, height)
            except Exception as e:  # noqa: BLE001 - the window says why and stays Solid
                out = (None, [], f"Rendered could not build the scene: {type(e).__name__}: {e}")
            res.post(self._prepared, job, key, *out, exposure, kind=PREP_KIND, job=job)

        threading.Thread(target=run, name="rendered-scene", daemon=True).start()

    def _prepared(self, job: int, key, sc, notes, shortfall, exposure: float = 0.0) -> None:
        """A scene job landed (GUI thread, through UiResults): the next frame makes its renderer."""
        if self._prep is None or self._prep["job"] != job:
            return
        self._prep = None
        self.prepared += 1
        self._ready = (key, sc, notes, shortfall, exposure)
        if self.on_baked is not None:  # the viewport's update(): a frame to pick it up
            self.on_baked()

    def _adopt(self, key, sc, notes, shortfall, exposure: float = 0.0) -> None:
        """Make the renderer for a prepared scene (window's thread, no GPU wait), or say why not."""
        from orrunrender.slang.viewport import SlangViewport

        if shortfall is not None or sc is None:
            self._fail(key, shortfall or "Rendered could not build the scene")
            return
        whole = self.film_preview and can_bake()  # the still view's film preview: film mode on a hardware GPU
        kw = {"textures": self.textures, "texture_budget": self.texture_budget, "ntc_settings": self.ntc_settings}
        if self.sv is not None:
            self.sv.close()
        self.sv = None  # the old renderer's GPU memory goes before the new one's
        try:
            film = {"command": film_command()} if whole else False
            self.sv = SlangViewport(sc, device=self.dev, warm=4, exposure=exposure,
                                    renderer_kw=kw, film_preview=film, wait=False)
        except Exception as e:  # noqa: BLE001 - out of GPU memory, a lost device: say so, don't crash
            self._fail(key, f"Rendered could not start the renderer: {type(e).__name__}: {e}")
            return
        self.key = key
        self.failed = None
        self.status = None
        self.notes = notes
        self.film_notes = notes + list(getattr(self.sv, "cut", ()) or ())
        self._wants()

    def _fail(self, key, why: str) -> None:
        if self.sv is not None:
            self.sv.close()
        self.sv = None
        self.key = None
        self.failed = key
        self.status = why
        self.notes = [why]

    def converging(self) -> bool:
        """More frames to draw: the still view is still converging, the film preview is still refining, or a
        changed shot waits to settle."""
        if self._wait is not None:
            return True
        if self.info is None:
            return False
        return self.info.still_n < STILL_FRAMES or (not self.info.moving and self.sv is not None
                                                    and self.sv.film_busy())

    def frame_done(self, ms: float) -> None:
        if self.sv is not None:
            self.sv.frame_done(ms)


def copy_camera(camera):
    import copy

    return copy.copy(camera)


class SlangRendered:
    """What registers as Orrun Render's Rendered mode: the Vulkan viewport draws it itself."""

    def start(self, viewport) -> None:
        viewport.update()

    def stop(self, viewport) -> None:
        r = getattr(viewport, "_rendered", None)
        if r is not None:
            r.drop()
        viewport.update()


_REGISTERED = SlangRendered()


def register() -> bool:
    """Show the Rendered button when the Slang renderer can be imported (make_viewport calls this once the
    Vulkan view is the app's view). Another registered renderer is left alone. True when ours is registered."""
    from .. import view_modes as VM

    if VM.renderer() is not None:
        return VM.renderer() is _REGISTERED
    try:
        import orrunrender.slang.viewport  # noqa: F401
    except Exception:  # noqa: BLE001 - no renderer in this build: no Rendered button
        return False
    VM.register_renderer(_REGISTERED)
    return True


def _same_key(old, key) -> bool:
    """The keys' objects themselves (a freed one's id can come back); sets (what is hidden) by value."""
    if old is None or key is None or len(old) != len(key):
        return False
    return all((a == b) if isinstance(a, frozenset) else (a is b) for a, b in zip(old, key, strict=True))

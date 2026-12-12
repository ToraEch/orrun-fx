# SPDX-License-Identifier: GPL-3.0-or-later
"""Sound-engine commands, mixed into :class:`orrunfx.core.commands.Engine` (MCP group "sound").

Heavy imports (Warp kernels, SciPy) wait until a command runs, so the app starts as fast as before.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from ...core import validate as V

SOUND_COMMANDS = ("list_sound_materials", "object_modes", "render_sound", "panel_modes", "strike_panel",
                  "crumple_sound")  # fmt: skip


def _arg(check, *args) -> None:
    """Run a core.validate check, turning its ValueError into the CommandError an agent can read."""
    from ...core.commands import CommandError

    try:
        check(*args)
    except ValueError as e:
        raise CommandError(str(e)) from None


class SoundCommands:
    def list_sound_materials(self) -> dict:
        """Acoustic materials for the sound engine: Young's modulus (Pa), Poisson ratio, density (kg/m^3),
        Rayleigh damping alpha (1/s) and beta (s), and where the numbers come from."""
        from .materials import library

        return library()

    def object_modes(self, name: str, material: str | None = None, max_modes: int = 16) -> dict:
        """Vibration modes of a rigid box: frequencies (Hz), damping ratios and ring times (s).

        ``material`` is an acoustic material (default: the box's sound_material, or the one nearest its density)."""
        from ...core.commands import CommandError
        from ...scene.scene import RigidBox
        from .materials import acoustic
        from .model import compute_cached
        from .render import SoundSettings, box_mesh, material_of

        _arg(V.check_int, max_modes, "max_modes", 1, 256)
        if material is not None and not isinstance(material, str):
            raise CommandError("material is the name of an acoustic material")
        obj = self._find(name)
        if not isinstance(obj, RigidBox):
            raise CommandError(f"{name} is not a rigid box; only rigid boxes make modal sound so far")
        try:
            mat = acoustic(material or material_of(obj))
        except (KeyError, ValueError) as e:
            raise CommandError(str(e)) from None
        s = SoundSettings(max_modes=max_modes)
        m = compute_cached(box_mesh(obj.half_extents, s), mat, max_modes, 0.45 * s.rate)
        ring = 6.91 / (m.damping * m.omega)
        return {"name": name, "material": mat.name, "mass": m.mass,
                "modes": [{"hz": round(float(f), 2), "damping": float(x), "ring_seconds": round(float(r), 4)}
                          for f, x, r in zip(m.frequencies, m.damping, ring)]}  # fmt: skip

    def render_sound(self, seconds: float, out_dir: str = "", materials: dict | None = None,
                     listener: list[float] | None = None, max_modes: int = 64, floor: bool = True,
                     floor_material: str = "concrete", room: str = "") -> dict:  # fmt: skip
        """Simulate the scene's rigid bodies from frame 0 for ``seconds`` and render their impact sounds.

        Writes one 48 kHz 32-bit float WAV stem per rigid box (pressure in pascals at 1 m, or at
        ``listener`` with distance and delay), mix.wav, events.json / events.csv (every impact,
        slide and roll) and markers.csv (REAPER markers) into ``out_dir`` (a new temp folder if empty).
        ``materials`` maps box names to acoustic materials (see list_sound_materials); others use their
        ``sound_material`` (set it with set_param or a Sound Material node) or are guessed from density. Hits ring the objects, add a contact click and thud the floor (its own
        stem; ``floor_material`` such as concrete or wood, ``floor=False`` for none); slides and drags
        scrape. Fluids make bubble sound (pours, splashes, bodies plunging in) as their own stem. ``room`` (booth, room, workshop, hangar) also writes mix_room.wav with a preview reverb; give the path of an
        impulse-response WAV baked with acoustics_bake instead to place the sound in the real set (Steam Audio).
        The scene and any running simulation are not changed."""
        from ...core.commands import CommandError
        from .materials import acoustic
        from .render import SoundSettings, simulate_and_render

        if not V.is_number(seconds) or not (0 < seconds <= 600):
            raise CommandError("seconds must be in (0, 600]")
        _arg(V.check_int, max_modes, "max_modes", 1, 256)
        if not isinstance(out_dir, str) or "\x00" in out_dir:
            raise CommandError("out_dir must be a folder path (or empty for a new temp folder)")
        if materials is not None and (not isinstance(materials, dict)
                                      or not all(isinstance(k, str) and isinstance(v, str) for k, v in materials.items())):
            raise CommandError("materials maps box names to acoustic material names")
        if listener is not None:
            _arg(V.check_vec, listener, "listener", 3)
        if not self.scene.rigid_boxes and not self.scene.fluids:
            raise CommandError("the scene has no rigid boxes or fluid to make sound")
        unknown = sorted(set(materials or {}) - {b.name for b in self.scene.rigid_boxes})
        if unknown:
            raise CommandError(f"materials name objects that are not rigid boxes: {unknown}")
        out = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="orrunfx-sound-"))
        from .room import check as check_room

        try:
            check_room(room)
        except ValueError as e:
            raise CommandError(str(e)) from None
        try:
            acoustic(floor_material)
        except KeyError as e:
            raise CommandError(str(e.args[0])) from None
        s = SoundSettings(max_modes=max_modes, listener=tuple(listener) if listener else None, floor=floor,
                          static_material=floor_material, room=room or None)
        try:
            scene = type(self.scene).from_dict(self.scene.to_dict())  # a private copy: the sim must not touch ours
            return simulate_and_render(scene, seconds, out, materials, s)
        except KeyError as e:
            raise CommandError(str(e.args[0]) if e.args else str(e)) from None

    # -- sheet metal -----------------------------------------------------------------------------

    def _panel(self, width, height, thickness, material, radius, edges, max_modes):
        from ...core.commands import CommandError
        from .metal import Panel

        panel = Panel(float(width), float(height), float(thickness), material, float(radius), edges, int(max_modes))
        try:
            panel.validate()
            if radius < 0 or (radius > 0 and width >= 2 * 3.141592653589793 * radius):
                raise ValueError("radius must be 0 (flat) or large enough that the panel does not wrap right round")
        except (KeyError, ValueError) as e:
            raise CommandError(str(e.args[0]) if e.args else str(e)) from None
        return panel

    def panel_modes(self, width: float, height: float, thickness: float, material: str = "steel", radius: float = 0.0,
                    edges: str = "clamped", max_modes: int = 16) -> dict:  # fmt: skip
        """Vibration modes of a sheet-metal panel (metres): pitches (Hz), damping ratios and ring times (s).

        ``edges`` is how its rim is held: clamped (welded to a frame, like a hull plate), pinned or free
        (a loose sheet). ``radius`` curves it like part of a cylinder (0 = flat); curved panels ring higher.
        Use this for thin metal; thick blocks are rigid boxes (see object_modes)."""
        from .shell import mesh_limit_hz

        panel = self._panel(width, height, thickness, material, radius, edges, max_modes)
        m = panel.model()
        ring = 6.91 / (m.damping * m.omega)
        return {"material": m.material.name, "mass": m.mass, "edges": edges,
                "mesh_limit_hz": round(mesh_limit_hz(panel.mesh(), m.material, panel.thickness), 1),
                "modes": [{"hz": round(float(f), 2), "damping": float(x), "ring_seconds": round(float(r), 4)}
                          for f, x, r in zip(m.frequencies, m.damping, ring)]}  # fmt: skip

    def strike_panel(self, width: float, height: float, thickness: float, strikes: list[dict] | None = None,
                     material: str = "steel", radius: float = 0.0, edges: str = "clamped", out_dir: str = "",
                     seconds: float = 0.0, room: str = "", max_modes: int = 96) -> dict:  # fmt: skip
        """Render a sheet-metal panel being hit: debris on a hull plate, a hammer on sheet.

        ``strikes`` is a list of ``{"time": s, "at": [x, y] metres from the centre, "speed": m/s,
        "mass": kg, "material": "steel", "radius": m (bluntness)}``; every key is optional (default: one
        0.5 kg steel striker at 3 m/s in the middle). Heavy strikers thump, light ones ping. Writes
        panel.wav (48 kHz float, pascals at 1 m), panel_room.wav when ``room`` is set (booth, room,
        workshop, hangar, or a baked impulse-response .wav from acoustics_bake) and panel_report.json into ``out_dir`` (a new temp folder if empty).
        ``seconds`` 0 lets the last strike ring out."""
        from ...core.commands import CommandError
        from .metal import Strike, strike_panel
        from .room import check as check_room

        panel = self._panel(width, height, thickness, material, radius, edges, max_modes)
        try:
            check_room(room)
        except ValueError as e:
            raise CommandError(str(e)) from None
        if not (0 <= seconds <= 600):
            raise CommandError("seconds must be in [0, 600]")
        if strikes is not None and len(strikes) > 1000:
            raise CommandError("at most 1000 strikes")
        try:
            blows = [Strike(**{**s, "at": tuple(s.get("at", (0.0, 0.0)))}) for s in (strikes or [{}])]
            out = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="orrunfx-panel-"))
            return strike_panel(panel, blows, out, seconds, room or None)
        except (KeyError, ValueError, TypeError) as e:
            raise CommandError(str(e.args[0]) if e.args else str(e)) from None

    def crumple_sound(self, frames_file: str = "", material: str = "steel", thickness: float = 0.001,
                      out_dir: str = "", tail: float = 1.0, room: str = "", loudness: float = 1.0,
                      seed: int = 0) -> dict:  # fmt: skip
        """Render sheet metal crumpling, from a mesh animation.

        ``frames_file`` is an .npz with ``frames`` (frames, vertices, 3) in metres, ``faces`` (triangles, 3)
        and ``fps``: the sheet's vertices over time, from any solver or a Blender cache. Left empty, a demo
        sheet (1.0 x 0.7 m) is crushed. Every crease yields in a burst of snaps: the result is the crackle
        and ring of the sheet. Writes crumple.wav (48 kHz float, pascals at 1 m), crumple_room.wav when
        ``room`` is set, crumple_events.json (each snap, for foley) and crumple_report.json into
        ``out_dir`` (a new temp folder if empty). ``loudness`` scales the share of the folding work that
        becomes sound (1 = default)."""
        from ...core.commands import CommandError
        from . import crumple, shell
        from .metal import crumple_sheet, load_frames
        from .room import check as check_room

        try:
            check_room(room)
        except ValueError as e:
            raise CommandError(str(e)) from None
        if not (0 <= tail <= 60) or not (0 < loudness <= 100) or not (0 < thickness <= 0.05):
            raise CommandError("tail must be in [0, 60] s, loudness in (0, 100] and thickness in (0, 0.05] m")
        try:
            if frames_file:
                if not Path(frames_file).is_file():
                    raise CommandError(f"no such file: {frames_file}")
                frames, faces, fps = load_frames(frames_file)
            else:
                mesh = shell.panel(1.0, 0.7, 28)
                frames, faces, fps = crumple.crush_frames(mesh, 2.0, 24.0, folds=10, angle=0.7, seed=seed), mesh.faces, 24.0
            if len(frames) > 20_000 or frames.shape[1] > 200_000:
                raise CommandError("the animation is too large (over 20,000 frames or 200,000 vertices)")
            cfg = crumple.CrumpleSettings(acoustic_fraction=0.01 * loudness, seed=seed)
            out = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="orrunfx-crumple-"))
            return crumple_sheet(frames, faces, fps, material, thickness, out, tail, room=room or None, settings=cfg)
        except (KeyError, ValueError, OSError) as e:
            raise CommandError(str(e.args[0]) if e.args else str(e)) from None

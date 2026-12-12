# SPDX-License-Identifier: GPL-3.0-or-later
"""Sound-engine commands, mixed into :class:`orrunfx.core.commands.Engine` (MCP group "sound").

Heavy imports (Warp kernels, SciPy) wait until a command runs, so the app starts as fast as before.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from ...core import validate as V

SOUND_COMMANDS = ("list_sound_materials", "object_modes", "render_sound")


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

        ``material`` is an acoustic material (default: the one nearest the box's density)."""
        from ...core.commands import CommandError
        from ...scene.scene import RigidBox
        from .materials import acoustic
        from .model import compute_cached
        from .render import SoundSettings, box_mesh, guess_material

        _arg(V.check_int, max_modes, "max_modes", 1, 256)
        if material is not None and not isinstance(material, str):
            raise CommandError("material is the name of an acoustic material")
        obj = self._find(name)
        if not isinstance(obj, RigidBox):
            raise CommandError(f"{name} is not a rigid box; only rigid boxes make modal sound so far")
        try:
            mat = acoustic(material or guess_material(obj.density))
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
        ``materials`` maps box names to acoustic materials (see list_sound_materials); others are
        guessed from density. Hits ring the objects, add a contact click and thud the floor (its own
        stem; ``floor_material`` such as concrete or wood, ``floor=False`` for none); slides and drags
        scrape. ``room`` (booth, room, workshop, hangar) also writes mix_room.wav with a preview reverb.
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
        if not self.scene.rigid_boxes:
            raise CommandError("the scene has no rigid boxes to make sound")
        unknown = sorted(set(materials or {}) - {b.name for b in self.scene.rigid_boxes})
        if unknown:
            raise CommandError(f"materials name objects that are not rigid boxes: {unknown}")
        out = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="orrunfx-sound-"))
        from .room import ROOMS

        if room and room not in ROOMS:
            raise CommandError(f"unknown room {room!r}; choose from {sorted(ROOMS)}")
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

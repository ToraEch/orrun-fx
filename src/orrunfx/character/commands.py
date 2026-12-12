# SPDX-License-Identifier: GPL-3.0-or-later
"""Character commands of the command API (MCP groups ``char_body``, ``char_look`` and ``char_model``).

Every command of splatchar's own API (``splatchar.commands.COMMANDS``: build bodies, fit them, check
anatomy, paint, field modeling, ...) becomes an Engine command named ``char_<name>`` with the same
arguments and documentation, so an agent drives the body, its look, cloth and the rest of the
simulation through one MCP connection. They work on character package files, not on the scene, so
they are not part of undo. ``char_skin`` reads a character's simulated skin out of the running scene.

To put a character in the scene: make or pick a package (e.g. ``char_create_mhr_character``), then
``create_object("character", name, params={"package": ..., "keys": [...]})``, ``build`` and ``step``.
"""

from __future__ import annotations

import functools
import inspect
from typing import Any

from . import available

# splatchar raises these for mistakes an agent can fix; the message goes back to it
AGENT_ERRORS = (ValueError, KeyError, TypeError, FileNotFoundError, NotImplementedError)
GROUP_OF_MODULE = {"appearance": "char_look", "paint": "char_look", "model": "char_model"}
SCENE_COMMANDS = ("char_skin",)


def _splat_commands() -> dict:
    if not available():
        return {}
    from splatchar.commands import COMMANDS

    return dict(COMMANDS)


def _group(fn) -> str:
    parts = fn.__module__.split(".")
    return GROUP_OF_MODULE.get(parts[1] if len(parts) > 2 else "", "char_body")


def _method(name: str, fn):
    """An Engine method that runs splatchar command ``fn`` (same signature, documentation and type hints)."""

    @functools.wraps(fn)
    def run(self, *args, **kwargs):
        from ..core.commands import CommandError

        try:
            return fn(*args, **kwargs)
        except ImportError as e:
            raise CommandError(
                f"char_{name} needs a tool this install does not have ({e.name or e}); the character look "
                "tools that use torch and gsplat run on the GPU pods or in the character tools component"
            ) from None
        except AGENT_ERRORS as e:
            raise CommandError(f"{type(e).__name__}: {e}") from None
        except OSError as e:  # a folder that cannot be written, a file that cannot be read
            raise CommandError(f"char_{name}: {e}") from None
        except Exception as e:
            if type(e).__module__.startswith("pxr"):  # USD could not open or read the file it was given
                raise CommandError(f"char_{name}: USD could not read it: {str(e).strip()[:300]}") from None
            raise

    sig = inspect.signature(fn)
    self_param = inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD)
    run.__signature__ = sig.replace(parameters=[self_param, *sig.parameters.values()])
    run.__name__ = run.__qualname__ = f"char_{name}"
    return run


_SPLAT = _splat_commands()
CHAR_GROUPS: dict[str, tuple[str, ...]] = {"char_body": SCENE_COMMANDS, "char_look": (), "char_model": ()}
for _name, _fn in _SPLAT.items():
    _g = _group(_fn)
    CHAR_GROUPS[_g] = (*CHAR_GROUPS[_g], f"char_{_name}")
CHAR_COMMANDS: tuple[str, ...] = tuple(n for names in CHAR_GROUPS.values() for n in names)


class CharacterCommands:
    """Mixed into the Engine: the char_* commands."""

    def char_skin(self, name: str, points: bool = False) -> dict[str, Any]:
        """The simulated skin of character ``name`` in the built scene, at the current frame: particle
        count, bounds and how far it slid; ``points`` true adds every skin mesh point [[x, y, z], ...] in metres."""
        from ..core.commands import CommandError

        sim = getattr(self, "sim", None)
        if sim is None or "character" not in sim.solvers:
            raise CommandError("build a scene with a character first (create_object kind character, then build)")
        solver = sim.solvers["character"]
        try:
            pts = solver.skin_mesh(name)[0]
        except KeyError:
            raise CommandError(f"no character named {name!r} in the built scene") from None
        st = solver.stats()["characters"][name]
        out = {"name": name, "frame": st["frame"], "time": st["frame"] / solver.fps, "points": len(pts), "particles": st["particles"],
               "bounds": [pts.min(0).tolist(), pts.max(0).tolist()], "max_slide_m": st["max_slide_m"],
               "triangles": st["triangles"], "surfels": st["surfels"]}  # fmt: skip
        if points:
            out["points"] = pts.round(6).tolist()
        return out


for _name, _fn in _SPLAT.items():
    setattr(CharacterCommands, f"char_{_name}", _method(_name, _fn))

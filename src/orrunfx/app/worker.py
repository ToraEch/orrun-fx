# SPDX-License-Identifier: GPL-3.0-or-later
"""Runs the engine on a background thread so the UI never waits on a cook.

The UI sends commands as queued signals; the worker answers with frame
snapshots (plain numpy arrays) that the viewport draws.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from PySide6.QtCore import QObject, Signal, Slot

from ..cloth.commands import PATTERN_COMMANDS
from ..core.commands import Engine
from . import character_view, cloth_view


@dataclass
class Snapshot:
    frame: int
    time: float
    points: np.ndarray | None = None  # fluid particle positions (N, 3)
    speeds: np.ndarray | None = None  # particle speeds (N,)
    bodies: np.ndarray | None = None  # rigid transforms (B, 7): position + quaternion (x, y, z, w)
    stats: dict = field(default_factory=dict)
    step_ms: float = 0.0
    characters: dict = field(default_factory=dict)  # name -> posed mesh and surfels (character_view.gather)
    cloth: dict = field(default_factory=dict)  # name -> cloth mesh by panel (cloth_view.gather)


def snapshot(engine: Engine, step_ms: float = 0.0) -> Snapshot:
    sim = engine.sim
    if sim is None:
        return Snapshot(0, 0.0, characters=character_view.gather(engine), cloth=cloth_view.gather(engine))
    s = Snapshot(sim.frame, sim.time, stats=sim.stats(), step_ms=step_ms)
    if "fluid" in sim.solvers:
        f = sim.solvers["fluid"]
        s.points = f.positions().copy()
        s.speeds = np.linalg.norm(f.v.numpy(), axis=1)
    if "rigid" in sim.solvers:
        s.bodies = sim.solvers["rigid"].body_transforms().copy()
    s.characters = character_view.gather(engine)
    s.cloth = cloth_view.gather(engine)
    return s


# edits after which an unsimulated scene is drawn again, so the 3D view shows the change at once
PREVIEW_AFTER = {"new_scene", "load_scene", "create_object", "delete_object", "set_param", "undo", "redo",
                 "translate_object", *PATTERN_COMMANDS}
# commands that change what the current frame shows without a rebuild: send that frame at once
LIVE = {"set_character_sliders": lambda a: a.get("final") is False}


class SimWorker(QObject):
    frameReady = Signal(object)  # Snapshot
    previewReady = Signal(object)  # Snapshot of an unsimulated scene after an edit (what will start)
    commandDone = Signal(str, object)  # command name, result
    failed = Signal(str)

    def __init__(self, engine: Engine):
        super().__init__()
        self.engine = engine
        # Steps sent with a cook id at or below this are abandoned between frames.
        # Written from the UI thread; a plain int write is atomic in CPython.
        self.cancelled_through = 0

    def cancel_through(self, cook_id: int) -> None:
        """Stop every cook with an id up to cook_id after its current frame (thread-safe)."""
        self.cancelled_through = max(self.cancelled_through, cook_id)

    @Slot(str, dict)
    def run_command(self, name: str, args: dict) -> None:
        try:
            if name == "step":
                # one snapshot per frame, so every frame is cached for scrubbing
                cook = args.get("cook", 0)
                result = None
                for _ in range(args.get("frames", 1)):
                    if cook and cook <= self.cancelled_through:
                        result = {"cancelled": True, **self.engine.get_scene_stats()}
                        break
                    t0 = time.perf_counter()
                    result = self.engine.step(1)
                    self.frameReady.emit(snapshot(self.engine, (time.perf_counter() - t0) * 1000.0))
                self.commandDone.emit(name, result)
                return
            result = getattr(self.engine, name)(**args)
            self.commandDone.emit(name, result)
            if self.engine.sim is not None and (name in ("build", "reset") or LIVE.get(name, lambda a: False)(args)):
                self.frameReady.emit(snapshot(self.engine))
            elif self.engine.sim is None and name in PREVIEW_AFTER:
                self.previewReady.emit(snapshot(self.engine))
        except Exception as e:  # report to the UI instead of killing the thread
            self.failed.emit(f"{name}: {e}")

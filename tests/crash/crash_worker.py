# SPDX-License-Identifier: GPL-3.0-or-later
"""Child process for the crash-safety tests: works until the test kills it.

    python crash_worker.py save <scene path> <ready file>
        saves two different big scenes to the same path, alternating, forever
    python crash_worker.py edit <autosave path> <ready file>
        edits a scene with autosave on, logging each finished edit, forever
    python crash_worker.py sim <autosave path> <ready file>
        simulates with autosave on, forever
"""

from __future__ import annotations

import sys
from pathlib import Path


def big_scene(tag: str, n: int = 3000):
    from orrunfx.scene.scene import RigidBox, Scene

    s = Scene()
    for i in range(n):
        s.rigid_boxes.append(RigidBox(f"{tag}{i}", (i * 0.01, 0.0, 1.0), (0.005, 0.005, 0.005)))
    return s


def main() -> None:
    mode, path, ready = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    from orrunfx.core.commands import Engine

    if mode == "save":
        a, b = big_scene("a"), big_scene("b")
        a.save(path)  # one finished save first: a kill before it would leave no file at all
        ready.write_text("go")
        while True:
            a.save(path)
            b.save(path)
    elif mode == "edit":
        e = Engine()
        e.enable_autosave(path)
        log = path.with_suffix(".log")
        ready.write_text("go")
        i = 0
        while True:
            e.create_object("rigid_box", f"box{i}", position=[i * 0.01, 0, 1], half_extents=[0.005] * 3)
            with open(log, "a") as f:  # written only after the edit (and its autosave) finished
                f.write(f"box{i}\n")
            i += 1
    elif mode == "sim":
        import orrunfx.core.commands as C

        C.AUTOSAVE_SIM_SECONDS = 0.0  # autosave every frame, to be killed mid-write
        e = Engine()
        e.new_scene("heavy_splash", spacing=0.1, device="cpu")
        e.enable_autosave(path)
        e.step(1)
        ready.write_text("go")
        while True:
            e.step(1)


if __name__ == "__main__":
    main()

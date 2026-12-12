# SPDX-License-Identifier: GPL-3.0-or-later
"""Commands that let an agent see: the scene, a run of frames, before/after and the node graph.

Each returns the image convention ``{"image": path to a PNG, "width", "height", "caption", ...}``; the MCP
server attaches the picture so the agent looks at it, and the caption says in words what is shown (frame,
counts, what changed) for models that read text better than pixels. They draw off-screen, so they work the
same headless and in the app (where ``capture_view`` also grabs the artist's own viewport).
"""

from __future__ import annotations

from typing import Any

VISION_COMMANDS = ("scene_image", "contact_sheet", "compare_images", "graph_image", "capture_view")


class VisionCommands:
    """Mixed into Engine. Reads only: no command here changes the scene or the undo history."""

    frame_hook = None  # set by the app's worker so frames stepped by contact_sheet play in the viewport

    def scene_image(self, view: str = "persp", width: int = 1024, path: str | None = None,
                    labels: bool = True) -> dict:
        """Look at the scene now: a picture of the current frame (simulated state once built), with every object
        named next to it. view: persp, front, side or top. width: pixels on the long edge (at most 1568).
        path: where to save the PNG (default: a temp file). Returns {image, width, height, caption, frame}."""
        from ..render import preview

        self._ensure_sim()
        return preview.render_scene(self, view=view, width=width, path=path, labels=labels)

    def contact_sheet(self, frames: int = 24, shots: int = 6, view: str = "persp", width: int = 1536,
                      path: str | None = None) -> dict:
        """Run the simulation forward and see how it moves: steps `frames` frames from the current one and
        returns one picture of `shots` evenly spaced frames in a grid, each labelled with its frame number.
        The simulation is left at the last frame, as after step(frames). Returns {image, ..., frames_shown}."""
        from ..render import preview
        from . import validate as V
        from .commands import CommandError

        try:
            V.check_int(frames, "frames", 1, V.MAX_STEP_FRAMES)
            V.check_int(shots, "shots", 1, 16)
        except ValueError as e:
            raise CommandError(str(e)) from None
        if view not in preview.VIEWS:
            raise CommandError(f"view must be one of {', '.join(preview.VIEWS)}, not {view!r}")
        sim = self._ensure_sim()
        start = sim.frame
        shots = min(shots, frames + 1)
        marks = sorted({start + round(i * frames / max(shots - 1, 1)) for i in range(shots)} if shots > 1
                       else {start + frames})  # fmt: skip
        n = len(marks)
        cols = n if n <= 3 else 2 if n == 4 else 3 if n in (5, 6, 9) else 4
        cell = max(preview.MIN_EDGE, min(width // cols, preview.MAX_EDGE))
        from . import progress

        paths, labels = [], []
        tell = progress.current()
        try:
            while True:
                f = self.sim.frame if self.sim is not None else start
                if f in marks:
                    paths.append(preview.render_scene(self, view=view, width=cell, labels=len(marks) <= 6)["image"])
                    labels.append(f"frame {f}")
                if f >= start + frames:
                    break
                with progress.reporting(None):  # one report per frame of the whole sheet, not per step call
                    self.step(1)
                if tell is not None:
                    tell(f + 1 - start, frames, f"contact sheet: frame {f + 1}")
                if self.frame_hook is not None:
                    self.frame_hook()
            out = preview.tile(paths, labels, cols, width, path, "contact",
                               f"frames {start} to {start + frames}, {view} view: " + ", ".join(labels))
        finally:
            for p in paths:
                try:
                    __import__("os").unlink(p)
                except OSError:
                    pass
        out["frames_shown"] = [int(x.split()[1]) for x in labels]
        out["stats"] = self.get_scene_stats()
        out["health"] = self.sim_health()
        return out

    def compare_images(self, before: str, after: str, width: int = 1536, path: str | None = None,
                       labels: list[str] | None = None) -> dict:
        """Before and after side by side, plus a third panel with every changed pixel lit up in orange. Use it to
        check what an edit did: take scene_image (or any image tool) before and after, then compare their paths.
        Returns {image, ..., changed_fraction} and a caption saying how much changed and where."""
        from ..render import preview
        from .commands import CommandError

        names = tuple(labels or ("before", "after"))
        if len(names) != 2:
            raise CommandError("labels takes two names, for the before and after pictures")
        return preview.compare(before, after, names, width=width, path=path)

    def graph_image(self, width: int = 1536, path: str | None = None) -> dict:
        """See the node graph: nodes as boxes (type and first settings inside), wires between them, coupling wires
        in orange, and nodes with problems outlined in red with the problem in the caption."""
        from ..render import preview

        g = self.describe_graph()
        status = self.graph_status()
        g = {**g, "warnings": list(g.get("warnings", [])) + list(status.get("warnings", []) if isinstance(status, dict)
                                                                 else []),
             "errors": list(status.get("errors", [])) if isinstance(status, dict) else []}  # fmt: skip
        return preview.render_graph(g, width=width, path=path)

    def capture_view(self, width: int = 1024, path: str | None = None) -> dict:
        """See exactly what the artist sees: their viewport, from their camera, at the frame on their timeline.
        In the app this grabs the real viewport; with no app open it falls back to scene_image (persp view) and
        says so in the caption."""
        out: dict[str, Any] = self.scene_image(width=width, path=path)
        out["caption"] = "no app open, drawn off-screen: " + out["caption"]
        out["source"] = "offscreen"
        return out

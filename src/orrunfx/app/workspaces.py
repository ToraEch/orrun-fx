# SPDX-License-Identifier: GPL-3.0-or-later
"""Workspaces: named layouts of the window, each tuned for one kind of work.

A workspace is data, not code: which areas it opens, which property tabs come first, how a character
shows in the viewport, and a colour that tells you where you are. The main window reads this table;
adding a workspace means adding a row (see docs/WORKSPACES.md).

Characters have two first-class pipelines on one shared core (docs/characters/orrun-fx-merge-plan.md):
the **Poly** workspace works on the posed mesh (Orrun Render, Paint on UDIM maps, cloth colliders) and the **Splat**
workspace on the posed surfels (splat renderer, Paint on surfels, field modeling). The body, its shape, pose,
skin and fat sim are the same object in both, so switching never copies or converts anything; it only
changes what you look at and which tools are at hand.
"""

from __future__ import annotations

from dataclasses import dataclass

# How a character can show in the viewport.
SHOW_MODES = (("mesh", "outliner_ob_mesh", "Mesh", "Show characters as their posed polygon mesh"),
              ("surfels", "outliner_ob_pointcloud", "Surfels", "Show characters as their posed splat surfels"),
              ("compare", "split_horizontal", "Compare",
               "Mesh and surfels side by side with one camera, to check the two outputs agree"))  # fmt: skip

PIPELINES = {
    "poly": {"label": "Poly", "token": "pipe.poly", "icon": "outliner_ob_mesh", "output": "Posed mesh",
             "uses": "Orrun Render finals, Paint (UDIM maps), cloth colliders"},
    "splat": {"label": "Splat", "token": "pipe.splat", "icon": "outliner_ob_pointcloud", "output": "Posed surfels",
              "uses": "splat renderer, Paint (surfels), field modeling"},
}  # fmt: skip


@dataclass(frozen=True)
class Workspace:
    name: str
    icon: str
    hint: str  # one line: what the workspace is for (tab tooltip and status bar)
    docks: tuple[str, ...]  # areas open until the user rearranges them (then their layout is kept)
    group: str = "scene"  # tabs are grouped: "scene", "character" or "shot"
    pipeline: str | None = None  # "poly" or "splat" for the character workspaces
    show: str | None = None  # how characters show on entering (None: keep the current choice)
    enabled: bool = True
    shortcut: str = ""  # direct key, besides Ctrl+PgUp / Ctrl+PgDn


WORKSPACES: tuple[Workspace, ...] = (
    Workspace("Layout", "view3d", "Build and simulate the scene: objects, nodes and the timeline",
              ("Outliner", "Properties", "Activity", "Agent", "Node Editor", "Spreadsheet", "Curves"), shortcut="Ctrl+1"),
    Workspace("Character", "outliner_ob_armature",
              "Make characters: shape the body and face, pick hero or background, make background batches",
              ("Outliner", "Character", "Create"), group="character", shortcut="Ctrl+2"),
    Workspace("Poly", "outliner_ob_mesh",
              "Characters as polygon meshes: the posed mesh for Orrun Render finals, Paint and cloth colliders",
              ("Outliner", "Character", "Properties"), group="character", pipeline="poly", show="mesh",
              shortcut="Ctrl+3"),
    Workspace("Splat", "outliner_ob_pointcloud",
              "Characters as splats: the posed surfels for the splat renderer, the painter and field modeling",
              ("Outliner", "Character", "Properties"), group="character", pipeline="splat", show="surfels",
              shortcut="Ctrl+4"),
    Workspace("Groom", "particle_data",
              "Hair and fur: comb, part, lengthen, thin, puff, clump and smooth with brushes on the skin",
              ("Outliner", "Properties"), group="character", shortcut="Ctrl+9"),
    Workspace("Cloth", "mod_cloth",
              "Garments: the 2D pattern window beside the 3D view; draw panels, sew them, pick fabrics, simulate",
              ("Pattern", "Outliner", "Properties"), group="shot", shortcut="Ctrl+7"),
    Workspace("Animate", "armature_data",
              "Animate characters: pose them on the body, keys in the Dope Sheet under the timeline, onion skins",
              ("Outliner", "Properties"), group="shot", shortcut="Ctrl+8"),
    Workspace("FX", "mod_physics",
              "Effects, Houdini style: parameters over the node network beside the viewport, the spreadsheet below",
              ("Properties", "Node Editor", "Spreadsheet", "Curves"), group="shot", shortcut="Ctrl+5"),
    Workspace("Review", "render_animation",
              "Watch the shot: viewport and timeline only, Lit and looping in real time; F12 saves a picture",
              (), group="shot", shortcut="Ctrl+6"),
)

BY_NAME = {w.name: w for w in WORKSPACES}
GROUP_LABELS = {"character": "Character"}


def enabled() -> list[Workspace]:
    return [w for w in WORKSPACES if w.enabled]


def neighbour(name: str, step: int) -> str:
    """The enabled workspace step tabs away from name, wrapping around (Ctrl+PgUp / Ctrl+PgDn)."""
    names = [w.name for w in enabled()]
    i = names.index(name) if name in names else 0
    return names[(i + step) % len(names)]

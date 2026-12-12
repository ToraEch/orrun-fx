# SPDX-License-Identifier: GPL-3.0-or-later
"""Where splats sit: the two bindings of format v0.2, seen the same way by appearance code.

- Triangle binding (``SplatSet``): splats ride the body mesh's triangles.
- Sheet binding (``SheetSplats``): splats ride particles of the simulated skin sheet on the
  muscle-and-fat field (field-riding skin).

Appearance only needs, per pose, a ``SplatView`` (placement, shape, local frame, shading
normal, stretch) and a neighbourhood for smoothing. ``make_view_fn`` and
``neighbour_groups`` give both for either binding. A shading normal is stored in the
binding's local frame: the triangle frame for triangle binding, the surfel's own frame for
sheet binding.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ..sheet import SheetSplats, SkinSheet, pose_sheet_splats
from ..splats import SplatSet, quat_to_matrix
from .render import SplatView, splat_view
from .stretch import slack_folds, stretch_opacity

# view_fn(posed_points, posed_normals, splats) -> SplatView; None, None means the rest pose
ViewFn = Callable[[np.ndarray | None, np.ndarray | None, object], SplatView]


def sheet_view(
    sheet: SkinSheet,
    s: SheetSplats,
    posed: np.ndarray | None = None,
    posed_normals: np.ndarray | None = None,
    fade_compression: bool = True,
    folds: bool = True,
    slack_scale: float = 1.0,
) -> SplatView:
    """World-space render data of sheet-bound surfels. posed / posed_normals are the sheet
    particles' posed positions and field normals (from the flesh solver); None is the rest pose.
    ``folds`` folds the shading normals of slack skin (see stretch.slack_folds); fitting
    turns it off, since folds are a render-time effect, not part of the material."""
    at_rest = posed is None
    x = sheet.rest if at_rest else np.asarray(posed, np.float64)
    n = sheet.rest_normals if posed_normals is None else np.asarray(posed_normals, np.float64)
    pos, q, scl, stretch = pose_sheet_splats(sheet, x, n, s)
    rot = quat_to_matrix(q)
    local_n = np.tile([0.0, 0.0, 1.0], (len(s), 1)) if s.normal is None else np.asarray(s.normal, np.float64)
    normals = np.einsum("nij,nj->ni", rot, local_n)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    if folds and "slack" in s.extra:
        rest_pos = np.einsum("nk,nki->ni", s.weights, sheet.rest[s.particles]) + s.rest_delta
        stretch_x = scl[:, 0] / np.maximum(s.local_scale[:, 0], 1e-12)
        normals = slack_folds(s, rest_pos, stretch_x, normals, rot[:, :, 0], scale=slack_scale)
    opacity = np.asarray(s.opacity, np.float64)
    if fade_compression and not at_rest:
        opacity = stretch_opacity(opacity, stretch)
    return SplatView(pos, rot, scl, opacity, normals, rot, stretch)


def make_view_fn(
    rest_points: np.ndarray | None = None,
    sheet: SkinSheet | None = None,
    fitting: bool = True,
    slack_scale: float = 1.0,
) -> ViewFn:
    """A view function for whichever binding the splats use. ``fitting`` turns off
    wrinkles (they are a render-time effect, not part of the fitted material)."""

    def view(posed_points, posed_normals, s):
        if isinstance(s, SheetSplats):
            if sheet is None:
                raise ValueError("sheet-bound splats need the character's skin sheet")
            return sheet_view(sheet, s, posed_points, posed_normals, folds=not fitting, slack_scale=slack_scale)
        if rest_points is None:
            raise ValueError("triangle-bound splats need the rest body points")
        return splat_view(rest_points, posed_points, s, wrinkles=not fitting, fade_compression=posed_points is not None)

    return view


def neighbour_groups(s) -> np.ndarray:
    """(N, K) ids of the nodes each splat hangs from (body points or sheet particles); splats
    sharing a node are neighbours for smoothing."""
    if isinstance(s, SheetSplats):
        return np.asarray(s.particles, np.int64)
    if isinstance(s, SplatSet):
        return np.asarray(s.triangle, np.int64)
    raise TypeError(f"unknown splat binding {type(s).__name__}")


def rest_points_of(ch) -> np.ndarray:
    """The nodes the skin splats hang from at rest: sheet particles or body points."""
    if isinstance(ch.splats, SheetSplats):
        return ch.sheet.rest
    return ch.body.points


def render_view_fn(ch) -> ViewFn:
    """The view function for rendering a character (wrinkles and slack folds on)."""
    from .stretch import slack_scale_for

    return make_view_fn(rest_points_of(ch), ch.sheet, fitting=False, slack_scale=slack_scale_for(ch))


def is_sheet_bound(ch) -> bool:
    return isinstance(ch.splats, SheetSplats) and ch.sheet is not None


def posed_nodes(ch, pose: dict | None, device: str | None = None) -> tuple[np.ndarray | None, np.ndarray | None]:
    """(points, normals) of the nodes the skin splats hang from at ``pose``
    (``{joint: [x, y, z] degrees}``); (None, None) at rest.

    Sheet-bound skin is posed by the flesh solver (:func:`splatchar.flesh.pose.pose_skin`:
    settled skin, slide and fat sag included, no jiggle), so it needs Warp. Triangle-bound
    splats follow the body's linear blend skinning, as before; normals then come from
    the posed triangles."""
    if not pose:
        return None, None
    if is_sheet_bound(ch):
        from ..flesh.pose import pose_skin

        skin = pose_skin(ch, pose, device=device)
        return skin.points, skin.normals
    from .render import pose_points

    return pose_points(ch, pose), None


def body_points_from_sheet(ch, posed_sheet: np.ndarray | None, k: int = 4) -> np.ndarray:
    """Body mesh points carried along by the posed skin sheet: each vertex moves with the
    distance-weighted mean displacement of its k nearest rest particles. Good enough for
    coverage masks and camera framing; the sheet, not this mesh, is what renders."""
    rest = np.asarray(ch.body.points, np.float64)
    if posed_sheet is None:
        return rest
    from scipy.spatial import cKDTree

    d, ids = cKDTree(ch.sheet.rest).query(rest, k)
    w = 1.0 / np.maximum(d, 1e-6)
    w /= w.sum(1, keepdims=True)
    disp = np.asarray(posed_sheet, np.float64) - ch.sheet.rest
    return rest + np.einsum("nk,nki->ni", w, disp[ids])

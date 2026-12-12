# SPDX-License-Identifier: GPL-3.0-or-later
"""Hardware shapes: boxes, and buckle frames a strap passes through.

A frame is a rectangular ring in its local xy plane with its opening along local z, ``bar`` wide;
with two slots a centre bar runs along x between them (a slide). The ZOZO backend meshes it as one
solid (``cloth_zozo.frame_mesh``); VBD builds it from its bars as boxes on one rigid body.
"""

from __future__ import annotations

from ..scene.scene import Hardware

SHAPES = ("box", "frame")


def check(h: Hardware) -> None:
    """Raise ValueError if a hardware piece's shape cannot be built."""
    if h.shape not in SHAPES:
        raise ValueError(f"hardware {h.name!r}: unknown shape {h.shape!r}; choose from {list(SHAPES)}")
    if any(e <= 0 for e in h.half_extents):
        raise ValueError(f"hardware {h.name!r}: half extents must be positive")
    if h.shape == "frame":
        hx, hy, _ = h.half_extents
        if h.slots not in (1, 2):
            raise ValueError(f"hardware {h.name!r}: a buckle frame has one or two slots")
        bars_y = 2 if h.slots == 1 else 3
        if not (0 < h.bar < hx and bars_y * h.bar < 2 * hy):
            raise ValueError(f"hardware {h.name!r}: the frame's bars leave no opening")
        if h.prong and (h.slots != 1 or not 0 < h.prong < 2 * (hx - h.bar)):
            raise ValueError(f"hardware {h.name!r}: a prong goes across a one-slot frame and must leave room beside it")
    elif h.prong:
        raise ValueError(f"hardware {h.name!r}: only a frame has a prong")
    if h.keys and not h.fixed:
        raise ValueError(f"hardware {h.name!r}: keys move a fixed piece; free pieces move with the cloth")


def opening(h: Hardware) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Each slot of a frame as ((x min, x max), (y min, y max)) in the frame's local coordinates."""
    hx, hy, _ = h.half_extents
    xr = (-hx + h.bar, hx - h.bar)
    if h.slots == 1 and h.prong:
        yr = (-hy + h.bar, hy - h.bar)
        return [((xr[0], -h.prong / 2), yr), ((h.prong / 2, xr[1]), yr)]
    if h.slots == 1:
        return [(xr, (-hy + h.bar, hy - h.bar))]
    return [(xr, (-hy + h.bar, -h.bar / 2)), (xr, (h.bar / 2, hy - h.bar))]


def hardware_boxes(h: Hardware) -> list[tuple[tuple[float, float, float], tuple[float, float, float]]]:
    """The piece as boxes (centre, half extents) in its local coordinates."""
    check(h)
    hx, hy, hz = h.half_extents
    if h.shape == "box":
        return [((0.0, 0.0, 0.0), (hx, hy, hz))]
    b = h.bar
    boxes = [
        ((-hx + b / 2, 0.0, 0.0), (b / 2, hy, hz)),  # sides along y
        ((hx - b / 2, 0.0, 0.0), (b / 2, hy, hz)),
        ((0.0, -hy + b / 2, 0.0), (hx - b, b / 2, hz)),  # ends along x, between the sides
        ((0.0, hy - b / 2, 0.0), (hx - b, b / 2, hz)),
    ]
    if h.slots == 2:
        boxes.append(((0.0, 0.0, 0.0), (hx - b, b / 2, hz)))
    if h.prong:
        boxes.append(((0.0, 0.0, 0.0), (h.prong / 2, hy - b, hz)))  # the tongue, between the end bars
    return boxes


def volume(h: Hardware) -> float:
    """The piece's solid volume [m^3]."""
    return float(sum(8.0 * he[0] * he[1] * he[2] for _, he in hardware_boxes(h)))

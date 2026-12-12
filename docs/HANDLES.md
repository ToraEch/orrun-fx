# Viewport handles

Select a node and its handles appear in the viewport: drag them instead of typing numbers. When a node has
more than one handle (Transform Geometry has Translate, Rotate, Scale and Pivot), chips at the bottom of the
viewport pick the one shown; the choice is remembered per node type.

| Kind | Looks like | Parts | Nodes |
| --- | --- | --- | --- |
| Move | red, green and blue arrows, plane squares, a white centre | x, y, z, xy, xz, yz, center | Rigid Box, Transform, Grid, Box, Sphere, Line, Transform Geometry (and its pivot) |
| Box | a yellow box with a dot on each face | -x ... +z, center | Tank, Fluid Block, Group Create (corners); Rigid Box, Grid, Box (centre and size: faces grow both sides) |
| Radius | a ring and six dots | radius | Sphere |
| Scale | axis lines ending in cubes, a centre for even scaling | x, y, z, uniform | Transform Geometry |
| Rotate | three rings, one per angle | x, y, z | Transform Geometry |
| Vector | an arrow from the origin to the tip | tip | Line (direction and length) |

- The part under the mouse turns white. A handle grabs the click before the active tool, so the select and
  move tools still work everywhere else.
- While you drag, the displayed node recooks live (on a copy of the graph, at most 30 times a second); the
  edit is applied once, on release, as one undo step.
- A channel with keyframes gets a key on the current frame; a channel driven by an expression is refused with
  the reason (edit the expression instead).
- Handles stay about 90 logical pixels long at any zoom, and their lines are drawn as triangles of a fixed
  pixel width times the screen's device pixel ratio, so they are as easy to see and grab on a 4K screen as on
  a laptop.
- Rotate rings are drawn in the frame where each Euler angle acts (Z about world Z, Y after Z, X after both),
  so dragging a ring changes exactly that one angle.

## For agents and scripts

`get_handles(node, frame)` lists a node's handles: kind, the parameters each drives, where it sits, its parts
(and face centres, radius, tip). `move_handle(node, handle, part, to=[x, y, z] | by=..., frame)` drags one:
`to` is a world point, `by` an offset (degrees for a rotate ring).

## Adding a handle to a node

Add a `HandleSpec` for the node type in `core/handles.py` (`HANDLES`). The window, the MCP tools and the tests
pick it up; `tests/core/test_handles.py` checks that every handle names real parameters.

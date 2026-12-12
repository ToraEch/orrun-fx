# Geometry, attributes and groups

A `geometry` wire carries points, primitives and their attributes, the model every procedural FX tool uses (from the public docs of Houdini and Blender geometry nodes). Attribute and group nodes change it; **Copy to Points** turns points into rigid bodies for a solver, and **Objects to Points** turns objects into points, so the two worlds mix.

![Spreadsheet showing scattered points filtered by a group](screenshots/houdini-core/p1-spreadsheet-group.png)

Code: `orrunfx/core/geometry.py` (the data), `orrunfx/core/geo_nodes.py` (the nodes), `orrunfx/app/spreadsheet.py` (the panel). Commands: `describe_geometry`, `get_geometry` (MCP tool group `geometry`).

## The model

| Element | What it is | Typical attributes |
| --- | --- | --- |
| **point** | A position `P` | `pscale`, `scale`, `v`, `N`, `Cd`, `density`, `name` |
| **vertex** | A corner of a primitive; refers to a point | `uv`, split normals |
| **prim** | A polygon (closed) or polyline (open) made of vertices | `name`, `piece`, `material` |
| **detail** | One set of values for the whole geometry | `wind`, `frame` |

Attribute types: `float` and `int` with 1 to 4 values (`P`, `v`, `N` are float with 3), and `string`. Values are NumPy arrays, one row per element, so nodes run vectorised and can hand the same buffers to Warp kernels.

**Groups** are named subsets of points, vertices or prims (boolean masks). Every group field takes a group name, element numbers (`0-9 20 40-60:2`) or `!name` for everything outside a group; several words are joined.

## Decisions

| Decision | Why |
| --- | --- |
| Geometry on a wire is never changed in place; a node copies, then edits. | The cook cache shares upstream results; in-place edits would leak between nodes. |
| Random values are keyed by seed and element number (splitmix64), not drawn in sequence. | Adding points never changes the values of points already there, and results match on every machine. |
| Scatter uses NumPy's PCG64 with the seed. | Same seed, same points everywhere. |
| Objects are shown as points (name, kind, density, v, scale) in the spreadsheet and by `get_geometry`. | One inspector for every node; agents read objects and geometry the same way. |
| Any node can be inspected, wired to the Output or not. | Look at a branch while building it, like Houdini's display flag. The inspect cook uses its own cache, so it never disturbs the scene's. |
| A broken geometry node is reported with its name and the reason (missing attribute, bad group). | The same rule as every other edit: say what to fix. |

## Nodes

| Group | Nodes |
| --- | --- |
| Geometry | Grid, Box, Sphere, Line, Objects to Points |
| Attributes and groups | Attribute Create, Attribute Randomize, Attribute Promote, Attribute Delete, Group Create, Blast, Transform Geometry, Merge Geometry, Scatter, Copy to Points |

Copy to Points reads `pscale` (uniform size), `scale` (x, y, z), `density`, `v` (velocity), `name` and `sound_material` from the points; the node's values fill in what the points lack. At most 20,000 boxes per node.

## The Spreadsheet

The Spreadsheet panel (tabbed with the Node Editor; open in the Layout and FX workspaces) shows the node selected in the node editor, or a pinned one. Tabs switch between Points, Vertices, Primitives and Detail; the group field filters rows; group membership shows as columns. Only the rows on screen are formatted, so a million points scroll freely.

## For agents

```
describe_geometry(node="steel")
get_geometry(node="steel", element="point", group="heavy", start=0, count=100, attributes=["P", "density"])
```

See the recipe "Geometry with attributes" in the agent guide.

## Next

Keyframes and expressions on parameters (phase 2) will let attribute values follow time and other parameters; display, bypass and template flags (phase 3) show a node's geometry in the viewport.

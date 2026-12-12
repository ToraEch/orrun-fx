# The procedural node graph

The graph is how a scene is made. Nodes make objects, change them and hand them to solvers; cooking the graph gives the scene the solvers run.

```
graph  ──cook──▶  scene (tank, objects, coupling)  ──build──▶  simulation  ──step──▶  frames
```

![A row of boxes made with Array and Randomize nodes](screenshots/app-procedural-graph.png)

Code: `orrunfx/core/nodegraph.py`. Commands: `describe_node_types`, `describe_graph`, `graph_status`, `create_node`, `delete_node`, `get_node`, `set_node_param`, `connect`, `disconnect`, `set_node_layout`.

## Decisions

| Decision | Why |
| --- | --- |
| **The graph is the source of truth; the scene is its cooked result.** A scene file stores the graph, and the cooked objects beside it. | One place to edit. Old commands (`create_object`, `set_param`, `set_tank`, `set_coupling`) still work: they edit the matching nodes. Scene files from before the graph get the simplest graph that cooks to the same scene. |
| **A node type is one small pure function** registered with `@node`: typed sockets, a parameter schema (limits, units, slider ranges) and `cook(ctx, inputs, params)`. | An artist, a TD or an agent adds a node by writing one function. The UI, the MCP API and validation all come from the declaration. |
| **Data wires and relation wires.** Data wires carry values downstream and may not form loops. Relation wires (coupling) tie two solvers together and may point both ways. | Two-way coupling is a cycle; treating it as data would make the graph uncookable. This is also where constraints between objects will go. |
| **Cooking is cached by content.** A node's key hashes its type, id, parameters and the keys of everything upstream. | Only nodes downstream of an edit recook; moving a node recooks nothing; undo is instant; the same graph cooks to the same scene on every machine. |
| **Edits are checked before they land.** An edit that cannot cook (type mismatch, loop, a value past its limits, a missing input on a live path) is refused with the reason, and nothing changes. | An agent or a slip of the mouse cannot leave the scene broken. Each accepted edit is one undo step. |
| **Objects are named by the node that makes them.** A source node's object carries the node's id; Array copies are `name.001`, `name.002`, … | Selections, caches and agents can refer to an object across recooks. A copy knows which node made it, so the UI and errors can point there. |
| **Randomness is keyed by seed and object name.** | Adding or removing other objects never reshuffles the ones already there. |
| **The simulation is rebuilt only when the cooked scene changes.** | Layout edits, loose nodes and no-op edits keep the cooked frames. |

## Node types today

| Group | Nodes |
| --- | --- |
| Objects | Rigid Box, Breakable, Fluid Block, Tank |
| Modify | Merge, Transform, Array, Randomize, Set Density, Sound Material, Fracture, Glue |
| Geometry | Grid, Box, Sphere, Line, Objects to Points (see [GEOMETRY.md](GEOMETRY.md)) |
| Attributes and groups | Attribute Create, Attribute Randomize, Attribute Promote, Attribute Delete, Group Create, Blast, Transform Geometry, Merge Geometry, Scatter, Copy to Points |
| Solvers | Rigid Solver, Fluid Solver |
| Output | Output (one per graph) |

One `objects` wire can carry any mix of rigid bodies, fluids and tanks. A solver takes its own kind from what arrives, uses tanks as colliders and warns about the rest.

## Flags and badges

Every node with geometry or objects has three flags, drawn as thin strips on its edges (click a strip, or select
the node and press the hotkey):

| Flag | Strip | Key | What it does |
| --- | --- | --- | --- |
| Bypass | left | Q | The node passes its first matching input through unchanged, as if it were not there. Solvers and the Output cannot be bypassed. |
| Template | right, inner | W | The viewport also shows the node as a faint purple wireframe, for reference. Any number of nodes. |
| Display | right, outer | R | The viewport shows this node's geometry or objects (faces, edges, points, object boxes). One node at a time; the simulation still comes from the Output. |

Badges show each node's state at the current frame: a red dot and outline when the node does not cook (the tooltip
says why), a faded red dot when it waits on a broken node upstream, and a clock when it changes over time
(keyframes or expressions, on it or upstream). Agents use `set_node_flag(node, flag, on)` and
`get_node_status(frame)`; flags are saved in the scene file and undo like any edit.

Viewport lines for these overlays are drawn as screen-space triangles of a fixed pixel width scaled by the screen's
device pixel ratio, so they stay visible on a 4K screen (core-profile OpenGL only promises 1 px lines).

## Limits for now

- One solver of each kind and one tank reach the Output.
- A wire on a live path must have its input connected before the edit is accepted, so to insert a node: create it, wire its input, then wire its output.
- Scene settings (frame rate, gravity, device) live on the scene, not in the graph.

## Where it goes next

1. **Geometry on the wire.** Done for points and polygons with attributes and groups ([GEOMETRY.md](GEOMETRY.md)); volumes and GPU kernels next.
2. **Time.** Keyframed and expression-driven parameters are done ([ANIMATION.md](ANIMATION.md)); nodes after the solvers (mesh the fluid, cache, export) cooked per frame are next.
3. **Error states.** Done for badges: a broken node is named and the nodes after it marked ([Flags and badges](#flags-and-badges)). Next: accept some edits that break a node instead of refusing them.
4. **Subgraphs and assets.** Group nodes, expose parameters, save as a reusable preset node (the "spell" presets).
5. **Per-pair coupling and constraints** as relation wires between objects, not only between solvers.

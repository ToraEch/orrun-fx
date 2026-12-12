# Keyframes and expressions

Any number parameter of any node can change over time, with **keyframes**, an **expression**, or both, the way Houdini channels and Blender F-curves work (from their public docs).

![Curves editor with two keyed channels and an expression, keyed fields in Properties](screenshots/houdini-core/p2-curves.png)

Code: `orrunfx/core/animation.py` (curves and the expression language), `Graph.params_at` / `channel_value` in `nodegraph.py`, `app/curve_editor.py` (Curves editor). Commands (MCP group `animation`): `set_keyframe`, `delete_keyframe`, `set_keyframes`, `set_expression`, `clear_animation`, `get_animation`, `evaluate_param`, `sample_channel`.

## Channels

A number parameter is one channel (`density`); a vector parameter has one channel per component (`position.x`, `position.y`, `position.z`), so you can animate height without touching x and y. Lists (drop-downs), text and on/off parameters are not animated.

## Keyframes

`[frame, value, interpolation]`. The interpolation says how the curve leaves the key:

| Interpolation | Curve to the next key |
| --- | --- |
| `constant` | holds, then jumps |
| `linear` | straight line |
| `smooth` (default) | smooth, never overshooting either key (clamped Catmull-Rom tangents) |
| `ease` | flat at both keys (slow in, slow out) |

Before the first key and after the last, the value holds. Whole-number parameters round.

## Expressions

A small, safe subset of Python, evaluated every frame. Only numbers, arithmetic, comparisons, `a if c else b` and these names work, so a scene file can never run code:

| Name | Meaning |
| --- | --- |
| `F`, `T`, `FPS` | frame, time in seconds, frames per second |
| `value` | the channel's keyed value at this frame (or its plain value) |
| `ch("node.param")`, `ch("node.param.z")` | another parameter at the same frame (a channel reference) |
| `pi`, `e` | constants |
| `sin cos tan asin acos atan atan2 sqrt exp log pow abs min max floor ceil round sign radians degrees` | maths |
| `clamp(x, lo, hi)`, `lerp(a, b, t)`, `fit(x, a, b, c, d)`, `smoothstep(a, b, x)` | shaping |
| `noise(x, seed)`, `rand(x, seed)` | smooth noise in [-1, 1], repeatable random in [0, 1) |

Examples: `800 + 200 * sin(F / 8)`, `value + noise(T * 4) * 0.05`, `ch("crate.position.z") + 0.2`, `fit(F, 0, 48, 0, 2)`.

An expression is checked when it is set: a typo, an unknown name, a reference to a missing node, a loop of references (`a` reads `b` reads `a`) or a value past the parameter's limits is refused with the reason, and nothing changes. A value that leaves the limits only at a later frame is reported with that frame when the node cooks there.

## How time reaches the nodes

- Cooking takes a frame. A node's cache key hashes its values **at that frame**, so a node recooks only when its values actually change between frames, and unanimated nodes never recook.
- Geometry nodes cook at the timeline frame: the Spreadsheet (and `get_geometry(frame=...)`) follow the playhead.
- **Simulations start from the scene cooked at frame 0.** An animated rigid box's position sets where it starts. Solvers that read animated values on every step (wind, emission rate, stiffness over time) come with the force and emitter nodes.

## In the app

- **Properties:** every number field has a keyframe button. A hollow diamond adds a key on the current frame; a filled one (a key on this frame) removes it; a dot inside means the channel is animated; an *f* means an expression. Animated fields have a coloured left edge (yellow on a key, green when animated, teal for an expression). Editing an animated field keys the current frame. Right-click a field for Insert/Delete keyframe, Add/Edit expression and Clear animation.
- **Curves editor** (tabbed with the Node Editor and Spreadsheet): the selected node's channels as curves. Drag keys (Shift: value only, Ctrl: frame only), double-click a curve to add a key, right-click a key for its interpolation or Delete, X deletes the selected key. Several channels are each scaled to fit (N, or the header button, toggles this). Expression channels draw dashed.
- **Timeline:** the selected node's keys show as diamonds on the ruler.

## For agents

```
set_keyframe(node="crate", param="position", component="z", frame=0, value=1.0)
set_keyframe(node="crate", param="position", component="z", frame=24, value=0.2, interpolation="ease")
set_expression(node="crate", param="density", expression="800 + 200 * sin(F / 8)")
get_animation(node="crate")
sample_channel(node="crate", param="position", component="z", start=0, end=24, step=6)
```

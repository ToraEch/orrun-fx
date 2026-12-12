# Workspaces: Poly and Splat

*December 2026. Design for the two character workflows in the app, and the phases that build it.*

Orrun FX characters have two first-class pipelines on one shared core
([merge plan](characters/orrun-fx-merge-plan.md)): the same body (anatomy field, shape, pose, skin and fat
sim, implants) gives a **posed mesh** (Cycles finals, Substance, cloth colliders) and **posed surfels** (the
splat renderer, the Splat Painter, field modeling). Some artists will live in one, some in both. The app
gives each pipeline its own workspace, and makes switching between them free: nothing is converted,
copied or re-imported, because there is only one character.

![Poly workspace](screenshots/app-workspace-poly.png)

![Compare: posed mesh and posed surfels side by side](screenshots/app-workspace-compare.png)

## Principles

1. **One character, two views.** The character is one object. A workspace changes what you look at and
   which tools are at hand, never the data. Selection, frame, camera and undo history carry across.
2. **You always know where you are.** Each pipeline has an identity colour (`pipe.poly` mint,
   `pipe.splat` pink, in `theme.py`, both pass WCAG AA on every surface). It shows on the workspace tab
   (icon and underline), the viewport chip (`POLY` / `SPLAT`), the lit output card and the outliner row.
   Colour is never alone: the chip, labels and icons say the same thing.
3. **Both outputs stay visible.** The Character area and the outliner always list both outputs of a
   character with their state (ready, not yet), so a Poly artist sees when the surfels are stale and a
   Splat artist sees the mesh.
4. **Workspaces are data.** `src/orrunfx/app/workspaces.py` is a table: areas, pipeline, how characters
   show, shortcut, hint. Adding a workspace is adding a row; tests check the table.
5. **Your layout is yours.** Each workspace remembers how you arranged it, also between sessions
   (Qt settings, versioned so an older layout never restores into a newer window).

## Layouts

Tabs, grouped by a thin rule: **Layout** · **Poly · Splat** · **Cloth · FX · Review**.

| Workspace | Areas | Characters show as | For |
| --- | --- | --- | --- |
| Layout (Ctrl+1) | Outliner, Activity, Properties, Node Editor, viewport, timeline | last choice | building and simulating the scene |
| Poly (Ctrl+2) | Outliner, **Character**, Properties, viewport, timeline | Mesh | the posed mesh: Cycles look, UDIM textures, cloth colliders |
| Splat (Ctrl+3) | Outliner, **Character**, Properties, viewport, timeline | Surfels | the posed surfels: splat look, painting, field modeling |
| Cloth | (greyed out until cloth draws in the viewport) | | |
| FX (Ctrl+4) | Outliner, Properties, Node Editor | last choice | effects networks |
| Review (Ctrl+5) | viewport and timeline only | last choice | watching the shot |

Ctrl+PgUp and Ctrl+PgDn step through the tabs (as in Blender); the command palette (Ctrl+K) lists every
workspace with its hint.

### Shared versus specific

| Shared by Poly and Splat | Poly only | Splat only |
| --- | --- | --- |
| The character object, its package, shape, pose source, skin and fat sim, implants | Mesh shading modes: solid, wire, UDIM texture, collider proxy (phase 3) | Surfel display: discs, density heat map, opacity, normals (phase 3) |
| Character area: picker, both output cards, shared body rows | Bake to UDIM, Substance round trip, Cycles skin material (with the P track) | Splat Painter brushes and layers (with the painter work) |
| Outliner, timeline, camera, selection, undo | Collider preview for cloth | Field-modeling cages and SDF ops (with the S track) |
| Viewport **Show** switch: Mesh, Surfels, Compare | | |

### How one character shows in both

- **Outliner:** a *Characters* group; each character has two child rows, *Posed mesh* and *Posed surfels*.
  The row of what the viewport shows is lit in its pipeline colour; an output that is not built yet is greyed
  with a tooltip saying why.
- **Character area:** the same area in both workspaces. Two output cards; the card of the workspace you are
  in is lit (coloured edge), the other stays readable.
- **Viewport Show switch:** Mesh, Surfels or **Compare** (phase 2: mesh and surfels side by side with one
  linked camera, to check the two outputs agree). Entering Poly or Splat sets its own view; you can override
  it inside the workspace; Layout, FX and Review keep your last choice.
- **Final output:** which output a shot renders for finals stays a per-character setting (default: mesh, per
  the go/no-go), set in the Character area once the character object lands (phase 2).

## Phases

Each phase is one PR, merged on green, with UI tests, the UI monkey test and screenshots.

| Phase | What | Depends on |
| --- | --- | --- |
| **W1. Workspaces** (PR 66) | Workspace table; Poly and Splat tabs with identity colour; Character area with both output cards and an empty state; characters in the outliner with both outputs; Show switch; viewport hint in an empty character workspace; Ctrl+1..5, Ctrl+PgUp/PgDn, palette entries; layouts saved between sessions; Import Character (Ctrl+I) from File, the area and the palette | nothing (imports InsideOut packages through `import_character`) |
| **W2. One character, two views** | Viewport draws character meshes (clay shaded, posed per frame) and surfels (round splats on the skin's tangent plane), in the GPU and the software viewport; Compare splits the view in two with one camera and labels each half with its output and count; Final Render switch per character in the Character area; frame-all includes characters | the shared character core (`Character` object, posed mesh and surfels from `splatchar`) for surfels; meshes work on imported packages first |
| W3. Workspace tools | Poly: shading modes, UDIM and collider overlays, bake and export actions. Splat: density and opacity views, painter brushes, field-modeling cages, through the `char_look` and `char_model` commands | S2 (painter and field modeling commands), P1 (mesh export) |
| W4. Polish | Smooth transition when switching (cross-fade under 150 ms), first-run choice "I work with polygons / splats / both" that sets the default workspace, remappable workspace keys, family tree tab | W2 |

### Where the geometry comes from (W2)

`src/orrunfx/app/character_view.py` gathers it on the worker thread into each frame's snapshot:

- a core character (`scene.characters`): `sim.solvers["character"].skin(name)` and `skin_faces(name)` give the
  posed mesh, `surfels(name)` gives `centres`, `normals`, `radii`, `albedo`. Its `output` field
  (`"mesh"` or `"surfels"`) is the Final Render setting.
- a character package imported as a body (`mesh_collider` with a USD source): its collision mesh, posed with
  UsdSkel at the nearest time code. It has no surfels, so Compare says so on the right half.

## Tests

- `tests/app/test_workspaces.py`: table consistency, identity per workspace, switching keeps scene,
  selection and frame, show-mode rules, shortcuts, palette, empty state, importing the real InsideOut test
  package (outliner rows, output cards, undo), layouts kept between sessions, old layouts ignored.
- `tests/app/test_character_view.py`: gathering from a package (posed through a shot) and from a core
  character's solver (a failing solver never breaks the viewport), the Compare split (each half draws its own
  output, clicks map to the right half), hidden characters, the Final Render switch, a character drawn in the
  window. `tests/app/test_gl_viewport.py` checks the GPU drawing of both outputs where OpenGL 3.3 exists.
- `tests/stress/test_ui_monkey.py`: workspace keys, the Show switch, importing and picking characters join
  the random sessions.

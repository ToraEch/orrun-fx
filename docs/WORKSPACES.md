# Workspaces: Poly and Splat

*December 2026. Design for the two character workflows in the app, and the phases that build it.*

Orrun FX characters have two first-class pipelines on one shared core
([merge plan](characters/orrun-fx-merge-plan.md)): the same body (anatomy field, shape, pose, skin and fat
sim, implants) gives a **posed mesh** (Cycles finals, Paint on UDIM maps, cloth colliders) and **posed surfels** (the
splat renderer, Paint, field modeling). Some artists will live in one, some in both. The app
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

Tabs, grouped by a thin rule: **Layout** · **Character · Poly · Splat** · **Cloth · FX · Review**.

| Workspace | Areas | Characters show as | For |
| --- | --- | --- | --- |
| Layout (Ctrl+1) | Outliner, Activity, Properties, Node Editor, viewport, timeline | last choice | building and simulating the scene |
| Character (Ctrl+2) | **Create** (left), viewport, Outliner, **Character**, timeline | last choice | making characters: body and face sliders, presets, tier, background batches |
| Poly (Ctrl+3) | Outliner, **Character**, Properties, viewport, timeline | Mesh | the posed mesh: Cycles look, UDIM textures, cloth colliders |
| Splat (Ctrl+4) | Outliner, **Character**, Properties, viewport, timeline | Surfels | the posed surfels: splat look, painting, field modeling |
| Cloth (Ctrl+7) | **Pattern** (2D pattern window, left of the Outliner), viewport, Outliner, Properties, timeline | last choice | garments: draw and sew panels, pick fabrics, simulate (docs/CLOTH.md "The 2D pattern window") |
| FX (Ctrl+5) | Outliner, Properties, Node Editor | last choice | effects networks |
| Review (Ctrl+6) | viewport and timeline only | last choice | watching the shot |

Ctrl+PgUp and Ctrl+PgDn step through the tabs (as in Blender); the command palette (Ctrl+K) lists every
workspace with its hint.

### Shared versus specific

| Shared by Poly and Splat | Poly only | Splat only |
| --- | --- | --- |
| The character object, its package, shape, pose source, skin and fat sim, implants | Mesh shading modes: solid, wire, UDIM texture, collider proxy (phase 3) | Surfel display: discs, density heat map, opacity, normals (phase 3) |
| Character area: picker, both output cards, shared body rows | Paint on UDIM maps, Cycles skin material (with the P track) | Paint on surfels: the same layers and brushes as Poly (docs/PAINTER_PARITY.md) |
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

## Creating characters in the app

*Added 12 December 2026 (Tora asked). Characters are created in Orrun FX, not in a Blender add-on. Blender keeps
only the bridge (P4: animate there, simulate here).*

### Where creation lives: a Character workspace

The character group of tabs becomes **Character · Poly · Splat**:

- **Character** (new): everything both pipelines share. Make a character, shape the body and face, set its
  family, pick its tier, test it in motion. The viewport Show switch still works here (Mesh, Surfels, Compare),
  so you see both outputs while you shape.
- **Poly** and **Splat** stay as built in W1 and W2: the work that only one output has (mesh shading, UDIM,
  colliders; surfel density, painting, field modeling).

So a character is created once, in one place, and both outputs follow it. Nothing is created per pipeline.

### New character flow

File > New Character (Ctrl+Shift+N), the Character area's **+**, or the empty-state card. A three-step sheet
over the viewport, every step with a live preview:

1. **Start from**
   - *Base body*: the MHR body (Apache-2.0, A-pose, metres) with its anatomy (Z-Anatomy field, CC BY-SA subset).
     A few starting points (neutral, broad, slight, older) are just shape presets.
   - *A family*: a child of two characters already in a family file (blend and variation, below).
   - *A sculpt or scan*: an OBJ (from Blender or anything else) that the body is fitted to (`fit_body_shape`,
     P3), so polygon modelers keep their tools.
   - *An existing package*: an Orrun or InsideOut package, as today's Import.
2. **Outputs and tier**: Poly, Splat or both (default both), and **Hero** or **Background**. Background asks
   "one, or a batch of N?" (below).
3. **Name and place**: the package folder in the project. Publishing makes the package (`create_mhr_character`)
   and adds a `character` object to the scene (`create_object("character", package=…, tier=…, output=…)`).

### Body, face and family controls

All three are panels of the Character area in the Character workspace. Every control is an engine command, so an
agent can do over MCP exactly what a person does in the UI, and every change is one undo step.

| Panel | Controls | Engine |
| --- | --- | --- |
| **Body** | Plain sliders: height, weight, muscle, body fat, age, shoulder, waist, hip, leg length. Under *Advanced*, the 45 raw MHR shape components. *Anatomy*: fat thickness by region, muscle size, implants. *Flesh*: jiggle, skin slide, preset (the core's `flesh` settings) | Needs a **live shape setting** on the character (see "Asked of the core" below). Anatomy edits use `set_muscle`, `add_organ`, `fit_body_shape` |
| **Face** | Region sliders: brow, eyes, nose, cheeks, jaw, chin, ears, lips, all driven by the face part of the MHR shape space. An *Expressions* strip (MHR's 72 expression shapes) to check the face moves well. Fine detail goes through **Pull** on the surface, the same tool in both pipelines | Live shape setting (face part); `model_pull` for detail |
| **Family** | A small tree: parents, children, siblings. Per child: *resemblance* (overall and per parent), *variation*, *seed*. Per trait: inherit, pin, freeze or override, with a badge on every control that is inherited (click it to see from whom). Editing a parent updates its children live and flashes the ones that changed | `family_*` commands (PR 67): `family_add_child`, `family_set_member`, `family_set_trait`, `family_resolve` |
| **Motion test** | A range-of-motion clip and a walk on the timeline, so the flesh sim, skin slide and jiggle can be judged before the character goes into a shot | the character's pose `keys` |
| **Look** | Skin tone, a concept image to fit to, smart materials. Splat look work continues in the Splat workspace (Splat Painter), Poly look work in the Poly workspace (UDIM, Substance) | `make_concept_kit`, `fit_appearance`, `paint_*` |

### Hero and background

The tier is set when the character is made and can be changed later; each output reads it.

| | Hero | Background |
| --- | --- | --- |
| Skin and fat sim (core tiers) | `hero`: 200k-particle skin sheet, full anatomy, jiggle (about 30 ms a frame on a 4090) | `background`: 20k particles on the light anatomy (about 6 ms). Far away it drops to `crowd` (skinned field) or `far` (plain skinning), chosen by distance to the camera |
| Poly output | MHR LOD 1 mesh carried by the skin sheet, 4K UDIM bake, Cycles skin shader with SSS | a lower LOD mesh, 1K textures, a shared skin material per family or crowd |
| Splat output | about 200k surfels on the skin sheet (sheet binding), film-look shading (S1) | about 20k–40k surfels, triangle binding, simpler shading |
| Look | its own concept fit and hand painting | variations of a family or crowd look (smart materials, tone and detail varied by seed) |
| Made | one at a time, by hand | one, or **in batches** |

**Batches (background only).** "Make N" from a family (N children of the chosen parents) or from ranges (for
example height 160–190 cm, ages 20–60, three skin-tone groups), with a seed. The batch shows as one group in the
outliner ("Villagers, 24"), with a contact sheet in the Character area: click one to tweak it, **Reroll** to
replace it, **Promote to hero** to give it the hero tier and its own look. A batch shares one look set and one
anatomy, so 24 characters cost far less than 24 heroes.

### Asked of the core

To build this, the character core needs, beyond the contract above:

1. A **live shape setting** on the character object (the MHR shape coefficients, plus a mapping from the plain
   body and face sliders to them), applied without republishing the package on every slider move. Republishing
   happens once, when you press Publish or save the scene.
2. Shape presets and the slider mapping as data (fitted from the MHR shape space), so the UI and agents use the
   same ones.
3. A **batch** command: N characters from a family or from ranges plus a seed, returning their names.
4. Per-tier output settings (mesh LOD, surfel count, binding), read from the character's tier.

### Where it sits in the phases

| Phase | What |
| --- | --- |
| W1 | Workspaces (PR 66) |
| W2 | One character, two views (PR 72) |
| **W3. Create** | Character workspace; New Character dialog; Body, Face, Tier and Batch pages in the Create area; background batches with a contact sheet, reroll and promote (the creation commands include the batch, so batches moved here from W4) |
| **W4. Families** | Family tab on the `family_*` commands (family tree, inherit, family presets, family batches); Motion test panel |
| W5. Workspace tools | was W3: Poly and Splat tools (needs P1 and S2) |
| W6. Polish | was W4: transitions, first-run choice of pipeline, remappable keys |

## Phases

Each phase is one PR, merged on green, with UI tests, the UI monkey test and screenshots.

| Phase | What | Depends on |
| --- | --- | --- |
| **W1. Workspaces** (PR 66) | Workspace table; Poly and Splat tabs with identity colour; Character area with both output cards and an empty state; characters in the outliner with both outputs; Show switch; viewport hint in an empty character workspace; Ctrl+1..5, Ctrl+PgUp/PgDn, palette entries; layouts saved between sessions; Import Character (Ctrl+I) from File, the area and the palette | nothing (imports InsideOut packages through `import_character`) |
| **W2. One character, two views** | Viewport draws character meshes (clay shaded, posed per frame) and surfels (round splats on the skin's tangent plane), in the GPU and the software viewport; Compare splits the view in two with one camera and labels each half with its output and count; Final Render switch per character in the Character area; frame-all includes characters | the shared character core (`Character` object, posed mesh and surfels from `splatchar`) for surfels; meshes work on imported packages first |
| **W3. Create** | Character tab (Ctrl+2) with a Create area on the left. **New Character** (Ctrl+Shift+N, File menu, the empty state): name, hero or background, start from the base body, a random draw (seed) or a body preset, and the final output. **Body** and **Face** pages: the 25 shape sliders in population sigmas (0 = average, ±3), height read out in cm, double-click resets, presets with an amount. While a slider is dragged the window sends `set_character_sliders(final=False)` at most once a frame (and holds back when the worker is behind), and the worker sends the reshaped frame at once; the release sends one `final=True` edit, so a drag is one undo step. **Tier** page: hero or background, a table of what each tier gives (mesh LOD, surfels, binding, skin sim) from `character_tiers`, Promote and Publish. **Batch** page: count, seed, name prefix and sigma ranges, `create_character_batch`, a contact sheet with Reroll and Promote. Without the creation commands (before the core lands) the area says so and offers Import character instead | creation commands (`new_character`, `character_sliders`, ...) from the character core; tested against a fake engine with the documented shapes until then |
| W4. Families | Family tab on `family_shape_edit`, `family_presets`, `family_apply_preset`, `family_batch`, `family_member_mesh` (all on main since PR 73); Motion test panel | family commands (PRs 67, 68, 71, 73) |
| W5. Workspace tools (was W3) | Poly: shading modes, UDIM and collider overlays, bake and export actions. Splat: density and opacity views, painter brushes, field-modeling cages, through the `char_look` and `char_model` commands | S2 (painter and field modeling commands), P1 (mesh export) |
| W6. Polish (was W4) | Smooth transition when switching (cross-fade under 150 ms), first-run choice "I work with polygons / splats / both" that sets the default workspace, remappable workspace keys | W2 |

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

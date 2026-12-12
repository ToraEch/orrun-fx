# Creating characters

`splatchar.create` is the backend behind the Orrun FX Character tab: it makes new hero and
background characters without Blender. It is pure numpy, and it works on a fresh install, because
the bundled body has synthetic identity modes. With the MHR assets (`MHR_ASSETS`) it uses MHR's own
45 identity shapes.

## Shape space

A character's body is a list of **identity coefficients** on a base body
(`create/identity.py`). For MHR these are its 45 identity shapes in three blocks: body 0-19, head
20-39 and hands 40-44. The bundled LOD 4 body has the same three blocks, filled with synthetic
modes: height, limb lengths, girths, torso widths, resizes and shifts of each face region, and hand
size. One unit of a coefficient is about one population sigma.

MHR's identity shapes move the mesh but not its skeleton (MHR keeps bone lengths in its scale
parameters), so every build and every live reshape refits the joints to the new body, using the
skin-weighted displacement (`family.export.refit_joints`).

## Sliders

`data/create/sliders.json` defines 25 sliders: 12 body sliders (height, shoulders, chest, waist,
hips, belly, arm and leg length, upper arms, thighs, neck, hands) and 13 face sliders (face width
and length, jaw, chin, brow, eye spacing and size, nose length, width and projection, mouth, lips,
ears). Each slider is a measurement of the rest body: a height, an extent, a girth, a distance or an
offset between centroids, taken over vertex sets picked on the base body by body part (skin
weights), face region (family species masks), height band and side.

Values are population sigmas. 0 is the average body, ±1 covers about two people in three, and ±3 is
rare. `SliderSet.solve(identity, targets)` moves the targeted sliders to their values while every
other slider holds where it was. It changes the coefficients as little as possible, and only inside
the blocks the moved sliders may use, so a face slider never touches the body. On the bundled body a
solve takes 8-20 ms. `achieved` reports where every slider landed, and `error` the largest miss.

## Presets and tiers

- `data/create/presets.json` holds body presets (slim, athletic, heavy, stocky, tall and lean,
  petite) and face presets (long, round, strong jaw, delicate, wide-set eyes, small or prominent
  nose). A preset is a set of slider values, applied with an `amount` from 0 to 1. Users save their
  own presets to a JSON file with the same layout.
- `tiers.py` sets what each tier makes:

| tier | mesh LOD | surfels | binding | flesh sim |
| --- | --- | --- | --- | --- |
| hero | 1 | 200,000 | sheet | full dynamics |
| background | 3 | 40,000 | triangle | half the substeps |
| crowd | 5 | 8,000 | triangle | skinned field only |
| far | 6 | 0 | triangle | plain skinning |

A character can override any of `mesh_lod`, `surfels`, `binding` and `sim`.

## Specs, batches, reroll and promote

A **spec** is the small JSON a character is made from: name, basis, identity, tier, outputs and seed,
plus slider ranges for batch members and family/member for family members.
`build.build_character` turns a spec into a package character at its tier, and `publish_spec`
publishes it.

`batch.make_batch` writes N specs. Member *i* has seed *seed + i*, and its slider ranges are enforced
by a solve after a population draw. With a family folder, it calls `family_batch` instead (siblings or
founders), and members keep their exact family bodies. `reroll` redraws one member with a new seed;
family siblings are redrawn through `family_set_member`. `promote` moves a member to hero and drops
its output overrides.

`live.reshape` applies identity coefficients to a loaded package character in memory, carrying the
skin sheet along. Orrun FX calls it, so sliders change a scene character live without republishing.

## Commands

`create_sliders`, `create_set_sliders`, `create_presets`, `create_apply_preset`,
`create_save_preset`, `create_tiers`, `create_new`, `create_batch`, `create_reroll`,
`create_promote` and `create_publish`. Orrun FX also lists them as `char_create_*`. Its own Engine
commands for the Character tab (`character_sliders`, `set_character_sliders`, ...) build on these.

## AI

AI helps by default: an agent can read the sliders, pick presets, set ranges and make batches through
these commands, as a user would. Full AI generation of new bodies or looks is opt-in and never
required: every character can be made by hand with sliders, presets and families alone.

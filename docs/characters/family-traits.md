# Family traits

Build relatives from parent characters so the audience reads them as one family. Code:
`packages/splatchar/src/splatchar/family/` (numpy only). Commands: `family_*` (CLI `splatchar family-...`, the
same names as MCP tools, and the family-tree tab in the app).

## How it works

A **species** lists a character's traits and how heritable each is. A human (MHR topology) has:

| Kind | Traits | Inherited as |
|---|---|---|
| Face regions | face shape, brow, eyes, inner eye corners, nose bridge, nose tip, philtrum, lips, ears, jaw and chin, cheekbones, hairline | soft regions of the body mesh; the masks add up to one on every vertex, so a body is exactly the sum of its regions |
| Body | build (region), bone proportions (one translation per body part, blended through the skin weights), height (metres) | proportions move the face as one piece, so regions from different parents never tear apart |
| Colours | skin tone, eye colour, hair colour (CIE Lab), undertone | numbers |

Every layer is measured on the body scaled to the species' base height, so a tall parent and a short parent
still pass on the same nose.

**The rule for one trait** (`family/inherit.py`): pick one parent by the parent weights (crossover, after
StyleGene, CVPR 2023), mix `(1 - sharpness) * weighted mean + sharpness * picked parent`, keep
`k = gain(resemblance, heritability)` of the mix's difference from the species mean, and add
`variation * sqrt(1 - k^2)` of population-scale noise. At the default resemblance (0.5) a child keeps
`0.5 + 0.5 * h` of its parents' look; at 1 it is a pure blend with no noise; at 0 it is an unrelated member of
the species. Choice traits (a pattern) and seed traits (a plate-layout seed) take the picked parent's value
and mutate with probability `variation * (1 - k)`.

**Heritability.** The face regions follow the order measured by 3D twin studies (Tsagkrasoulis et al. 2017,
TwinsUK): nose tip, philtrum, inner eye corners and cheekbones are the most heritable, so they resemble the
parents most. The numbers keep that order but are art-directed defaults, not measured coefficients. Height
0.8, eye colour 0.95 and skin tone 0.85 follow the twin literature; build is about half heritable.

**Variation.** With the MHR assets loaded (`family_create --lod 1`), noise is a random mix of MHR's 45
identity shapes. With the bundled LOD 4 body it is a mix of 16 fixed synthetic region resizes. Either way it
belongs to the species, not the family, so adding a founder never reshuffles existing children. Each trait
draws from its own random stream (seeded by the member's seed and the trait name), so changing one control
never changes another trait.

## Controls

| Control | Where | Effect |
|---|---|---|
| resemblance | each child | 0 unrelated, 0.5 natural, 1 pure blend |
| weights | each child | per-parent share (e.g. 0.7 mum, 0.3 dad) |
| variation, seed | each child | how far siblings spread; which sibling this is |
| inherit | each trait | the rule above (default) |
| pin to a parent | each trait | exact copy of that parent's trait ("always mum's nose"); follows her live |
| freeze | each trait | keeps today's value; family changes no longer reach it |
| override | each trait | a value set by hand (a shape trait takes its region from a mesh) |
| signature | family | one member's trait shared by all of their descendants (the family nose) |

**Live links.** Children are resolved from their parents every time; nothing is copied. Changing a founder's
trait (`family_set_trait --mode override`) or a child's controls returns the list of every relative whose
traits changed, which the UI uses to refresh. Status per trait (`own`, `inherit` + picked parent, `pin`,
`signature`, `freeze`, `override`, `mutation`) drives the override badges.

## Age, sex and health

Every member is inherited as a **neutral adult** (age 30, sex 0, average weight, fitness and health). Its own
sliders are applied on top and are never passed on (`family/modifiers.py`):

| Slider | Range | What it does |
|---|---|---|
| age | 0..100 years | Under 18: standing height from growth charts, larger head (head-size charts), shorter legs, smaller lower face and nose. Over 40: ears and nose grow, jowls and cheeks drop, lips thin, a few cm of height lost, hair greys from 35. |
| sex | -1 female .. +1 male | brow ridge, jaw and chin, nose size, lips, shoulders against hips, neck; height +-6.5 cm |
| weight | -1 .. +1 | belly, hips, thighs, arms, back, neck, under the chin, cheeks |
| fitness | -1 .. +1 | shoulders, chest, arms, thighs up; belly down |
| frailty | 0 .. 1 | hollow cheeks and temples, sunken eyes, thinner limbs and trunk, paler skin |

So a child, a grandparent, an opposite-sex sibling, a soldier brother and a sick sister all keep the family
face. A founder made from an aged or heavy body is given its sliders and **neutralised** first: the sliders run
backwards (a reverse pass, then refined until running forwards lands on the given body, under 0.2 mm), so
children inherit the person, not the age or the lifestyle. The numbers are anthropometric approximations, not
a fitted model; they all live in `modifiers.py`. The exported skeleton is refitted to the final body, so a
five-year-old gets a five-year-old's skeleton.

## Other species

Any species works from a `species.json` file (`family/species.py`, `load_species`); start a family with
`family_create --species path/to/species.json`. The family stores the path relative to its own folder.

- `mesh`: an OBJ of the species' mean body (metres, Z up, feet on the ground; quads are triangulated), or
  `"mhr"` for the bundled human topology reshaped by `base_edits`. A species on MHR topology keeps MHR's
  skeleton, so its members export as character packages; an OBJ species exports meshes only.
- `regions`: the heritable shape regions, as soft ellipsoids (`mirror` for paired ones) or as painted vertex
  weights from the species' `weights` npz, each with its heritability, label and crossover sharpness. `rest`
  names the region that takes whatever the others leave.
- `groups`: body parts for the proportions layer (ellipsoids); default one part, or MHR's on MHR topology.
- `height`, and `traits`: numbers, Lab colours, **choices** (a crown shape, an eye-mask pattern) and **seeds**
  (a skin-plate layout). A child takes a choice or seed from the parent the crossover picked and mutates to a
  new one with probability `variation * (1 - k)`.
- `weights` npz may also hold `modes`, an (M, V, 3) array of measured variation modes.
- `sliders`: only the ones listed exist. `age` maps the species' `adult_age` and `lifespan` onto the human
  growth and ageing curves and can grow a `head` region like a child's; `sex` shifts height and edits listed
  regions; `weight`, `fitness` and `frailty` push the body along its normals.
- `display_colour`: the colour trait the contact sheet uses.

`packages/splatchar/examples/species/crested/species.json` is a worked example: a tall humanoid with a
bony crest, ear fins and an eye mask, with plate-layout seeds, crown shapes, eye-mask patterns, skin and plate
colours and bioluminescence as heritable traits, and all five sliders.

## Hand edits, presets and background batches

For the app's Body, Face and Family panels (`family/edit.py`):

- `family_shape_edit(path, member, region, scale=[x, y, z], offset=[x, y, z])` resizes one region about its
  centre and moves it. The displacement goes into that region's own detail field, so exactly that region
  changes. On a founder every relative who inherited the region follows; on anyone else it becomes an override.
  Edits act on the neutral adult, so age, sex and health still apply on top.
- `family_presets()` and `family_apply_preset(path, member, preset, amount=1)`: named sets of region edits
  and sliders in `src/splatchar/data/family_presets.json` (strong jaw, button nose, wide-set eyes, athlete,
  frail, ...). Standalone characters use the creation sliders on MHR coefficients instead (`create_*`).
- `family_batch(path, count, seed, parents, ranges, prefix)`: background characters, as siblings of the given
  parents or as unrelated founders drawn from the species' variation, with sliders drawn from `ranges`
  (`{"height": [1.6, 1.9], "age": [20, 60], "sex": "either"}`). Member i gets seed `seed + i`; names never
  collide.
- `splatchar.family.edit.member_mesh(path, member)` returns numpy points and faces for a live viewport. Faces
  never change; loaded families and species are cached per process (about 10 ms cached, 60 ms after an
  edit on LOD 4). `family_member_mesh` is the JSON version.

## Files and output

A family is a folder: `family.json` (members, parents, controls, signature) and `values.npz` (founder bodies,
frozen and overridden values). `family_export_member` writes a member as an OBJ and/or publishes it as a
character package version: its body, MHR's skeleton refitted to it (each joint moves by the skin-weighted
mean displacement of the points it drives) and skin weights. On MHR's own LOD it also reports the closest
MHR identity weights and how far off they are. `family_render` draws a contact sheet (heads or bodies, true
relative size, in each member's skin tone).

```
splatchar family-create --path fam
splatchar family-add-founder --path fam --member mum --mesh mum.obj --traits '{"skin_tone": [70, 12, 18]}'
splatchar family-add-founder --path fam --member dad --mesh dad.obj --height 1.86 --modifiers '{"age": 62, "sex": 1}'
splatchar family-add-child --path fam --member kid --parents mum,dad --seed 3
splatchar family-set-trait --path fam --member kid --trait nose_tip --mode pin --parent mum
splatchar family-set-modifiers --path fam --member kid --age 7 --sex -1
splatchar family-render --path fam --out-png family.png
```

## Phases

1. Inheritance core: species, regions, heritability, controls, live links, export, commands.
2. Age, sex and health on top (above).
3. Other species from a species file (above).
4. Hand edits, presets and background batches (above).

Research that is reference only: image-based kinship generators (KinshipGAN 2018, DNA-Net 2019, ChildNet
2023, StyleDiT 2024) work on 2D photos; ours works on 3D parameters. Nothing here uses SMPL, SKEL or FLAME.

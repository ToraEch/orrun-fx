# Sim-ready modeling

How to model houses, mechanisms and props in Blender so Orrun FX can break, bend, crumple and tear them later without anyone redoing setup per shot. Each part carries what it is made of, how thick it is and how it is joined to its neighbours, and that travels with the model as USD.

This guide is the target for the **sim-ready modeling** item in [ROADMAP.md](ROADMAP.md) (phase 2, next to destruction). The Blender add-on described at the end is planned, not built.

## Should parts be modeled with real thickness?

**Short answer: it depends on how the part will fail.** Studios do not pick one rule for everything. They split parts by behaviour:

| The part will... | Model it as | Why |
| --- | --- | --- |
| Break into chunks (concrete, brick, stone, timber beams, cast iron, thick glass, furniture, engine blocks, gears) | A **closed solid with real thickness** | Fracture needs an inside: cutters slice volume, and each chunk's mass comes from volume x density. Faces created along the cuts become the broken interior. |
| Bend, dent, crumple or tear (sheet metal panels, car bodies, ducting, roofing, tin cans, signs, foil, cloth, paper, tarps) | A **single surface at the middle of the sheet**, with a `thickness` attribute | Shell solvers simulate the mid-surface and use thickness in the physics (bending stiffness grows with thickness cubed). A double-walled model gives two sheets that collide with each other and bend wrongly. |
| Stay rigid and only move (hinged doors, levers, wheels, the frame of a machine) | Either; a closed solid is simplest | Rigid bodies only need a good collision shape and mass. |

Houdini works the same way: its metal destruction material "is designed primarily for thin sheet metal setups" and treats input as a thin shell by default, fracturing the surface and then extruding the pieces to give them thickness; a "Solid" mode exists for input already modeled with thickness ([SideFX: metal](https://www.sidefx.com/docs/houdini/destruction/metal.html)). Concrete, wood and glass use solid fracture ([SideFX: destruction overview](https://sidefx.com/docs/houdini/destruction/overview.html)). Vellum cloth is always a single surface whose thickness is an attribute (`pscale`), not geometry ([SideFX: Vellum mass and thickness](https://www.sidefx.com/docs/houdini/vellum/mass_thickness.html)). Our own cloth solvers (VBD and ZOZO) already work this way: `SheetMaterial.thickness` in `src/orrunfx/cloth/materials.py`.

**Rule of thumb:** if the part is thinner than about 1/20 of its next smallest size, or if it should bend rather than snap, make it a shell. Otherwise make it a solid.

**For looks, you still get thickness on shells.** Keep a Solidify modifier on shell parts in Blender so they render with real thickness. The add-on exports the mid-surface for the sim and the solidified mesh for render; the sim result is transferred back onto the render mesh. Never apply Solidify on a shell part.

### Two thicknesses, not one

A shell part has two numbers that are easy to mix up:

- **Structural thickness** is the real sheet thickness (1 mm steel). It sets stiffness and mass and is what you type in the add-on.
- **Collision thickness** is how far apart the solver keeps surfaces. It is often larger than the real sheet for stability (a 0.5 mm foil may collide at 2 mm). The solver sets it from the structural thickness and mesh resolution, and you only override it when something passes through.

## Modeling guidelines

These apply to every part, solid or shell.

1. **Real-world scale.** Model in metres with Blender's unit scale at 1.0, and apply scale before export (Ctrl+A > Scale). A 2 m door must be 2 m: mass, gravity and fracture size all depend on it.
2. **One object per physical part.** A door is a slab, two hinges and a handle, not one mesh. Each part gets one material preset. Name parts clearly (`door_slab`, `hinge_top`), because names are how the sim, the render mesh and the shot find them.
3. **Solids are watertight.** Closed, manifold, no holes, no internal faces, consistent outward normals (Blender's 3D Print toolbox "Check All" finds problems). Bevels and chamfers are fine.
4. **Shells are one layer.** Model the middle of the sheet, not one face of it. Open edges are fine. Keep edges at folds and creases you want the metal to bend along.
5. **Parts must not overlap.** Touching faces are fine; interpenetrating parts are not, because the solver tries to push them apart on the first frame and the model explodes. Leave a tiny gap (about 0.1 mm) where two parts are fastened.
6. **Resolution for deformation.** Parts that bend or crumple need enough evenly sized quads to fold (roughly 1 to 3 cm edges on a car door). Parts that only fracture can be low-poly; the fracture tools add interior detail. As SideFX puts it, "low-resolution geometry will not deform well, even if the proxy simulation behaves correctly."
7. **Don't model interiors you can't see yet.** Fracture makes the broken faces. Do give each solid an interior look (rebar-free concrete, wood grain, rusted inside of a pipe) by naming it in the preset.
8. **Layered walls are layers.** For a hero wall that breaks on camera, model drywall, studs and the outer wall as separate parts joined by fasteners. For background buildings, one solid with a composite preset (for example `wall_drywall_stud`) is enough.
9. **Mark the joints.** Say how parts are held together (below) instead of merging them into one mesh. A welded seam you want to tear open must be two parts with a weld joint, not one mesh.
10. **Transforms applied, origins sensible.** Apply rotation and scale. Put the origin at a pivot that means something (a hinge axis, a wheel centre).

### Typical real thicknesses

Starting points, to be checked against reference for the shot.

| Part | Thickness | Model as |
| --- | --- | --- |
| Car body panel | 0.7 to 1 mm steel | shell |
| Corrugated roofing | 0.4 to 0.7 mm steel | shell |
| Ducting, tin can | 0.2 to 0.8 mm | shell |
| Steel plate, machine guard | 3 to 10 mm | shell if it should dent, solid if it stays rigid |
| Window glass | 4 to 6 mm | solid |
| Drywall / plasterboard | 12.5 mm | solid |
| Plywood sheet | 12 to 18 mm | solid (shell if it should bend) |
| Interior door | 35 to 40 mm | solid |
| Brick wall (single skin) | 100 to 110 mm | solid |
| Concrete wall | 150 to 300 mm | solid |

## What each part carries

Every part points to a **physical material preset** from the Orrun FX library (`src/orrunfx/cloth/materials.py` today, growing into a structural library) and can override any value.

| Field | Meaning | Example |
| --- | --- | --- |
| `preset` | Library material name | `sheet_steel` |
| `form` | `solid` or `shell` | `shell` |
| `thickness` | Structural thickness in metres (shells; can vary per point) | `0.001` |
| `behaviour` | How it fails: `rigid`, `brittle` (shatters), `ductile` (bends, dents, tears), `splinter` (wood), `crumble` (concrete, soil), `cloth` | `ductile` |
| overrides | Density, friction, stiffness, strength, if the preset is not quite right | `yield_strength=350e6` |

Presets add structural values to what the library holds now (density, friction, look): Young's modulus, Poisson ratio, yield strength for metals, tensile strength for brittle materials, and grain direction for wood. Starting points (rounded, SI):

| Preset | Density kg/m³ | Young's modulus | Strength | Behaviour |
| --- | --- | --- | --- | --- |
| Structural / sheet steel | 7850 | 200 GPa | yield 250 MPa | ductile |
| Aluminium sheet | 2700 | 69 GPa | yield 100 to 270 MPa | ductile |
| Cast iron | 7200 | 100 GPa | tensile 200 MPa | brittle |
| Concrete | 2400 | 30 GPa | tensile 3 MPa | crumble |
| Brick | 1900 | 15 GPa | tensile 2 MPa | brittle |
| Glass | 2500 | 70 GPa | tensile 40 MPa | brittle |
| Timber (along grain) | 600 | 11 GPa | tensile 40 MPa | splinter |
| Plasterboard | 700 | 2 GPa | tensile 1 MPa | brittle |

## Joints

Joints say how two parts are held together and how hard it is to separate them.

| Joint | What it means | Breaks |
| --- | --- | --- |
| Welded | Fused seam along shared edges | Tears along the seam above a force per metre of weld |
| Bolted / riveted | Fasteners at points (count or spacing) | Each fastener shears or pulls out above its force; fasteners pop one by one |
| Glued | Bonded faces | Low force; peels |
| Nailed / screwed | Like bolted, weaker, for timber | Pulls out |
| Hinged | Rotates about an axis, with optional angle limits | Hinge pins can shear off |
| Sliding | Moves along an axis (drawers, pistons) | Optional end stops |
| Resting | Sits there; only gravity and friction hold it | Never; it just falls |

## How it travels: USD

The model exports as USD with standard physics schemas, plus a small `orrun:` namespace for what USD has no field for. Other tools that read UsdPhysics (Omniverse, Houdini Solaris, Isaac) see the standard parts.

- **Material:** each preset becomes a `Material` prim with `PhysicsMaterialAPI` applied (`physics:density`, `physics:staticFriction`, `physics:dynamicFriction`, `physics:restitution`; [OpenUSD: UsdPhysicsMaterialAPI](https://openusd.org/dev/api/class_usd_physics_material_a_p_i.html)), bound to each part with the `physics` binding purpose (`material:binding:physics`). Structural values live beside them as `orrun:youngsModulus`, `orrun:poisson`, `orrun:yieldStrength`, `orrun:tensileStrength`, `orrun:behaviour`, `orrun:preset`. NVIDIA's SimReady assets use the same material binding ([SimReady physics materials](https://nvidia.github.io/simready-foundation/latest/rules_and_reqs/physics_bodies/physics_materials/requirements.html)).
- **Parts:** each part is a `Mesh` with `PhysicsCollisionAPI` (and `PhysicsRigidBodyAPI` if it moves), plus `orrun:form` and `primvars:orrun:thickness` (constant or per point).
- **Joints:** `PhysicsFixedJoint` for welded, bolted, glued and nailed (the kind goes in `orrun:jointKind`, fasteners in `orrun:fastenerCount` or `orrun:fastenerSpacing`), `PhysicsRevoluteJoint` for hinges, `PhysicsPrismaticJoint` for sliders. Break strength uses the standard `physics:breakForce` and `physics:breakTorque`, with `orrun:breakForcePerMetre` for weld seams.

Orrun FX reads these on import: solids go to the fracture and rigid-body path, shells to the shell and cloth path, joints become constraints, and presets come from the library by name (the file's own values win where they are set).

## The Blender add-on (planned)

A small panel in Blender's sidebar:

1. Select parts, pick a preset from the Orrun FX library (with a search box), and set form, thickness and behaviour. Defaults come from the preset, so most parts need one click.
2. Select two parts and add a joint (weld, bolt, hinge, ...) with its strength; hinges and sliders get an axis gizmo.
3. A **check** button flags common problems: unapplied scale, solids that are not watertight, shells with Solidify applied, overlapping parts, parts with no preset, joints whose parts don't touch.
4. A colour overlay shows presets and joints in the viewport.
5. Export writes the USD above. It stores everything as custom properties on the Blender objects, and a USD export hook (`bpy.types.USDHook`, Blender 4.0 and later; [Blender API](https://docs.blender.org/api/4.2/bpy.types.USDHook.html)) adds the physics schemas to the stage during Blender's normal USD export.

The preset list comes from Orrun FX (exported as JSON by its `library()` call), so the add-on and the app never disagree about what `sheet_steel` means.

# Characters inside Orrun FX

How the character core (`packages/splatchar`) plugs into the app, its scene, its solvers and its MCP
server. Phases M0, M2 and M3 of [the merge plan](orrun-fx-merge-plan.md).

## Core and extras (M0)

The app imports only splatchar's light core (`splatchar.core.CORE_MODULES`): numpy, Warp and OpenUSD,
nothing else. Every other module keeps torch, gsplat, scipy, mcp and Pillow inside the functions that
use them; `packages/splatchar/tests/test_core_split.py` checks this with those packages blocked. The
Windows app freezes the core as `.py` files (Warp compiles kernels from source), and its self-test
builds the stub arm and runs two frames of its skin and fat sim on the CPU.

Pod images come from one recipe, `docker/gpu-runner/Dockerfile`: `orrun-fx-gpu-runner` (target
`orrunfx`) and `splatchar-gpu-runner` (target `splatchar`, the same image plus torch, gsplat and the MHR
assets). See [../CLOUD_GPU.md](../CLOUD_GPU.md#prebuilt-pod-image-fast-boot).

## Commands and MCP (M2)

Every splatchar command is also an Orrun FX command and MCP tool named `char_<name>`, with the same
arguments and documentation, in three tool groups:

| Group | What |
| --- | --- |
| `char_body` | build and fit bodies, anatomy checks, muscles, joints, flesh settings and gates, `char_skin` |
| `char_look` | appearance fitting, captures, relight checks, the Splat Painter |
| `char_model` | field modeling: cages, exact field operations, mesh and surfel export |

An agent drives the body, its look, cloth and the rest of the scene through one connection. Errors an
agent can fix come back with their reason; a look tool that needs torch or gsplat where they are not
installed says so.

## The character in the scene (M2)

`create_object("character", name, package=..., keys=[...], tier=..., flesh={...}, position=[...],
output="mesh")` adds an `orrunfx.scene.scene.Character`:

- `package`: the root USD layer of a character package.
- `keys`: `[{time, pose: {joint: [x, y, z] degrees}}]`, joint-local XYZ Euler on top of the rest pose,
  blended smoothly; none = rest pose.
- `tier`: `hero` (full sim), `background` (fewer substeps), `crowd` (skinned field, no dynamics) or
  `far` (plain skinning): splatchar's `FleshSettings.preset` levels. `flesh` overrides single settings.
- `output`: the final look, `mesh` or `surfels`. Both stay available.

`orrunfx.solvers.character.CharacterSolver` runs one `FleshSolver` per character, one flesh frame per
scene frame. It is time-driven (`advance_to`), so it never slows the other solvers' substeps, and it is
also advanced at each frame's end so a cached frame holds that frame's skin. Results:

| Call | Returns |
| --- | --- |
| `skin(name)` | skin particles and normals (P, 3), world metres |
| `skin_mesh(name)` | the skin as a triangle mesh on the body mesh's topology: points (V, 3), triangles (T, 3) |
| `surfels(name)` | posed skin surfels: centres, normals, radii (N, 2), albedo, opacity |
| `stats()["characters"][name]` | frame, tier, output, particles, triangles, surfels, slide, energy |

For a skin-sheet character (meshless skin, MHR with `binding="sheet"`) `skin_mesh` skins the body mesh
and moves each vertex by its nearest sheet particles' offset from their skinned anchors. The Poly
track's mesh carried by the sheet (`splatchar.polymesh`) replaces that when it lands.

`export_cache` writes each character's skin as an animated USD Mesh (`customData orrunfx = "character"`).

## Colliders (M3)

The skin of every character is one Warp mesh, refit each frame with the skin's velocity, offered to
other solvers as `MeshColliders` (`orrunfx.coupling.interfaces`). Coupling rules:

| Rule | Mode | Effect |
| --- | --- | --- |
| `character -> fluid` | one_way | SPH particles stay outside the skin and leave it with its velocity, with friction |
| `rigid -> character` | lagged | boxes land and rest on the skin: the character takes the boxes and hands back contact forces (springs and dampers at 26 points per box, Coulomb friction) |
| `character -> cloth` | one_way | ZOZO gets the character's skin through the whole shot ahead of time (last key plus a second); VBD takes a character that holds still |

Characters are not pushed back yet (two-way, for straps that dent the skin, is later work). Tests:
`tests/character/test_character_colliders.py` (a box resting on a level arm, water poured on it never
inside the skin, cloth on a still arm with VBD, a scarf riding a moving arm with ZOZO).

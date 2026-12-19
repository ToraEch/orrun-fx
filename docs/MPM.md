# MPM Lite: sand, snow, mud (and jelly)

MPM Lite is the material point method solver for granular and soft materials. It runs on the sims' Slang/Vulkan
kit (`src/orrunfx/simkit`): a GPU when there is one, Mesa lavapipe on the CPU otherwise. Mixed MPM for stiff
materials (metal, concrete; Daviet, SIGGRAPH 2026) is the next phase.

## Using it

- **Add > Sand, Powder snow, Packed snow and Mud** drops a body of that material; the first one adds an **MPM Domain** round the tank
  (or a 2 x 2 x 1.5 m box on the ground).
- Nodes: **MPM Domain** (box, cell size, ground, friction), **MPM Body** (material, box or sphere, start
  velocity, material overrides; 0 keeps the preset), wired into an **MPM Solver**. One domain per solver.
- A body gets 2 x 2 x 2 particles a cell. The cell size sets detail and cost: 4 cm previews quickly, 1-2 cm for
  a shot.
- Scene format 10 added `mpm_domains` and `mpm_bodies` (docs/SCENE_FORMAT.md).

## Materials (`src/orrunfx/mpm/materials.py`)

| Preset | Model | Defaults |
|---|---|---|
| sand | Hencky strain, Drucker-Prager cone (Klar et al. 2016) with Tampubolon et al. 2017's volume correction | 1600 kg/m3, E 350 kPa, friction angle 32 deg |
| powder_snow | cohesive Cam-Clay (below, "Snow") | 100 kg/m3, E 0.83 MPa, friction 33 deg, p0 1.5 kPa, beta 0.3, 7 cm strength patches |
| packed_snow | cohesive Cam-Clay | 350 kg/m3, E 5 MPa, friction 35 deg, p0 150 kPa, beta 0.15 |
| snow (MPM Body 1 only) | fixed corotated with plastic hardening (Stomakhin et al. 2013) | 400 kg/m3, E 140 kPa, theta_c 2.5e-2, theta_s 7.5e-3, xi 10 |
| mud | Herschel-Bulkley viscoplastic (Yue et al. 2015), yield stress tau_y in shear (von Mises) | 1700 kg/m3, tau_y 1 kPa (thick mud), eta 50 Pa s, n 1 |
| jelly | fixed corotated elastic | 1000 kg/m3, E 50 kPa |

## Snow

Snow is NACC cohesive Cam-Clay (Gaume et al. 2018, "Dynamic anticrack propagation in snow", eq. 3 and Table 2),
the model the snow judge round picked (owner go 2026-12-16), with our own changes where the shots or gates needed
them. Hencky elasticity as sand; the yield surface in Kirchhoff stress is
`y = (1 + 2 beta) q^2 + M^2 (p + beta p0)(p - p0)`, `q = sqrt(3/2) |dev tau|`, M from the friction angle,
`p0 = K_h sinh(xi max(-ln Jp, 0))` (hardening as it packs).

- **Packing side (p above the ellipse's crest):** the plastic volume change that puts the stress back on the
  hardened surface (consistency condition, Borja and Lee 1990 style, solved by bisection), keeping the shear.
  Gaume's projection to the tip wipes the shear and made powder flow like a liquid under a foot.
- **Loose side:** return to the lower of the ellipse and a Mohr-Coulomb line `q = M (p + beta p0)`, so broken
  snow piles at its friction angle instead of standing as a wall (the ellipse is near vertical at low p).
- **Cohesion:** `beta` (tension as a share of p0) softens with plastic loosening and a quarter of the plastic
  shear over `soften_strain` (Wolper et al. 2019's ray softening, the share is ours: all of it shattered packed
  snow dropped 30 cm, none kept a 1 m drop whole); it heals back over `heal_time` whenever the snow is pressed and
  not breaking, resting debris too (sintering). The elastic strain is rescaled when the stiffness changes with
  ln J_p, so the stress does not jump (no energy from nothing). The softening strain scales with the cell, as (3 cm / cell)^0.4 (crack band, Bazant and Oh
  1983; the power is measured on a 4090: 1 gave a half-cell block four times tougher, MPM's B-splines spread a
  crack over more than one cell). Loosening stops 0.1 in ln Jp past the start, so blown-apart snow does not lose all hardening.
- **Strength scatter:** natural snow's strength varies by about 30 % over centimetres; each 4 cm region's p0
  (and so its tension) is scaled by `exp(0.3 n - 0.045)`, n a hashed standard normal (`plastic_starts`), so a
  block that breaks breaks into clods, not sand (snow look round 1, Gus).
- **Stiffening:** E follows density as Scapozza's `E = 0.1873 MPa exp(0.0149 rho)` (Reuter et al. 2019, Table 4)
  through ln Jp, capped at the preset's maximum.
- Data checked against: Abele and Gow 1975 (compaction under 1 and 10 bar: 0.1 -> 0.3 and 0.5 g/cm3, rate has
  no real effect), Sommerfeld 1971 (tensile strength log sigma = -4.3 + 3 log rho: about 5 kPa at 100 kg/m3,
  215 kPa at 350), Scapozza (above). Sigrist's tensile law could not be checked, so it is not used.
- The float64 twin is in `tests/mpm/mpm_reference.py`.

## How it works (`src/orrunfx/simkit/shaders/mpm.slang`, `src/orrunfx/mpm/core.py`)

- MLS-MPM with APIC transfers and quadratic B-splines, explicit. The substeps a call takes follow the CFL limit of
  the stiffest material's wave speed (snow's hardening read back each call) and of the fastest particle or
  collider.
- Sparse grid: blocks of 4 x 4 x 4 nodes claimed each substep through a dense block table over the domain. If the
  block pool overflows, the call is undone from a copy of the particles, the pool doubles and the call runs again.
- P2G scatters in fixed-point int64 atomics, so a run repeats bit for bit.
- A call is recorded once as a Vulkan command buffer and resubmitted (simkit `vkreplay`).
- Colliders: rigid bodies two-way (impulses back to the body, lagged), animated boxes, field colliders (bricks,
  sampled on the GPU), character skin (one way), cloth (two-way through its surface).
- Checkpoints: the particles are copied out before a checkpoint and written back after a restore.
- Each body's surface is a brick store built on the GPU every frame (`src/orrunfx/mpm/surface.py`,
  `simkit/shaders/mpm_surface.slang`): Zhu-Bridson's particle distance over Yu and Turk's (2013) smoothed centres
  and stretched kernels (spread as standard deviations, stretch at most 3), so a sheet reads as a sheet and the
  seeding lattice does not show as ridges; then `BrickStore.from_distance`'s sparse
  build as compute passes (cull by brick centre, sample 8^3 corners, quantise, keep bricks within 1.8 cells,
  children of kept bricks next level; compaction by simkit's prefix sum). Only kept bricks come back to the host,
  in the store format the Rust core, the renderers and saving read. The viewport (every view mode) and Lit trace
  these stores like any field object, with shadows; grains are drawn only for a body without a surface.

## Look

Each material is drawn as what it is (owner, 2026-12-16: sand is grains, not a solid skin):

- **Sand**: render grains, 16 per simulated particle (`orrunfx/mpm/grains.py`, `simkit/shaders/mpm_grains.slang`),
  Newton's method (`render_grains.py`): seeded in a ball round the particle, moved each frame by the particle's
  motion and its APIC velocity gradient, pulled back into its ellipsoid (radius 0.6 spacing, its F). Each grain's
  colour lies between the material's two (light and dark minerals). Grains are 0.15 spacing in radius (Newton's
  look: fine grains read as sand, big ones as pebbles); a frame carries up to 8M (`ORRUNFX_GRAIN_POINTS`). A skin
  0.2 spacing out sits under the outer grains so nothing shows through.
  Particles start at a random place in each seeding cell: a lattice's rows and layers show as rings once sand
  slumps.
- **Snow** (judge round spec): the brick surface, shaded as ice grains. Light diffuses millimetres under snow
  (further in blue than red), drawn as a per-channel wrap (soft, cyan-tinged terminator); ice's F0 0.018 on a
  rough GGX lobe, so snow never shines like plastic; that lobe's energy handed out as sparse glints: each
  cell of about 4 pixels in the snow's rest position may hold one ice facet with its own normal drawn from that
  lobe; it flashes, as a dot of one to two pixels, when its normal lies within 10 deg of the half vector (so glints
  come and go as the eye or sun moves, independent from cell to cell; drawing them from the smooth lobe lit whole
  crests as shards). They carry 32x the lobe's energy (an ice facet mirrors the sun's small disc: about 10x the
  snow round it), capped at 40x a white Lambert surface. Sky light in creases is occluded from the field (4 samples along the normal) with snow's
  multi-bounce fill (Jimenez et al. 2016). Micro-normals and the colour mottle are also looked up in rest position: each particle's
  start place, mapped through an MLS affine fit of its neighbours to every surface brick
  (`mpm_surface.slang` `surf_rest`, voxel channel `rest_offset`), so the texture moves with the snow instead
  of swimming through it (the same fix applies to mud). Grains (matte ice shading, one in 4000 glints) are drawn
  everywhere on both snows (owner: packed or powder, snow reads as ice grains), 24 per particle, each a small
  `grain_size` (0.05 spacings powder, 0.06 packed; judges: beads were 3-5x too big) over a matte skin
  set just under them (`skin_radius` 0.5-0.6 spacings) so they stand out as bumps. A material with
  `grains_broken` draws them only where it broke (cohesion below 0.15 and dilated 3 %). Powder's skin smooths
  over 4 particle spacings (3 until the pocket gate showed 4.8 % pits) (`skin_kernel`): at the default 2 a settled heap's top was 8.5 % round pits
  (`tests/mpm/snow_pits_gpu.py`, 4090).
- `orrunfx.look.snow_day_look()`: a 0.53 deg sun 35 deg up, a blue sky giving about a sixth of the sun's light on
  flat snow, snow bounce from the ground; sunlit snow sits near 0.85 on screen, shade 0.45-0.55 and blue.
  `viewport.set_look(look)` lights Lit with it; the shot script uses it for snow.
- **Mud, jelly**: the brick surface. Lit gives it the material's roughness (mud 0.22: wet and glossy) and
  mottles its colour and roughness towards a second colour with 3 octaves of noise (3 cm down), faded below the
  pixel size.
- Mud's preset is thick mud (1 kPa yield): it heaps about 6 cm deep.
- `orrunfx/app/mpm_shot_gpu.py` takes real-app shots on a 4090 pod (slang-render.yml target=runpod), and draws
  Newton's own sand grains (its implicit MPM, same block and time) in our viewport beside ours.

## Gates (tests/mpm, CI: simkit-tests on lavapipe)

- `test_core.py`: the GPU substep against a numpy twin (`tests/mpm/mpm_reference.py`) for all four materials with
  ground, walls and a moving box; bit-repeatable runs; the block pool growing mid-call.
- `test_surface.py`: the GPU brick build against `from_distance` over the same distance (same bricks at every
  level, corners within one quantisation step); a ball of particles reads as a ball.
- `test_physics.py`, measured on lavapipe:

| Check | Reference | Measured | Gate |
|---|---|---|---|
| Free fall, sliding on frictionless ground | g t^2 / 2, momentum | exact to float precision | 1e-3 |
| Sand column collapse, axisymmetric, a = 1 | Lube et al. 2004: runout 1.24 R0, H 0.74 H0 | runout 0.74 R0, H 0.67 H0, volume kept | H within 0.12, runout 0.55-1.3 of Lube |
| Mud slump, tau_y / (rho g H) = 0.25 | Pashias et al. 1996 (Tresca yield = sqrt(3)/2 tau_y) | slump 0.218 | 0.205 within 0.04 |
| Box pressed 2-3 cm and lifted | snow and sand keep the print, jelly does not | snow 2.8 / 3, sand 2.9 / 3, jelly 0 | 70 % kept / < 4 mm |

- `test_snow.py` (snow, Cam-Clay; on lavapipe; a twin check also holds a snow that yielded once still under the same load):

| Check | Reference | Gate |
|---|---|---|
| Compaction, powder, 1 and 10 bar (twin) | Abele and Gow 1975: about 300 and 500 kg/m3 | 230-390 and 400-650 kg/m3; packed stays within 5 % at 1 bar; unloading from 1 bar gives back under 5 % |
| Steady shear (twin) | critical state: q / p = M | within 3 % |
| Tension (twin) | fails at beta p0 | within 5 % |
| Elastic wave in a column | period from E and density | within 10 % (FFT peak); self-weight sag within 3 % |
| Plate pressed into snow (plane strain) | powder sinks deep and keeps the print, packed barely dents | powder 12-22 cm, print 90 % kept; packed under 1.5 cm |
| Walls and heaps | fresh powder holds a cut, broken snow piles at its friction | 20 cm powder wall stands; broken heap 35-55 deg; packed debris 30 deg or more |
| Packed block dropped 5 cm / 30 cm / 1 m | stays whole / cracks / breaks up | largest piece 95 % or more above the contact layer / 0.70 or more / 0.70 or less |
| Powder dropped 30 cm | falls apart; settles as a snow heap | largest piece 0.5 or less; flank 30 deg or more, footprint 2.2x the block or less (37 deg, 1.9x at a 4 cm cell) |

Not met as the judges wrote them: at 1 m the packed block breaks into two big pieces and crumbs, not five or more
clumps; the 5 cm drop's gate leaves out the crushed contact layer (two cells); the saw test was dropped (the
brief allowed it); the half-cell 1 m drop (within 0.15 of the 3 cm cell's largest piece) runs on the GPU only (too slow on
lavapipe; `src/orrunfx/mpm/bench_gpu.py`).

**Known limit (surfaces):** a layer thinner than about one particle spacing breaks into holes and streaks
(a runny mud of 100 Pa spreads to about 6 mm; the Add menu's preview cell of 4 cm seeds every 2 cm). A finer
cell fixes it; the preset's thick mud (1 kPa) stands about 6 cm deep.

**Known limit:** the sand's runout is about 60 % of Lube's experiments at the preset's 32 degree friction (75 %
at 22 degrees; the deposit height matches). The cause is the rate-independent Drucker-Prager friction: real
flowing grains slide on a lower friction than they pile at. A rate-dependent friction (mu(I), Jop et al. 2006,
as in Dunatunga and Kamrin 2015) is the fix if shots need longer runouts; the gate only lets the runout improve.

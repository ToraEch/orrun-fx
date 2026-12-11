# Cloth engine (phase 2, first milestone)

This is the garment side of phase 2: sewing-pattern garments, straps and rigid hardware, solved with Newton's VBD
solver and plugged into the coupling layer. Destruction (the other half of phase 2) comes later.

## What works

| Piece | Where | Notes |
| --- | --- | --- |
| Physical material library | `orrunfx/cloth/materials.py` | Sheets (silk, cotton, denim, spandex, cryosuit shell, nylon webbing, leather, rubber) and rigids (steel, brass, aluminium, titanium, plastic, wood). SI units per unit area, so a material behaves the same at any mesh resolution. Each preset names a look for the renderer. `list_materials` over MCP. |
| Flat sewing patterns | `orrunfx/cloth/pattern.py` | Any simple polygon outline (concave too) is meshed with a hexagonal lattice and Delaunay triangulation; every outline segment is checked to be a mesh edge. Seamed edges get matching vertex counts so seams pair one to one. |
| Panel placement | `Panel.position / rotation / wrap_radius` | Panels are placed around the body and can be rolled around a cylinder before sewing. The **flat pattern stays the rest shape**: no wrinkles or stretch baked in from a draped mesh (the lesson from the NeDO tests). |
| Sewing | `Seam`, `Garment.sew_time` | During the sewing phase gravity and friction are off, velocities are damped and each seam is drawn shut at a steady pace (seam rest length shrinks from the starting gap to zero), as in Marvelous Designer. Then gravity and friction come on. |
| Straps | `Strap` | A strip of sheet material between two points; `across` sets which way its width faces. |
| Hardware | `Hardware` | Rigid pieces (box-shaped for now) with density from their material; solved in the same implicit solve as the cloth, so a heavy buckle drags its strap and the strap holds it, with no lag. |
| Attachments | `Attachment`, `attach` command | Pin a strap end or a garment edge (or one point of it) to the world, a hardware piece, or a collider. `length` pins a patch (riveted or stitched, holds bending) instead of one row (a hinge, like a strap looped over a buckle bar). Hard or with a stiffness. |
| Animated colliders | `AnimatedBox`, `solvers/animated.py` | Keyframed boxes (position, rotation) standing in for characters and props until animated meshes and mocap land. Driven by the clock, they push every solver coupled to them. |
| Coupling | `solvers/cloth_vbd.py` | Colliders of other solvers are mirrored as kinematic bodies that keep moving between sync points. Contact forces the cloth puts on them are averaged over the sync interval and sent back (lagged two-way), so cloth weighs on a rigid crate. A body coupled to several solvers gets the sum of their reactions. |
| Air drag | `ClothSolver(air_drag=...)` | Per-triangle air resistance, strong against the face and weak along it. Wind fields (phase 3) plug in here. |
| Backends | `ClothSolver(backend=...)` | `vbd` now. `nedo` is reserved: it reports that Newton has no `SolverNeDO` yet. |

## Gate

`python -m orrunfx.cloth.gate --device cuda:0` builds the shot through MCP calls only: a two-panel tunic (sloped shoulders,
neckline, side seams) sewn onto a torso-and-neck stand-in that then sways, rises and turns, with two leather straps
riveted to the hips carrying a brass and a plastic buckle. Ten checks: finite, seams shut, tunic rests on the shoulders,
follows the torso, no cloth inside the body, fabric stretch, strap stretch, pins hold, heavy buckle loads its strap more,
buckles hang below the roots. It runs as a regression test (`tests/coupling/test_cloth_gate.py`) on CPU in CI.

Last CPU run (resolution 0.04 m, 640 points, 48 substeps): seam gap 0.2 mm, tunic follows the torso within 1.5 cm,
no penetration, tunic stretch p99 0.5 % (worst 0.9 %), pins within 0.06 mm.

## Known limits (next milestones)

1. **Stiff leather in VBD.** At 48 substeps and 10 iterations VBD does not fully converge on stiff, light strips: a
   leather strap bends and stretches more easily than its material says (strain-based tension reads about 7x the
   buckle's weight; it falls to about 1.3x at 96 substeps). The fix in the roadmap is rods for straps and tethers
   (Newton's cable / rod joints solved with AVBD, or Stable Cosserat Rods via YarnBall), with sheets only for wide
   leather pieces. Until then, give strap-heavy shots more substeps. A side effect: a light buckle on a
   leather strap keeps whipping around after the body stops instead of settling, so the gate only asks the heavy
   brass buckle to settle below its root. The ZOZO contact solver (core backend, next) is the first fix to try.
2. **Box colliders only.** Characters are boxes; animated meshes with SDFs, FBX/USD/Alembic/BVH import come next.
3. **Hardware is box-shaped.** Mesh import (FBX, OBJ, USD, glTF) with convex decomposition comes next.
4. **Seams are springs.** After sewing they stay as stiff springs rather than being welded into one mesh; welding and
   seam-line bending (seam allowance stiffness) come with the pattern editor.
5. **No cloth self-contact by default** (`self_contact=True` turns on VBD's self-contact; it is slower on CPU).
6. **Strap through buckle** (sliding attachments) is roadmap stage 2 and not started.
7. Cloth is not yet written to the USD cache or drawn in the viewport (UI thread).

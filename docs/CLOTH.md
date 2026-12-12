# Cloth engine (phase 2, first milestone)

This is the garment side of phase 2: sewing-pattern garments, straps and rigid hardware, solved with the ZOZO
contact solver (the hero backend) or Newton's VBD solver, and plugged into the coupling layer. Destruction (the other
half of phase 2) comes later.

## Backends

| Backend | Use it for | Notes |
| --- | --- | --- |
| `zozo` | Hero garments, stiff leather, layered outfits | ZOZO contact solver (st-tech `ppf-contact-solver`, Apache 2.0): implicit, intersection-free contact for shells, rods and solids. Holds stiff leather at its real bending rigidity: a leather cantilever lands on the elastica at 1x, 10x and 100x stiffness, at any resolution, where VBD and position-based rods droop. CUDA on Windows and Linux (native, no WSL), plus a CPU backend. Colliders must be keyframed (`AnimatedBox`): coupling is one way. |
| `vbd` | Fast previews, cloth pushing simulated rigid bodies | Newton VBD. Two-way lagged coupling with rigid bodies. Under-converges on stiff leather (see known limits). |
| `auto` (default) | | `zozo` when it is installed and no simulated rigid body is coupled into the cloth, else `vbd`. |

Pick one with `set_settings(cloth_backend=...)` over MCP, `Scene.settings.cloth_backend`, or
`python -m orrunfx.cloth.gate --backend zozo`.

**Orrun FX's own ZOZO build.** Orrun FX ships ZOZO with its own patches (`packaging/zozo/*.patch`), which add
buckling (Marvelous Designer's buckling ratio) to shell bending: `SheetMaterial.buckle_ratio` (share of the
bending stiffness kept, 1 = off) and `buckle_curvature` (1/m, past which a fold softens). The force is exact; the
Hessian is scaled by the same secant ratio, so it stays PSD and Newton converges to the buckled shape. Upstream
does not take pull requests, so the patches stay ours (Tora's decision, 2026-12-12). `zozo-release.yml` builds
the patched solver (Linux and Windows, CUDA and CPU) with upstream's own build scripts and publishes it as a
`zozo-...` release of this repository; setup and `python -m orrunfx.solvers.cloth_zozo install` take it in
preference to upstream's release. CI's ZOZO job applies the same patches. `cloth_zozo.has_buckling()` tells
whether the loaded ZOZO carries them; a material that buckles is refused on one that does not.

**Installing ZOZO.** Setup installs it (`python -m orrunfx.solvers.cloth_zozo install --dest DIR`). By hand on
Windows, download the latest `zozo-...` release of this repository (or upstream's, without buckling, from the
[ZOZO releases page](https://github.com/st-tech/ppf-contact-solver/releases)) and unzip it (no Python, CUDA toolkit or
admin rights needed). From source (Linux, or any OS for the CPU backend): clone the repository and run
`cargo build --release --features cpu` (or `cuda`) with `CARGO_TARGET_DIR=target/<backend>`. Then
`pip install -e ".[zozo]"` for the Python packages its frontend imports, and set `ORRUNFX_ZOZO_ROOT` to the ZOZO
folder (and `CARGO_TARGET_DIR` to the build, for a source build). CI builds the CPU backend from a pinned commit and
runs the ZOZO tests (`-m zozo`). A packaged release carries a `.ppf-selfcontained` marker that makes ZOZO refuse
every write outside its own folder, for the whole Python process; Orrun FX deletes it when it installs or loads ZOZO,
so caches and renders can go anywhere.

**How the adapter maps things** (`solvers/cloth_zozo.py`): each garment is one shell object, its seams are ZOZO
stitches, and its bending rest shape is the flat pattern. Sewing runs without gravity, friction or momentum
(quasi-static), then they come on. Straps are shells, hardware pieces are stiff solids with their material's density,
and strap ends are held on hardware with ties (exact, no stiffness). Keyframed colliders and anything riveted to them
follow pin scripts sampled from their keys. Materials map as `density` = areal density, `young-mod` = stretch /
density with the StVK membrane, and `bend` = 1.2e5 x D / density (calibrated against the elastica). ZOZO runs as a
separate process held between frames; Orrun FX advances it one frame at a time and reads the vertices back.

## What works

| Piece | Where | Notes |
| --- | --- | --- |
| Physical material library | `orrunfx/cloth/materials.py` | Sheets (silk, cotton, denim, spandex, cryosuit shell, nylon webbing, leather, rubber) and rigids (steel, brass, aluminium, titanium, plastic, wood). SI units per unit area, so a material behaves the same at any mesh resolution. Each preset names a look for the renderer. `list_materials` over MCP. Sheets can bend more stiffly along one grain (`bend_weft_scale`, `bend_warp_scale`; u is the weft), on ZOZO. |
| Flat sewing patterns | `orrunfx/cloth/pattern.py` | Any simple polygon outline (concave too) is meshed with a hexagonal lattice and Delaunay triangulation; every outline segment is checked to be a mesh edge. Seamed edges get matching vertex counts so seams pair one to one. Edges can be cubic Béziers (`Panel.curves`: necklines, armholes, curved hems), their points spaced evenly along the curve; square holes punch through a panel (`Panel.holes`). Darts (`Panel.darts`: edge, at, width, depth) cut a wedge into a straight edge and are sewn shut with the seams, so a flat panel takes a curve (a waist or bust dart); the edge keeps its number and point count. Inner darts (`Panel.inner_darts`: u, v, width, length) cut a diamond out of the panel's inside and sew its two sides shut, tip to tip (a fitted waist with no seam there). Straight fold lines (`Panel.folds`) are followed by the mesh exactly, with a rest fold angle (ZOZO): a cuff, a lapel, a crease; a fold end on the outline takes over the outline point nearest it, so seam point counts stay the same. |
| Panel placement | `Panel.position / rotation / wrap_radius / cone_apex` | Panels are placed around the body and can be rolled around a cylinder, or a cone (flared skirts, capes, A-line robes), before sewing; both rolls keep every length of the flat pattern. The **flat pattern stays the rest shape**: no wrinkles or stretch baked in from a draped mesh (the lesson from the NeDO tests). |
| Sewing | `Seam`, `Garment.sew_time` | During the sewing phase gravity and friction are off, velocities are damped and each seam is drawn shut at a steady pace (seam rest length shrinks from the starting gap to zero), as in Marvelous Designer. Then gravity and friction come on. Edges of different lengths gather: points pair at the same share of each edge, so a ruffle twice as wide gathers into its band (Marvelous Designer's M:N sewing). `Garment.tacks` (`Tack`) stitch one point to another ("panel:edge:k") the same way: a corner caught up, a cuff turned back. |
| Shrinkage and gathering | `Garment.shrink_weft / shrink_warp`, `Attachment.gather` | A garment's rest shape shrinks across (weft) or along (warp) during sewing, as Marvelous Designer's shrinkage: a belt cut loose enough to start clear of the layers under it cinches them. A gathered pin pulls a waistband or drawstring in towards its collider while sewing. ZOZO does both while sewing; VBD starts the garment already shrunk and ignores gathering. |
| Inflation | `Garment.pressure` | Pressure in pascals on a closed garment (pillows, puffer baffles), ZOZO only. Each panel's faces are turned to point away from the garment's middle, since ZOZO pushes along each face's normal; ZOZO's `pressure` is three times the pascals (calibrated: a free sheet accelerates at p / (3 x areal density)). |
| Layer order | `Garment.layer`, `Panel.layer`, `Garment.contact_offset`, `orrunfx/cloth/layers.py` | As Marvelous Designer's layers: 0 next to the body, higher numbers outside; a panel can sit on a higher layer than its garment (a patch pocket). Before the run starts, any part of a higher layer that its placement left inside, or within 4 mm of, a lower layer is pushed out, away from the nearest body point (or the garments' middle axis with no body), and the push fades over 6 cm of cloth around it so the sheet moves smoothly. A pushed garment rests as cut, so it pulls back in onto the layer under it. ZOZO's contact then never lets the layers cross; on VBD they hold only with self-contact on. `contact_offset` (m) is ZOZO's contact offset (a larger contact radius on VBD): stacked layers sit that much apart, like thick wool over a shirt. |
| Describe an outfit | `orrunfx/cloth/outfit.py`, `describe.py`, `dress` and `plan_outfit` commands | See below. |
| Straps | `Strap` | A strip of sheet material between two points; `across` sets which way its width faces. |
| Hardware | `Hardware` | Rigid pieces with density from their material; solved in the same implicit solve as the cloth, so a heavy buckle drags its strap and the strap holds it, with no lag. `shape` "box" (solid) or "frame" (a buckle frame a strap passes through: a rectangular ring `bar` wide, opening along local z, `slots` 1 or 2 as on a slide). `fixed` holds a piece where it is (riveted to something solid); with `keys` a fixed piece is moved (ZOZO). `prong` adds a buckle's tongue. `shape` "mesh" is a modeled piece (ring, D-ring, clasp, plate) from an OBJ, USD or glTF/GLB file (`source`, `prim`, `scale`; glTF is turned from Y up to Z up) or inline `points` and `triangles`; it must be a closed surface, and its volume gives its mass. |
| Attachments | `Attachment`, `attach` command | Pin a strap end or a garment edge (or one point of it) to the world, a hardware piece, or a collider. `length` pins a patch (riveted or stitched, holds bending) instead of one row (a hinge, like a strap looped over a buckle bar). Hard or with a stiffness. |
| Animated colliders | `AnimatedBox`, `solvers/animated.py` | Keyframed boxes (position, rotation) for simple props and stand-in bodies. Driven by the clock, they push every solver coupled to them. |
| Character bodies | `MeshCollider`, `import_character`, `scene/usd_character.py` | Triangle-mesh bodies the cloth collides with, from USD: an InsideOut character package (its collision proxy) or a shot that animates it, skinned with UsdSkel at every time code so the body deforms through the shot. Still or moving on `zozo`, still on `vbd`. Also inline points and triangles for props. Needs `usd-core` (the `usd` extra). |
| Coupling | `solvers/cloth_vbd.py` | Colliders of other solvers are mirrored as kinematic bodies that keep moving between sync points. Contact forces the cloth puts on them are averaged over the sync interval and sent back (lagged two-way), so cloth weighs on a rigid crate. A body coupled to several solvers gets the sum of their reactions. |
| Air drag | `ClothSolver(air_drag=...)` | Per-triangle air resistance, strong against the face and weak along it. Wind fields (phase 3) plug in here. |
| Backends | `settings.cloth_backend` | `zozo`, `vbd` and `auto` (see above). `nedo` is reserved: it reports that Newton has no `SolverNeDO` yet. |

## Describe an outfit

`dress("a knee-length linen tunic with long sleeves, a leather belt with a brass buckle, a pouch, a knife and a
canteen, and a wool cloak")` builds the outfit in three steps:

1. **Words to a spec.** `plan_outfit` (or `describe.parse_outfit`) turns the sentence into an outfit spec and reports
   every word it used, assumed or ignored ("boots: not supported yet"). An agent can also write the spec itself, for
   example from a picture it has looked at, and pass it to `dress(outfit=...)`.
2. **Spec to sewing patterns.** Each piece is drafted from the body's measurements as real flat panels: front and back
   with armholes and a neckline (round, V or boat), sleeves whose caps match the armholes, flare as a share of the
   length, skirts as two flared panels, trousers as a front and a back panel per leg with a crotch extension, a cape
   as a sector of a circle, a belt as a strip. A top can have a stand collar (a front and a back band) or a two-piece
   hood; their bottom edges are cut in segments as long as the neckline edges they are sewn to. Pieces are placed
   around a box mannequin in layers (skirt or trousers, then top, then belt, then cape), each rolled onto a cylinder
   or cone just clear of what is under it, and seams are oriented so the nearer ends sew together.
3. **Sewing and wearing.** The sewing phase closes the seams, the belt shrinks across to cinch the top at the waist
   and rests on the hips, the skirt's and trousers' waists are drawn onto the waist like a drawstring, the cape is
   pinned along its top, and belt items hang from the belt: pouches and sheaths are tied to it, a canteen hangs on a
   short strap from a ring. A belt with a buckle is threaded through it like a real one: the buckle is a frame
   standing across the belt at the front, one end of the band is tied to its bar, and the band goes once round
   (`Panel.path`, a row laid along a line by arc length) and out through the frame's opening, its 7 cm tail
   lying over the tied end. The frame has a prong across its opening, and the band a hole punched where it passes
   through (`Panel.holes`, square holes in any pattern piece, the mesh graded finer round each), laid round the
   prong with clearance on every side. Nothing else holds the band: sewing shrinks it to the waist, it cinches
   against the prong and stays up, on the mannequin and on a real body (base body: seams 9 mm, belt settles 2.5 cm
   onto the hips over 3 s). `Attachment.where` "panel:@share" (a line across a panel) can still hold a band to
   hardware directly; ZOZO ties points inside a frame's opening to its eight outer corners.

**Trousers start around each leg.** Rolled around the whole body, a trouser panel's inseam would have to pass
between the thighs to close, and the solver locks up there. So each panel's rows are laid around the body's parts
instead (`Panel.rings`, see `pattern.arrange`): below the crotch around its own leg (a superellipse that hugs the box,
so the two legs' tubes do not touch), at the crotch around the hips with the crotch extension laid in under the body,
and above it around the hips. Every seam then starts within 2 cm. The start pose is not the cut shape, so the ZOZO
adapter gives the solver the flat pattern as the rest shape (`set_rest_vert_anim`); a shrinking belt in the same scene
then shrinks through its rest shape too. Trousers are meshed at 4 cm or finer: coarser cloth locks up between the
thighs while the waistband draws in.

**For an agent or a vision model:** `plan_outfit` also returns the spec's JSON Schema (`outfit.outfit_schema()`), so a
model that looks at a picture can fill in every field, not only the ones the sentence named.

The spec:

```
{"name": "kestrel", "resolution": 0.035, "motion": "still | sway",
 "body": {"height": 1.75, "chest": 0.96, "waist": 0.80, "hips": 0.98, "arm_angle": 45, "position": [0, 0]},
 "pieces": [
   {"kind": "top", "material": "linen", "length": "waist | hip | thigh | knee | calf | ankle",
    "sleeves": "none | short | elbow | long", "neckline": "round | v | boat", "fit": "fitted | regular | loose",
    "sleeve_fit": "fitted | regular | loose | null", "collar": "none | stand", "hood": false, "flare": null},
   {"kind": "skirt", "length": "knee", "fit": "regular", "rise": "low | mid | high", "flare": null},
   {"kind": "pants", "length": "thigh | knee | calf | ankle", "fit": "regular", "rise": "mid", "flare": null},
   {"kind": "cape", "length": "knee", "flare": 0.3},
   {"kind": "belt", "material": "leather", "buckle": "brass | null",
    "items": [{"kind": "pouch | sheath | canteen", "material": null, "side": "auto | left | right | front | back"}]}]}
```

Defaults: trousers are ankle length in cotton with a mid rise; a skirt sits low; everything else is hip length.
One of each kind per outfit, and trousers and a skirt not together yet.

The mannequin is boxes (chest, waist, hips, neck, head, arms in an A-pose, legs) sized from the measurements, named
`<name>_torso`, `<name>_waist` and so on, so the outfit can be posed or swapped for an animated character later. The
character faces -y; its left is +x.

### Outfit gate

`python -m orrunfx.cloth.outfit_gate --backend zozo` dresses the sentence above through MCP calls only and checks:
the sentence became the right garments and hardware, seams shut (under 12 mm), no cloth inside the body, fabric
stretch p99 under 5 % (the cinched belt under 10 %), the belt cinched in by more than 20 % and resting on the hips,
the buckle in front and the items hanging from the belt, the tunic's hem at the knee, the cloak behind and pinned, and
(with `--motion sway`) the tunic following the body. Last CPU run (resolution 0.04 m, 1.5 s still, 2252 points):
passes in about 150 s; seams 7.5 mm (the widest is where the sleeve cap, shoulder and armhole meet in the A-pose),
tunic stretch p99 1.1 %, belt cut 1.41 m and worn 1.08 m, hem 0.3 cm from the knee.

## Gate

`python -m orrunfx.cloth.gate --device cuda:0` builds the shot through MCP calls only: a two-panel tunic (sloped shoulders,
neckline, side seams) sewn onto a torso-and-neck stand-in that then sways, rises and turns, with two leather straps
riveted to the hips carrying a brass and a plastic buckle. Ten checks: finite, seams shut, tunic rests on the shoulders,
follows the torso, no cloth inside the body, fabric stretch, strap stretch, pins hold, heavy buckle loads its strap more,
buckles hang below the roots. It runs as a regression test (`tests/coupling/test_cloth_gate.py`) on CPU in CI.

Last CPU runs (resolution 0.04 m):

| | VBD (48 substeps) | ZOZO |
| --- | --- | --- |
| Time for 3.5 s | about 140 s | about 65 s |
| Seam gap | 0.2 mm | 2.1 mm (stitches close to contact distance) |
| Tunic follows the torso | within 1.5 cm | within 0.4 cm |
| Tunic stretch p99 / worst | 0.5 % / 0.9 % | 0.15 % / 0.4 % |
| Brass buckle strap tension (weight 1.33 N) | about 10 N (under-converged) | 1.52 N (buckle plus strap) |
| Pins | within 0.06 mm | exact |

## Modeled hardware

`Hardware(shape="mesh", source="d_ring.obj", scale=0.01)` brings in a piece modeled in Blender or anywhere else: an
OBJ (polygons are split into fans, texture and normal indices ignored) or a USD mesh (`prim` picks it; transforms and
the stage's metres per unit are applied). Points written twice along texture seams are merged. The surface has to
be a closed solid, every edge shared by two triangles running opposite ways, and a piece authored inside out is
turned outward; an open or torn mesh is refused with the number of open edges, since a piece with holes has no volume
and so no mass. The piece's own coordinates are kept: `position` and `rotation` place its origin.

On ZOZO the piece is filled with tetrahedra by fTetWild (`pytetwild`, MPL 2.0, in the `zozo` extra), one thread so
it meshes the same way every run, and solved as a stiff solid like the other hardware, so a strap can pass through a
ring's hole and the ring hangs on it (`tests/cloth/test_mesh_hardware.py`). VBD collides with the surface as a
solid Newton mesh. Hardware stiffness on ZOZO is `young-mod` 3e4 per density (steel reads as E = 2.4e8 Pa, rigid under
strap loads); stiffer solids made ZOZO's solve under-converge, and a dropped buckle sank at 1 cm/s instead of falling.

## Straps through buckles

A buckle frame is `Hardware(shape="frame")`: a rectangular ring in its local xy plane, `bar` wide, with the strap's way
through along local z (`slots=2` adds a centre bar, as on a slide). A strap goes through it by being laid through
it: `Strap.path` lists points the strap passes on its way from `start` to `end`, so it can start threaded and
folded back. A laid strap is not stretched (each row sits at its arc length along the path) and rests straight and
flat, so it bends back towards straight as it would. On ZOZO the strap then slides through the frame by contact
with the frame's friction; nothing else holds it, so it can be pulled through, tightened or let out.

```python
Hardware("buckle", (0, 0, 1.0), (0.022, 0.01, 0.003), material="steel", shape="frame", bar=0.005, fixed=True)
Strap("strap", (0, -0.02, 1.0), (0, 0, 1.15), width=0.025, across=(1, 0, 0),
      path=((0, -0.05, 0.95), (0, -0.05, 0.80), (0, 0.05, 0.80), (0, 0.05, 0.95), (0, 0, 0.985), (0, 0, 1.03)))
```

That strap is stitched beside the buckle, loops down round a post, and comes back up through the slot; a hand pulls
the tail 16 cm and the loop cinches up snug under the post (`tests/cloth/test_buckles.py`). A strap pulled through a
fixed buckle carries the pull to a weight on its other end, straight or from the side, and stays in the slot.
Rules: the strap must not start touching the frame or a box it is tied to (ZOZO refuses a scene that starts
intersecting), and the slot must be wider than the strap and taller than its thickness.

### Latches

A latch is a part through a hole in the strap. `Strap.holes` punches square holes on the strap's centre line
(`(distance from the start, size)`; the mesh gets grid lines on their edges). `Hardware.prong` adds a buckle's
tongue across a one-slot frame: a strap laid through the frame with a hole at the frame holds on the prong by
contact alone. To let go on cue, make the tongue its own fixed piece and move it with `keys` (position and
rotation per time, held at its pose until the first key): swung down about its end, the way the load pulls,
it slips out of the hole and the strap slides away through the buckle. Pulling a loaded pin straight out
along its axis drags the strap with it by friction, as a real one would. In `tests/cloth/test_latches.py` a
weight on a strap through a buckle falls with no latch, hangs on a prong, and falls once the tongue swings out.

## Character bodies from InsideOut

InsideOut publishes each character as a versioned USD package (its `docs/USD_PACKAGE.md`): plain-text USD,
Z up, metres, a `SkelRoot` with a UsdSkel skeleton, and a collision proxy at `/<Name>/Geo/<Body>_Proxy`
(purpose "proxy", `insideout:collider = true`) that inherits the body and so skins with it.
`import_character(path)` adds it as a `MeshCollider`:

- `path` is the character's folder (the newest version in `versions.json`), a package's root `.usda`, or a
  shot that sublayers or references the package and binds a `SkelAnimation`.
- The proxy is fan-triangulated and posed with UsdSkel at every time code of the shot (`start` is the time
  code at t = 0); the ZOZO backend then drives the body through those poses, so cloth on it rides along.
- A body is also an attachment target: `attach(object, where, target=<body>)` holds the points where they
  are on the body, following their three nearest body points as it is skinned (a strap riveted to the
  chest leans with it). On VBD the body is still, so this is a pin.
- The result also gives the package's measurements (`insideout:measure:*`: height, mass, BMI, age), its
  version and bounds, and `body`: girths taken from the mesh the way a tape would (`cloth/fit.py`: the
  body is cut with planes, the girth is the torso loop's convex-hull perimeter; hips the widest between
  46 and 56 % of the height, waist the narrowest between 58 and 68 %, chest the widest up to the armpits,
  plus the A-pose arm angle). Pass it as an outfit spec's `body` and the patterns are drafted to that
  character. The base body measures 86 / 69 / 90 cm, arms 46 degrees down, in 0.6 s.

### Dressing an outfit on a character

Give an outfit spec `character: <body name>` (a still mesh collider in the scene) and `dress` drafts and
places it on that body instead of on the box mannequin. A box mannequin cannot simply be swapped in: on
the base body its boxes stand up to 13 cm out of the skin. So `fit.mesh_frame` reads the mannequin frame
off the mesh itself:

- **Levels** from horizontal cuts: the crotch is the first cut whose largest loop surrounds the body's
  axis, the shoulders where the cut narrows to the neck above the armpits, knee and ankle by proportion.
- **Layout sizes** are the body's own reach at each level (shrunk by 2^-1/4, because garments are laid on
  power-4 superellipses around the boxes). The legs are followed cut by cut (`Frame.leg_at`), since a real
  stance leans them out towards the feet, and a waistband slides onto the waist's own outline
  (`Frame.waist_quarter`, the cut's convex hull) rather than onto a box.
- **Anchors** (torso, waist, pelvis, neck) are boxes that fit inside every cut over their span (85 % of
  the largest), so they never touch the cloth. They only carry what hangs from the body (a waistband's
  slide, a cape's pins); the mesh itself is what the cloth rests on.
- **Arms** are followed, not assumed straight (`fit.trace_limb`): from the upper arm the mesh is cut
  across the arm's own direction every centimetre, the next centre is the middle of that cut, and the
  direction turns with the centres, so the trace goes round a bent elbow and stops at the fingers. That
  gives the arm's centre line, its true thickness (a level cut through a leaning arm reads it too thick),
  the upper-arm girth the sleeve is cut to, and the wrist (the thinnest place in the far half). A sleeve
  then starts as a bent tube around that line (`Panel.spine`, `pattern.spine_points`): each row goes
  round the arm where it will sit, the line is rounded until it bends no tighter than the tube is wide
  (so rows do not cross inside the elbow), and the frame is carried down the line without twist. A
  sleeve cap's front half is found from the cap itself, since a real arm reaches forward.

On the InsideOut base body a sleeveless top, tops with short, elbow or long sleeves (with or without a
hood), a skirt, trousers, a cape, and a top with trousers and a belt all sew shut (seams 2 to 12 mm
after 1.5 s on CPU; long sleeves 8 mm, where a straight sleeve tube left 5 to 9 cm open on the base
body's bent arms).

**An animated character** (a shot from `import_character`) is dressed on its first pose: the body holds
that pose (`MeshCollider.hold`, the outfit's sewing time plus half a second) while the outfit is sewn on,
then the shot plays. The anchor boxes ride the body: each is keyed to the rigid motion that best fits
the body's points around it (`outfit.follow_body`), so a waistband slid onto the waist anchor goes where
the waist goes. The floor goes 5 mm under the lowest point a moving body reaches, since ZOZO cannot drive
a pinned foot along an analytic wall it touches. Zero-area triangles in a collision mesh
are dropped, since ZOZO refuses them. Tests: `tests/cloth/test_dress_character.py`, on a figure built of
tubes (`tests/cloth/figures.py`).

Checked in `tests/cloth/test_mesh_colliders.py` with a small package written by InsideOut's own publisher
(`tests/data/insideout`): a scarf hangs on the still body and rides along when the shot walks it and leans
its spine. The real base body (13,718 points, 104 joints) reads in 0.3 s and builds in ZOZO cleanly.

### Snaps

A `Snap` (a press stud, clasp or magnet) joins two points and can let go again. One half sits on cloth (`a`,
`a_where`: a garment point `"panel:edge:k"`, or a strap's `"start"` / `"end"`), the other on cloth or on a free
hardware piece (`b`, `b_where`; for hardware the point of it nearest the first half). With `engage_time` it shuts
at that time. Without, it shuts by itself the first time the halves come within `distance` of each other, also
when they pass between two frames. The halves are drawn together at half a metre a second, then held 1 mm apart
and square to the cloth; `stiffness` [N/m] is how firmly at first (the hold stiffens as it is pulled open).
`release_time` lets go. A snap engaged at 0 s is a tack between two garments (a lining caught to its shell). `ZozoClothSolver.snap_state(name)` tells whether a snap is shut, when it engaged and how
far apart its halves are.

ZOZO cannot add a constraint to a running simulation, so each snap is in the scene from the start as two
weightless, limp triangles tied to the two halves (two arms in the first half's cloth, square to each other, and
the second half's point). A timed snap keys their stiffness on and their rest shape shut. A snap on touch is found
by running: at the frame the halves meet, the run is built again with that snap keyed in at that time and
replayed up to the present frame, which on the CPU retraces the first run exactly. A shot with touch snaps so
costs one replay per snap that shuts (snaps shutting in the same frame share one). Halves more than 1.25 m apart
when a timed snap engages are refused. Not on VBD. Tests: `tests/cloth/test_snaps.py` (two straps snap together
and part again, a swinging strap is caught as it passes, a sheet's corner is caught up, a charm hangs from a
strap until it is let go).

## The 2D pattern window

The **Cloth** workspace (Ctrl+7) puts a garment's flat pattern beside the 3D view, the way a pattern maker works.
The window draws the garment straight from the scene and sends pattern commands (`cloth/commands.py`, MCP group
`pattern`), so anything you do there an agent can do too, and every edit is one undo step. Each edit is checked by
meshing the garment before it is accepted. Before simulating, the 3D view shows where every panel starts, panel by
panel in its fabric's colour, so edits show at once; the panel picked in 2D lights up in 3D.

| Tool (key) | What it does |
| --- | --- |
| Select (Q) | Drag a panel to move it in the window (`Panel.layout`, the cloth is unchanged); click an edge to see its length; click a seam's edge, then Delete removes it and F flips it |
| Edit Points (W) | Drag corners (Shift adds to the selection) and curve handles; double-click an edge to add a point; Delete removes the point |
| Curve (C) | Drag an edge sideways to bow it; drag it back to straighten |
| Rectangle (R), Ellipse (E), Polygon (P) | Draw a new panel (polygon: click the corners, double-click or Enter closes). In a scene with no garment the first panel starts one |
| Seam (S) | Click an edge, then the edge to sew it to; the direction is chosen so the seam does not twist |
| Dart (D), Hole (H), Notch (N), Internal Line (L) | Add those where you click (a line: drag across the panel) |

The bar over the window picks the garment, sets the selected panel's fabric and mirrors a panel into a linked
left/right copy (`Panel.mirror`). Seams show in matching colours on both of their edges, with a dot where each edge
starts; a seam that would cross itself is drawn red. Panels with no `layout` sit in a row (`cloth.edit.layouts`).

Edge numbers matter: inserting or deleting a corner renumbers the edges after it, and seams, darts, curves, notches,
pins ("panel:edge"), tacks and snaps all follow. A point reference "panel:edge:k" keeps its k (the k-th meshed point
along the edge), so after a split it may move along the cloth; the command warns when that happens.

## Instant preview: Orrun Drape

Our own small drape network, trained on our ZOZO sims, previews a garment in well under a second;
ZOZO still makes the final cloth. See [NEURAL_CLOTH.md](NEURAL_CLOTH.md).

## Known limits (next milestones)

1. **Stiff leather in VBD.** At 48 substeps and 10 iterations VBD does not fully converge on stiff, light strips: a
   leather strap bends and stretches more easily than its material says (strain-based tension reads about 7x the
   buckle's weight; it falls to about 1.3x at 96 substeps). The fix in the roadmap is rods for straps and tethers
   (Newton's cable / rod joints solved with AVBD, or Stable Cosserat Rods via YarnBall), with sheets only for wide
   leather pieces. Until then, give strap-heavy shots more substeps. A side effect: a light buckle on a
   leather strap keeps whipping around after the body stops instead of settling, so the gate only asks the heavy
   brass buckle to settle below its root. **Fixed by the `zozo` backend**, which holds the real stiffness.
2. **Colliders:** boxes, and triangle meshes from USD (InsideOut characters, skinned per frame). Not yet: FBX,
   Alembic and BVH import, SDF colliders, and moving meshes on VBD. Garments are still drafted for the box
   mannequin; sizing them from a character's measurements comes next.
3. **Hardware is boxes and buckle frames.** Mesh import (FBX, OBJ, USD, glTF) with convex decomposition comes next.
4. **Seams are springs.** After sewing they stay as stiff springs rather than being welded into one mesh; welding and
   seam-line bending (seam allowance stiffness) come with the pattern editor.
5. **No cloth self-contact by default in VBD** (`self_contact=True` turns it on; it is slower on CPU). ZOZO always
   has full contact, including cloth on cloth.
6. **Straps through buckles** slide by contact on ZOZO (see below). VBD builds frames but its strap contact is too
   loose to thread reliably. Latches hold by a prong through a punched hole and release by keyframed hardware
   (ZOZO only); a character unbuckling with their hands (contact-driven adjustment) is the stretch stage.
7. Cloth is not yet written to the USD cache or drawn in the viewport (UI thread).
8. **Outfits:** tops (with a stand collar or a hood), skirts, trousers, capes and belts with box-shaped items; one of
   each per outfit; no jackets with open fronts, cuffs, pockets or pleats yet; no hood on a cape yet. Seams where
   sleeve cap, shoulder and armhole meet close to about 1 cm in the A-pose, and where the hood or collar meets the
   shoulder seam to about 2.5 cm at 3 to 4 cm resolution (fabric elsewhere closes to a few mm). Trousers close to
   about 1 cm in cotton, denim and canvas (ZOZO's stitches get stronger with the fabric's stiffness, see
   `cloth_zozo.stitch_stiffness`: with the default stitch, canvas crotch seams stayed 3.5 cm open). The belt's leather takes its load at the buckle ties (local
   stretch up to about 10 %) until outfit belts are threaded through their buckles (frames are built; the belt builder does not use them yet); images go through an agent that writes the spec
   (no local image-to-pattern model yet).
9. **ZOZO limits for now:** one material per garment (the first panel's), colliders must be keyframed (no two-way
   coupling with simulated rigid bodies), and one ZOZO simulation per machine at a time.

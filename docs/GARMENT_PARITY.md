# Garment feature checklist: Marvelous Designer

This maps what Marvelous Designer (MD) does for garments to the Orrun FX roadmap, so nothing important is missed. It is the garment companion to [FEATURE_PARITY.md](FEATURE_PARITY.md). It was built from MD's **public user guide, help-centre articles and release notes only** (links at the end). Every feature is built in our own code, with our own UI and our own assets. No MD assets, presets, file internals or interface designs are copied.

Marks are the same as in FEATURE_PARITY.md: **Built** (already in the code), **Covered** (in the roadmap), **Add** (new, added here with its phase), **Better** (we plan to beat MD, and say how), **Blender** (use Blender), **Skip**.

Versions checked: MD 2024.2, 2025.0, 2025.1, 2025.2 and 2026.0.

**Where we start ahead.** MD is a garment tool with its own solver, and its garments end up as caches. In Orrun FX garments live in the same scene as rigid destruction, fluids, smoke and wind, so cloth on a crashing pod, wet cloth and cloth in smoke just work through the coupler. Every action is an MCP command, so an agent can drive the whole garment workflow. Hardware has real physical properties. The open questions are 2D pattern editing and the UI.

---

## 1. Pattern drafting (2D)

| MD feature | What it does | Orrun FX | Phase |
| --- | --- | --- | --- |
| Polygon, rectangle and circle pattern tools | Draw panels as outlines | **Built**: any polygon outline (`Panel.outline`), and Rectangle, Ellipse and Polygon tools in the 2D pattern window (Cloth workspace; `add_panel`) | 2 (UI) |
| Curves (Bézier / smooth curve points) on pattern edges | Curved necklines, armholes | **Built**: `Panel.curves` makes any outline edge a cubic Bézier; its points are spaced evenly along the curve, so it sews to straight or curved edges like any other. **Built**: curve editing in the 2D pattern window (Curve tool and handles; `bend_edge`, `set_edge_curve`) | 2 |
| Edit points, edit curvature, edit segment length | Precise pattern edits, numeric input | **Built**: drag, add and delete points in the 2D pattern window, edge lengths on click, numeric `set_pattern_point`; every seam, dart and pin follows renumbered edges. **Add**: numeric fields in the window, snapping, segment length entry | 2 (UI) |
| Internal lines, internal shapes, holes | Fold lines, pockets, cut-outs inside a panel | **Built** in part: square holes punched through any panel (`Panel.holes`, graded mesh round each; belts use them for the buckle's prong). **Add**: internal lines as mesh-conforming edges (for folds, pleats, topstitch), holes of any outline | 2 |
| Darts | Shaping by taking in a wedge | **Built**: `Panel.darts` (edge, at, width, depth) cut a wedge into a straight edge and sew its legs shut while sewing, so a flat panel takes a curve; the edge keeps its number and its point count, so seams to it are unchanged (both backends). `Panel.inner_darts` (u, v, width, length) are diamond darts inside a panel, sewn shut side to side. **Add**: darts on curved edges, slanted inner darts | 2 |
| Symmetric patterns and unfold | Edit one side, mirror the other | **Add**: linked symmetric panels | 2 |
| Pattern trace and flatten | Draw on the 3D garment or avatar, get a flat pattern | **Covered** ("scan and photo to garment" is phase 4). **Add**: flatten a selected 3D area into a pattern (LSCM / ARAP flattening) | 3 |
| Pattern Drafter, Pattern Archive (2025.1, 2026.0) | Parametric pattern blocks from measurements; library of patterns | **Built** in part: measurement-driven blocks for tops (shirt to robe, sleeves and sleeve fit, necklines, stand collar, two-piece hood), skirts and trousers (rise, length, crotch extension), capes and belts (`cloth/outfit.py`). **Add**: jackets with open fronts, cuffs, pockets, pleats, shirt collars, as nodes | 2 |
| Offset internal lines, seam allowance | Parallel lines inside or outside a panel | **Add** with internal lines | 2 |
| Grading and sizes | One pattern, many sizes | **Add**: grade rules as parameters on pattern nodes | 4 |
| Preserve 3D shape when scaling in 2D (2026.0) | Resize a pattern and keep the draped look | **Better**: pattern parameters are live inputs, so changing one re-sews from the previous drape (checkpoints) instead of restarting | 2 to 3 |

## 2. Sewing

| MD feature | What it does | Orrun FX | Phase |
| --- | --- | --- | --- |
| Segment and free sewing | Join two edges, or any lengths of edges | **Built**: `Seam` between outline edges, with matching vertex counts. **Add**: free sewing between any edge ranges | 2 |
| M:N sewing | One edge to several (gathers, yokes) | **Built** for gathers: a `Seam` between edges of different lengths spreads the longer edge evenly along the shorter one, so it gathers (a ruffle twice as wide gathers into its band on ZOZO, `tests/cloth/test_gathers.py`). **Add**: one edge to several edges | 2 |
| Seam line types: turned, folded, flat-felled, welded (2025.0, 2026.0) | How the seam sits and bends | **Add**: seam fold angle and seam stiffness (bending across the seam), and welding (merge seam vertices after sewing) | 2 |
| Auto Sewing (2025.0) | Finds which edges to sew | **Add**: auto sewing as an agent tool: suggest seams by matching edge lengths and placement | 3 |
| Sewing check, reversed sewing warning | Catches crossed seams | **Add**: validation that flags twisted or crossed seams before simulating | 2 |
| Seam taping (physical property, 2025.0) | Stiffer, heavier seams | **Add** with seam stiffness | 2 |

## 3. Arrangement and setup

| MD feature | What it does | Orrun FX | Phase |
| --- | --- | --- | --- |
| Arrangement points and bounding volumes | Snap panels around the body before sewing | **Built** in part: `Panel.position / rotation / wrap_radius / cone_apex` roll panels onto cylinders or cones around the body, `Panel.rings` lays a panel's rows around the body's parts (trouser legs around each leg, the crotch under the body), and outfits place every piece in layers, clear of the one under it. **Better than MD**: a panel can start laid around several body parts at once, with the solver given the flat pattern as its rest shape. **Add**: arrangement slots attached to the avatar's bones | 2 |
| Sewing simulation | Seams pull panels together | **Built**: sewing phase with gravity and friction off, damping and steady seam closing. **Better**: deterministic, frame-accurate, scriptable | 2 |
| Layers (inner / outer garment) | Layered clothing without fighting | **Built**: `Garment.layer` (0 next to the body) and `Panel.layer` (a pocket over its front); a higher layer placed into a lower one starts pushed clear of it, smoothly, and pulls back onto it as cut; ZOZO then keeps them in order. `Garment.contact_offset` keeps layers apart by the cloth's thickness. **Better than MD**: layer order is a start condition plus an intersection-free solver, so fast motion cannot swap layers. **Add**: layer order for straps, layers on the describe-an-outfit pieces | 2 |
| Freeze, deactivate, solidify, strengthen | Lock parts in place, or stiffen them while setting up | **Add**: per-part simulation state (frozen, inactive, stiffened), keyframable | 2 |
| Pin, tack | Hold points in place, or stitch two points together | **Built**: attachments to world, hardware or colliders, and `Garment.tacks` (one point of a garment stitched to another, closed while sewing: a corner caught up, a cuff turned back). tacks between two garments are snaps engaged from the start (`Snap(engage_time=0)`, ZOZO) | 2 |
| Fold arrangement, fold tool | Pre-fold cuffs and collars | **Built**: `Panel.folds` (straight internal lines the mesh follows, each with a fold angle): a flat-placed panel starts folded and rests folded on ZOZO (a panel folded up 90 degrees stays up). **Add**: curved fold lines | 2 |

## 4. Fabric and physical properties

| MD feature | What it does | Orrun FX | Phase |
| --- | --- | --- | --- |
| Fabric presets (cotton, denim, silk, leather and more) | Starting points for common fabrics | **Built**: material library with SI units per area, `list_materials` | 2 |
| Stretch weft / warp, shear | Anisotropic in-plane stiffness | **Add**: anisotropic membrane (separate weft, warp and shear), with grain direction per panel. Newton's Style3D solver supports this; VBD needs an anisotropic energy | 2 |
| Bending weft / warp / bias | Anisotropic bending | **Built** for weft and warp on ZOZO: `SheetMaterial.bend_weft_scale / bend_warp_scale` (the pattern's u is the weft); a flap droops less along its stiff grain, and the same both ways when even (`tests/cloth/test_grain.py`). **Add**: bias, and a grain angle per panel | 2 |
| Buckling ratio and buckling stiffness | Softer bending once fabric starts to fold, for fine wrinkles | **Built** (ZOZO, Orrun FX's own build): `SheetMaterial.buckle_ratio` and `buckle_curvature`; past that curvature a fold bends on at that share of the stiffness (a strip buckled from the start sags exactly like one that much softer). **Add**: calibrated defaults per fabric | 2 |
| Internal damping, density, friction, thickness | Motion and contact feel | **Built**: damping, areal density, friction, thickness per material | 2 |
| Shrinkage weft / warp, keyframable (2025.2) | Shrink or grow fabric, often animated | **Built** per garment: `shrink_weft` / `shrink_warp`, applied while sewing on ZOZO (a belt cinches a tunic). **Add**: per panel and keyframed over the shot | 2 |
| Pressure (inflation) | Puffer jackets, pillows | **Built** on ZOZO: `Garment.pressure` in pascals pushes every face away from the garment's middle; a 30 cm pillow at 30 Pa plumps up with its fabric unstretched and seams shut (`tests/cloth/test_pressure.py`). **Add**: per-baffle pressure for quilted jackets | 2 |
| Physical Property Creator / measured fabrics | Fit parameters to fabric test data | **Better**: fit material parameters from standard drape and stretch tests with Warp autodiff (the `optimize_params` plan) | 3 |
| Fabric-aware strain maps (2026.0) | Show stretch against the fabric's limits | **Add**: strain, stress and fit maps in the viewport | 2 (UI) |
| Wet / wash effects (Denim Wet Wash, 2025.1) | Wet-look fabric | **Better**: wetness as a real coupled property (heavier, stickier, darker) from the fluid solver | 4 |
| Particle distance (mesh resolution) | Sim detail per panel | **Built**: `Garment.resolution`; materials are resolution independent. **Add**: per-panel resolution | 2 |

## 5. Trims, hardware and details

| MD feature | What it does | Orrun FX | Phase |
| --- | --- | --- | --- |
| Buttons, buttonholes | Rigid trims on cloth | **Built**: rigid hardware attached to cloth with real mass, and snaps (`Snap`: two points that join at a set time or when they meet, hold, and let go on cue, which MD's buttons cannot do mid-shot). **Add**: buttons that pass through buttonholes (hole edge as a loop constraint) | 2 |
| Zippers, two-way zippers, custom zipper teeth (2025.0, 2026.0) | Closing garments | **Add**: zipper as a row of tacks that close in order (animatable), with optional teeth geometry | 2 to 3 |
| Topstitch, piping, elastic, shirring / smocking | Decorative and functional stitches | **Add**: topstitch (stiffens internal lines, plus render geometry), elastic (shrinkage on a line), piping (a rod along an edge) | 3 |
| Pleats tool (2025.2) | Knife, box and accordion pleats | **Add**: pleat node (internal lines with fold angles and tacks) | 3 |
| Lacing tool (2026.0) | Laces through eyelets | **Covered**: rods through eyelets use the sliding attachments in the roadmap (straps through buckles, stage 2) | 2 |
| Pattern to trim, register accessories (2025.2, 2026.0) | Turn a piece into a rigid accessory | **Built**: `Hardware`, and modeled pieces from OBJ, USD and glTF/GLB (`shape="mesh"`, checked closed, filled with tetrahedra on ZOZO so a strap can pass through a ring's hole). **Add**: FBX import (export FBX to glTF or USD from Blender meanwhile) | 2 |
| GPU trim simulation (2026.0) | Fast rigid trims | **Better**: hardware is solved together with the cloth on GPU and couples to every other solver | 2 |
| Straps through buckles, latches | (MD has no equivalent) | **Better**: staged plan in the roadmap: pin (built), slide (built: buckle frames, straps threaded through a path, a pulled tail cinches a loop), latches (built: prong through a punched hole, keyframed release; outfit belts hold by their prong), on-camera adjustment | 2+ |

## 6. Avatars and characters

| MD feature | What it does | Orrun FX | Phase |
| --- | --- | --- | --- |
| Avatar import (OBJ, FBX, Alembic, glTF, VRM, MetaHuman DNA) | Bodies to dress | **Covered**: mocap and character input (FBX, USD, Alembic, BVH) in phase 2. **Add**: mesh colliders with SDFs; currently boxes only | 2 |
| Auto rigging, partial rigging, IK, AI pose generator | Pose the avatar | **Blender** for rigging and posing; we read the animated result | – |
| Soft-body avatars (2025.1) | Flesh that the garment presses into | **Add**: soft-body skin layer (VBD tets or a skin offset field) | 3 |
| Avatar measurements and fitting | Resize garments to a body | **Covered**: cloth-fit retargeting is in the roadmap. **Add**: measurement-driven pattern blocks (see 1) | 3 |
| Avatar animation and keyframes, timeline markers | Garments on animated bodies | **Built** in part: animated colliders, plus the app timeline with markers. **Add**: keyframes on cloth properties (pins, shrinkage, pressure) | 2 |

## 7. Simulation

| MD feature | What it does | Orrun FX | Phase |
| --- | --- | --- | --- |
| CPU and GPU simulation, fitting suit, complete mode | Speed versus accuracy modes | **Built**: Warp CPU and RTX paths. **Add**: quality presets (draft, production, hero) that set substeps, iterations and resolution | 2 |
| Self collision, cloth-to-cloth layers | No passing through | **Built**: ZOZO (intersection-free, the default) and VBD self-contact as an option; per-garment contact offset (`Garment.contact_offset`). **Add**: VBD self-contact on by default on GPU | 2 |
| Animation recording and caching | Sim over a shot | **Built**: frame stepping, USD caches (cloth export to add). **Covered**: checkpoints, wedging | 2 |
| Sculpt and steam / press tools (2025.0, 2026.0) | Hand-shape the drape, iron creases | **Add**: viewport cloth brushes (grab, smooth, press), which write rest-angle changes for creases | 3 |
| 3D pen, 3D pencil (2025.1, 2026.0) | Draw lines on the garment | **Add** with viewport tools | 3 |
| Stiff materials (leather, webbing) | (MD struggles; Blender won Tora's strap tests) | **Better**, built: the ZOZO backend holds leather at its real bending stiffness (matches the elastica at 1x to 100x); and straps slide through buckle frames | 2 |
| Collision robustness | MD can let layers pass through under fast motion | **Built**: the ZOZO contact solver (st-tech `ppf-contact-solver`, Apache 2.0, CUDA) is a core cloth backend (`cloth_backend="zozo"`, the default where installed): intersection-free contact for hero garments, layers and stiff straps. VBD stays the fast interactive backend | 2 |

## 8. Output

| MD feature | What it does | Orrun FX | Phase |
| --- | --- | --- | --- |
| Export OBJ, FBX, Alembic, USD / USDZ, glTF | Hand garments to other tools | **Covered**: USD and Alembic caches. **Add**: cloth meshes in the USD cache (next) | 2 |
| Retopology, quad mesh (2025.0, 2026.0) | Clean topology for animation and games | **Add**: quad remesh of the pattern (structured quads per panel, since patterns are flat) | 3 |
| UV editor, pattern-based UVs | Texture layout from the flat patterns | **Better**: UVs come free from the flat pattern (`rest_uv`), with grain direction kept | 2 |
| Textures, graphics, PBR maps, colour switch | Look development | **Covered**: each material names an OpenPBR / MaterialX look. Final look dev is in **Blender** | – |
| Thickness for render | Fabric thickness in rendered geometry | **Add**: thickness extrusion on export | 2 |
| Rendering, schematic render, toon shader | Images | **Blender** | – |

---

## 9. Describe an outfit (beyond MD)

MD has no way to turn words or a picture into a garment. We add one, approved by Tora in December 2026.

| Feature | What it does | Orrun FX | Phase |
| --- | --- | --- | --- |
| Text to outfit | "Kestrel's worn leather jacket with a high collar" becomes flat sewing patterns, seams and a fabric choice | **Built** (first milestone): `dress` / `plan_outfit` turn a sentence into an outfit spec and the spec into measurement-driven sewing patterns (in the spirit of GarmentCode), sewn in layers onto a box mannequin, checked by the outfit gate. Reports what it could not use. Trousers, hoods and stand collars are in; `plan_outfit` returns the spec's JSON Schema (rise, sleeve fit, collar, hood among its fields), the parametric-spec approach that leads the 2026 text-and-image-to-pattern results (a vision-language model fills a spec, a program drafts the patterns). **Add**: jackets with open fronts, hood on a cape | 2 |
| Image to outfit | A concept painting or photo becomes patterns | **Built** through agents: an agent that can see (Claude) writes the outfit spec from the picture. **Add**: image-to-pattern models such as ChatGarment (Apache 2.0 code; model weights' licence to check) and AIpparel (licence to check), run locally on the 4090 | 2 |
| Edit by conversation | "Make the sleeves longer, add a hood" | **Built**: `plan_outfit` returns the spec, the agent edits it (hood, collar, rise, sleeve fit, lengths) and calls `dress` again, which replaces the outfit with a clean re-sew | 2 |
| Accessories and tools | Belts, buckles, holsters, pouches, a spell focus | **Built** in part: belts with buckles, and pouches, sheaths (knife, tool) and canteens hung from the belt with real masses. **Add**: more items and imported models. The description also names accessories; each comes from the hardware library or an imported model and is placed with the strap, hardware and attachment system (`attach`), with real masses from the material library | 2 |
| Outfit presets per character | Save a character's whole outfit | **Add**: outfit files (patterns, fabrics, accessories, attachments) that load onto any body | 2 |

## Top gaps to build next (in order)

1. Per-panel materials in ZOZO, and outfit belts threaded through their buckle frames (straps already slide through buckles on ZOZO).
2. Mesh colliders and animated characters (FBX / USD / Alembic), plus mesh hardware import.
3. Anisotropic fabric (weft, warp, shear, bias) with grain direction, plus buckling for fine wrinkles.
4. Curved outlines, internal lines (folds, darts, pleats), seam types and welding.
5. Garment layers, tacks, freeze and stiffen, plus keyframable cloth properties (shrinkage, pressure, pins).
6. Cloth in the USD cache and viewport, strain and stress maps, and the 2D pattern window (UI thread).
7. Quality presets (draft, production, hero) and self-collision on by default on GPU.
8. Describe an outfit, next steps: jackets with open fronts, a hood on a cape, stronger stitches for stiff cloth, and a local vision model that fills the spec from a picture (built: text and agent-written specs to sewn outfits with trousers, hoods and stand collars).

## Sources

- [ZOZO contact solver (st-tech/ppf-contact-solver, Apache 2.0)](https://github.com/st-tech/ppf-contact-solver)
- [GarmentCode (MIT)](https://github.com/maria-korosteleva/GarmentCode), [ChatGarment (Apache 2.0, CVPR 2025)](https://github.com/biansy000/ChatGarment), [AIpparel](https://georgenakayama.github.io/AIpparel/)

- [MD 2026.0 new feature list](https://support.marvelousdesigner.com/hc/en-us/articles/55837641308313-Marvelous-Designer-2026-0-New-Feature-List)
- [MD 2025.0 and 2025.1 new feature list](https://support.marvelousdesigner.com/hc/en-us/articles/47358120307353-Marvelous-Designer-2025-0-2025-1-New-Feature-List)
- [MD 2025.2 coverage (Digital Production)](https://digitalproduction.com/2025/11/18/marvelous-designer-2025-2-metahumans-pleats-keyframes/)
- [MD 2024 new feature lists](https://support.marvelousdesigner.com/hc/en-us/articles/47358170563481-Marvelous-Designer-2024-0-2024-1-2024-2-New-Feature-Lists)
- [MD user guide 2024](https://support.marvelousdesigner.com/hc/en-us/articles/47358161151129-Marvelous-Designer-User-Guide-2024)
- MD help centre, fabric physical properties: [stretch weft / warp and shear](https://support.marvelousdesigner.com/hc/en-us/articles/47358420149017-FABRIC-PHYSICAL-PROPERTIES-Adjust-Stretch-Weft-Warp-Shear), [bending weft / warp](https://support.marvelousdesigner.com/hc/en-us/articles/47358432358809-FABRIC-PHYSICAL-PROPERTIES-Adjust-Bending-Weft-Warp), [buckling ratio](https://support.marvelousdesigner.com/hc/en-us/articles/47358420908313-FABRIC-PHYSICAL-PROPERTIES-Adjust-Buckling-Ratio)

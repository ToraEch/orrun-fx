# Anatomy core (roadmap phase 2)

**Update, 12 December 2026: the field is the body.** Tora approved the change on 11 December. Bones, organs, muscles and fat now make one signed distance field, and its outer surface is the skin. Splats ride on that surface through the simulated skin sheet, and no polygon mesh is needed. See [The field body](#the-field-body) below. The sections after it describe the phase 2 work it builds on.

**Update, 12 December 2026: a full human.** Every Z-Anatomy bone, muscle and organ (except the non-commercial kidney and inner ear) now sits on Meta MHR's skeleton and is fitted to MHR's body shape. See [The full human body](#the-full-human-body-z-anatomy-on-mhr).

## The field body

Code: `src/splatchar/body.py`, `src/splatchar/fit.py`, organs in `anatomy.py`.

- **Layers.** Inside: bone capsules, organs and muscles, each with its own blend (`PosedBody.inner_sdf`). Outside: every row grown by its fat thickness and all blended with one wide skin blend of 2 cm, so fat fills the hollows between muscles (`PosedBody.sdf`). A round cone grown by t is again a round cone, so `PosedBody.primitives()` hands the GPU the outer rows already grown, plus per-row `fat`, `density` and `softness` for the fat and skin simulation.
- **Organs** are chains of round cones on a joint. They carry density and softness so the simulation can make a belly jiggle more than a chest. The stand-in has a body wall (pleura, intercostals and peritoneum, which fill between the ribs), lungs, heart, liver and stomach. Organs and ribs have zero fat: they lie inside the body wall and never shape the skin themselves.
- **Queries.** Signed distance and gradient for inner and outer surfaces, `project` onto the skin, `fat_depth`, `sample` (even points with normals, for seeding surfels), and `mesh`, a closed, outward-facing surface-nets mesh for previews and export. Grid evaluation uses a coarse pass to find the narrow band, and drops rows that cannot change a point's value. It matches the full GPU definition to 1e-6 m.
- **Shape fitting** (`fit_body`) sizes muscles (0.5x to 2x) and fat (1 to 80 mm) so the skin matches a target surface: an MHR mesh, a scan, or another body. The residuals ask the field to read 0 on the target surface and plus or minus 5 mm at 5 mm outside and inside, which also penalises bulges the target lacks.
  - It runs in two passes, because a surface alone cannot tell a bigger muscle from more fat over it. Pass one fits muscle sizes with even fat per part: a muscle has a belly shape, and even fat does not. Pass two keeps the muscles and lets fat vary in space, with a smoothness prior over rows within 5 cm.
  - The idea of fitting inner tissue to an outer shape follows HIT (CVPR 2024). It is written from scratch, because HIT's code and data are research-only.
- **Results.** On a synthetic target (biceps 1.3x, middle deltoid 0.8x, 13 mm fat over the triceps), the fit recovers all three (1.30, 0.81, 12.9 mm), and surface error drops from 1.4 mm to 0.05 mm. Fitted to the old polygon stand-in (a cylinder chest and a tube arm, not anatomical), the error drops from 10.6 mm to 6.0 mm. Several muscles hit their 0.5x or 2x limits there: the fitter is telling us the target is not a plausible body, which is the intended behaviour.

| Field body: inside and skin, at rest and with elbow and shoulder flexed | Fitting: before, target (polygon stand-in), after |
| --- | --- |
| ![Field body](field_body.png) | ![Fit](fit.png) |

**Commands:** `body_report`, `export_body_surface` (OBJ), `fit_body_shape` (target is an OBJ mesh or a package), `add_organ` and `render_body`.

## The full human body (Z-Anatomy on MHR)

Code: `src/splatchar/full_body.py`; data `src/splatchar/data/zanatomy_mhr.json` (CC BY-SA 4.0) and `src/splatchar/data/mhr_neutral.json` (Apache-2.0); build scripts in `tools/zanatomy/`.

`zanatomy_body()` returns a whole human: Meta MHR's 127-joint skeleton and neutral body (LOD 4) as the skeleton and target shape, with every Z-Anatomy bone, muscle and organ inside it.

- **Contents.** 451 bone chains (each bone, rib and cartilage as round cones), 710 active muscles and muscle strands (left and right), 199 pieces of passive muscle tissue that move no joint (most face and hand muscles that sit on one bone), and 50 organ pieces: brain, eyes, heart, lungs, liver, stomach, intestines, spleen, bladder and more. About 11,000 field rows in all.
- **Left out:** the kidney and the inner ear (non-commercial licences), the suprarenal glands and renal pelvis with them, the genitalia, and hair.
- **How it was made** (`tools/zanatomy/`). Blender's Python module reads Z-Anatomy's `Startup.blend`. Each mesh is retargeted onto MHR: landmarks from joint capsules and bone ends set a frame per body segment, with the head fitted as one rigid piece. A skin-driven correction then pulls anatomy in wherever Z-Anatomy's body is fuller than MHR's. Each muscle becomes one or more strands of round cones from its attachment meshes, with a radius profile from its cross-sections. Wide muscles split into strands, and long finger and toe tendons are routed over each joint they cross. Strands are kept under MHR's skin, and the right side is a mirror of the left.
- **Shape fit.** Fitting muscles and fat to MHR's neutral surface takes the error from 11.7 mm to 2.4 mm RMS, about 3 minutes on a CPU. The fitter now works only on the field rows near the surface, and folds the deep ones into one fixed row. The full body uses a skin blend of 8 mm rather than 2 cm: with thousands of overlapping parts, a wide blend inflates the whole body by about a centimetre.
- **Validator.** The rules were built for hand-made characters and are strict for a 700-muscle body. On the full body they now report about 290 errors, down from about 1,050 on the first build. What is left is mostly approximation: strands of neighbouring muscles overlapping (about 75), bellies brushing bone (about 130), and torso and hand strands whose ends sit 3 to 9 cm from the bone surface (30, such as the serratus anterior and the rectus abdominis). Hand and calf strands still poke through the skin in 40 places, mostly by 4 to 15 mm, with a few up to 5 cm. The check takes about two minutes. These are the next things to clean up.
- **Background detail.** `zanatomy_body(detail="background")` (or `--detail background`) is the cheaper body for background characters. It has about 5,000 field rows instead of 11,000. Each muscle gets as few round cones as keep its rest shape within 3 mm. Bone and passive-muscle chains are simplified to 3 mm, and buried organs to 6 mm. Muscles, joints and owners are unchanged, so posing, fat and the simulation contract work the same. The skin stays within 0.9 mm of the full body on average at rest, and within 1.0 to 1.3 mm in strong poses (95th percentile 2.6 to 4 mm). Dropping buried parts doesn't help: nearly every part comes within the skin blend's reach in some pose.
- **Commands:** `create_anatomy_character --kind full_body` (add `--fit true` to fit muscles and fat to MHR's shape first, and `--check false` to skip the two-minute validator).

| Full body after the shape fit: inside (bones white, muscles red, organs pink), field skin, MHR target; front, side and back |
| --- |
| ![Full body](full_body.png) |

The skin is recognisably MHR's body but still lumpy: thin strands show through at the chest and armpits, the head is rough, and the per-row fat fit leaves bumps on the belly and buttocks between the sampled points. Next: a stronger fat smoothness prior, fitting with more target points, and merging thin strands near the skin.

Status, 11 December 2026: distance-field muscles, the anatomy validator, MCP commands and a CPU preview renderer (`preview.py`) are in. Tested on a stand-in chest and left arm until the MHR body lands. The validator gate is met. The bulge gate is met for the muscles, and only partly for the skin, because the skin is still a stand-in (see Gate below).

## Muscles as distance-field clay

Code: `src/splatchar/muscles.py` (numpy reference).

- **Path.** A muscle runs from its origin, through optional via points, to its insertion. Each point is fixed in a joint's bind frame, so the path follows the skeleton. Via points let a biceps ride over the brachialis and a deltoid wrap the humeral head. Without them, straight lines cut through bone, and the validator says so.
- **Shape.** The path is cut into 10 round cones (tapered capsules), with radii from the stored profile. Round cones have an exact signed distance (Inigo Quilez's formula).
- **Constant volume.** When the path shortens, the belly gets thicker. The scale is solved exactly (a quadratic) so the drawn volume always equals `restVolume`. Tendons (`tendonFraction`) keep their radius, so all the bulge goes into the belly.
- **Activation.** Activation, from 0 to 1, pulls volume from the ends into the belly. A flexed muscle rounds out even when it does not shorten.
- **One field.** Bones (capsules from each joint to its children, plus extra segments such as the scapula blade) and muscle segments are rows. They are folded together in row order with a polynomial smooth minimum. Each muscle's first row blends with what came before by its `blendRadius`; its other rows use a hard union. `PosedField.primitives()` returns the rows as flat arrays (`a`, `b`, `ra`, `rb`, `k`, `owner`), so the phase 3 Warp kernel evaluates exactly the same field.
- **Skin stand-in.** `deform_skin` applies linear blend skinning, then moves each skin point by the change in its distance to the field. The move is full where muscle lies just under the fat layer and fades out 2 cm deeper. The skin is never allowed closer to muscle than half the fat layer. The rest pose is unchanged by construction. Phase 3 replaces this with simulated fat and sliding skin.

## The validator

Code: `src/splatchar/anatomy_rules.py`. `validate` runs these rules on every package, and `check_anatomy` runs them alone.

Every rule measures geometry instead of trusting labels. A muscle's action comes from its moment arm: how its path length changes as a joint turns.

| Rule | Severity | Catches |
| --- | --- | --- |
| `dof_unactuated` | error | A degree of freedom with no muscle turning it one way, at rest or mid-range |
| `dof_weak` | warning | The same, only near the ends of the range |
| `muscle_crosses_nothing` | error | A muscle whose ends do not move relative to each other |
| `muscle_unanchored` | error | An attachment more than 3 cm beyond the surface of its joint's bone |
| `muscle_through_bone` | error | A belly running inside bone at rest |
| `muscle_wraps_bone` | warning | The same at a joint limit (needs a via point or, later, a wrap surface) |
| `muscle_overlap` | error | One belly running inside another |
| `muscle_outside_skin` | error | A muscle poking through the skin |
| `muscle_shallow` | warning | No room left for the fat layer |
| `muscle_overstretch` | error | A belly that would need to shrink below 0.45x or stretch past 1.8x its rest length at a joint limit |
| `muscle_volume` | error | Stored rest volume disagrees with the drawn shape |
| `skin_inside_out` | error | Body faces pointing inward |
| `muscle_asymmetric`, `muscle_unpaired` | warning | Left and right sides disagree |
| `joint_limit_beyond_human` | error, human only | A limit more than 15 degrees past normal human range of motion |
| `muscle_action_mismatch` | error, human only | A known muscle drives a joint the wrong way, checked against the atlas |
| `muscle_unknown` | warning, human only | A muscle not in the atlas |
| `segment_proportion` | warning, or error past 0.5x to 2x, human only | Upper arm, forearm, thigh or shank far from human proportions for the height |

**Humans and aliens.** `splatchar:bodyPlan` is `human` or `creature`. Every body gets the structural rules. Humans also get range of motion (AAOS normal values), proportions (Drillis and Contini segment ratios) and the muscle atlas. An alien is "plausibly built" when everything that moves has muscle to move it and bone to anchor it. `limbed_creature(2)` is a four-armed creature built from copies of the stand-in arm with their girdles. It passes. Remove one arm's muscles and the validator names that arm's joints. Move a second pair of arms down the chest without lengthening the sternum, and the chest muscles are reported unanchored.

**Tested broken bodies**, each rejected (tests/test_anatomy.py): triceps removed, biceps behind the elbow, a 220 degree elbow, a muscle four times too thick, an attachment floating 12 cm off the bone, a forearm 2.6 times too long, a muscle spanning no joint, a muscle skewering the humerus, a tendon too long for the elbow to bend, an alien arm with no muscles, and inside-out skin.

## Data sources and licences

- **Attachments and actions** (`src/splatchar/data/muscle_atlas.json`) are standard anatomical facts written out by us, not copied geometry. Names follow Terminologia Anatomica 2, as listed in Z-Anatomy's `TA2.csv`.
- **Z-Anatomy** ([models repository](https://github.com/Z-Anatomy/Models-of-human-anatomy)) is CC BY-SA 4.0 and is based on BodyParts3D (CC BY-SA 2.1 Japan). Only two models in it are non-commercial: the inner ear (CC BY-NC-SA 4.0) and the kidney (CC BY-NC 4.0). We exclude both. CC BY-SA 4.0 material may be adapted into GPLv3 work (Creative Commons lists GPLv3 as a compatible licence). The derived data lives in its own file, `src/splatchar/data/zanatomy_mhr.json`, which carries its CC BY-SA 4.0 licence and attribution: "Derived from Z-Anatomy, CC BY-SA 4.0, itself based on BodyParts3D, (c) The Database Center for Life Science, CC BY-SA 2.1 JP. Changes: retargeted to MHR's skeleton and reduced to round-cone chains." Anyone who changes that file must share it under the same licence.
- **Meta MHR** ([repository](https://github.com/facebookresearch/MHR)) is Apache-2.0. `src/splatchar/data/mhr_neutral.json` holds its neutral body at LOD 4 (points, faces, skin weights) and its skeleton, with the Apache-2.0 notice.
- **Range of motion** follows AAOS normal values (Greene and Heckman 1994). **Proportions** follow Drillis and Contini (1966). Both are rounded published numbers.
- SKEL, SMPL and the other research-licence models are not used.

## Gate

Roadmap gate: elbow and shoulder bulge read as believable, and the validator rejects deliberately broken bodies.

- **Validator:** met. Each broken body above is rejected, and the stand-in human and the four-armed creature pass without errors.
- **Muscle bulge:** met in the numbers. At 130 degrees of elbow flexion with full activation, the biceps belly shortens to 0.72x and thickens 1.37x, the brachialis thickens 1.47x, and the stretched triceps thins to 0.86x. Abducting the shoulder 45 degrees thickens the middle deltoid 1.36x. Volume holds to 1e-6.
- **Skin:** partly met. The skin over the biceps and deltoid rises by up to about 1 cm. But the stand-in skin is coarse (24 sides), and plain blend skinning creases the elbow and collapses the armpit, as the images show. That is the job of phase 3 (sliding skin) and of the real MHR body. Judging "believable" for real needs both, plus a person looking at it.

| Elbow: rest, 90 degrees, 130 degrees with active biceps | Shoulder: rest, abduction, flexion |
| --- | --- |
| ![Elbow](elbow.png) | ![Shoulder](shoulder.png) |

Left half of each row: bones and muscles. Right half: skin, tinted red where muscles push it out and blue where it sinks.

## Commands (CLI and MCP)

`create_anatomy_character`, `check_anatomy`, `joint_ranges`, `muscle_report`, `moment_arms`, `add_muscle`, `set_muscle`, `remove_muscle`, `set_joint_limits` and `render_anatomy`. Edits publish a new package version and return the anatomy issues, so an agent can change something, read the errors and fix them the way a person would.

```sh
splatchar create-anatomy-character --out-dir out
splatchar moment-arms --path out/AnatomyArm/anatomy_arm_v001/anatomy_arm.usda --joint lowerarm01.L --dof flexion
splatchar render-anatomy --path out/AnatomyArm/anatomy_arm_v001/anatomy_arm.usda --out-png arm.png \
  --poses '[{}, {"angles": {"lowerarm01.L": {"flexion": 120}}, "activations": {"biceps_brachii.L": 1}}]'
```

## Known limits

- Paths are polylines through via points. There are no wrap surfaces yet, so muscles cut bone at some extreme poses; the validator warns about each one.
- Convergent muscles (pectoralis, latissimus) are single tapered tubes, not fans.
- The skin response is a geometric stand-in for phase 3.
- The stand-in arm has no hand, so its wrist is rigid. The full body has hands and feet.
- Full body: the CPU mesher needs about 4 minutes at 1 cm voxels, because about 11,000 rows overlap near the skin. The GPU path (Warp) is the fast one.

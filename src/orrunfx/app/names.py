# SPDX-License-Identifier: GPL-3.0-or-later
"""One list of the words the app shows for a feature, so the Lens, shelf, ring and tooltips never disagree
(design system doc, "Shared data"). Keys: "command.x", "tip.x", "word.x"."""

from __future__ import annotations

RIG = {  # posing a character on the body (rig_controls, rig_lens, the shelf's Rig tab)
    "tool": "Pose",
    "tool_tip": "Pose the selected character: drag a joint or a hand or foot; it never bends past what the body allows",
    "key": "Key pose",
    "key_tip": "Key the character's pose at this frame (replaces a key already there)",
    "reset": "Rest pose",
    "reset_tip": "Put the character back in its rest pose at this frame",
    "mirror": "Mirror",
    "mirror_tip": "Copy the left side's pose to the right side, mirrored",
    "flip": "Flip",
    "flip_tip": "Swap the left and right sides of the pose (a lean or twist turns the other way)",
    "blend": "Blend",
    "blend_tip": "How far Apply moves from this frame's pose toward the library pose",
    "room": "room",
    "onion": "Onion skins",
    "onion_tip": "Show the poses of the keys before (cyan) and after (magenta) this frame: faint bones, and the "
                 "posed skin when Live flesh is on",
    "onion_count": "Keys each side",
    "onion_count_tip": "How many keys before and after this frame the onion skins show",
    "muscles": "Muscles",
    "muscle_pick_tip": "A muscle of the joint picked last (or of the whole body): key its activation by hand",
    "muscle_value": "Activation",
    "muscle_value_tip": "How hard the muscle works at this frame: 0 relaxed, 100 % fully on (a clench)",
    "muscle_key": "Key muscle",
    "muscle_key_tip": "Key this muscle's activation at this frame (a row in the Dope Sheet, a curve in Curves)",
    "from_motion": "Effort from motion",
    "from_motion_tip": "Work every muscle's effort out of the motion (gravity, speed, held weight); keyed muscles "
                       "hold their values and the others make up the difference",
    "playblast": "Playblast",
    "playblast_tip": "Play the shot frame by frame with the posed skin (no sim) and save it as numbered pictures",
    "flesh": "Live flesh",
    "flesh_tip": "Show the body's muscles, fat and skin following the pose while you drag (no cook needed)",
    "flesh_wait": "Live flesh is getting ready…",
    "library": "Pose library",
    "save_pose": "Save pose",
    "save_pose_tip": "Save this frame's pose in the body's pose library under the name typed",
    "apply_pose": "Apply",
    "apply_pose_tip": "Key the chosen library pose at this frame, blended by the slider (inside the body's limits)",
    "from_body": "from",
    "delete_pose": "Remove",
    "delete_pose_tip": "Remove the chosen pose from the library",
    "pose_name": "Pose name",
    "no_poses": "No saved poses yet",
    "motion": "Motion capture",
    "motion_pick": "Import motion…",
    "motion_pick_tip": "Read a motion file (BVH motion capture, or a USD file's skeletal animation) and show how its "
                       "limbs map onto this body (any body plan: a human walk can drive four or six legs)",
    "motion_none": "No motion read yet",
    "motion_follows": "follows",
    "motion_nothing": "Nothing",
    "motion_phase_tip": "How far behind its source limb this one steps, as a share of a step cycle (a dog's front "
                        "legs: 25%)",
    "motion_auto": "Auto",
    "motion_auto_tip": "Put the mapping back to the automatic one (legs to legs, arms to arms, by side)",
    "motion_every": "Key every",
    "motion_every_tip": "One key every this many frames (1: every frame, the closest to the capture)",
    "motion_follow": "Follow-through",
    "motion_follow_short": "Follow",
    "motion_follow_tip": "Tails, and limbs set to Follow-through (such as wings), swing after the body: they lag when "
                         "it starts, turns or stops, and settle (0%: they ride along stiffly; 100%: loose and heavy). "
                         "Poses stay inside the limits",
    "motion_tails": "Swings after the body",
    "motion_skeleton": "Skeleton",
    "motion_skeleton_tip": "The file's animated skeleton to read (a USD file can hold several)",
    "motion_import": "Import",
    "motion_import_tip": "Key the motion onto this body from the playhead: feet stay planted and every pose stays "
                         "inside the body's limits (one undo step; keys already there are replaced)",
}

GROOM = {  # the Groom verb: the shelf's Groom tab (brushes), the Groom tool's notices
    "tab": "Groom",
    "verb_tip": "Groom hair and fur: pick a brush on the shelf and drag on the skin. Shift smooths, Ctrl inverts",
    "comb": "Comb",
    "comb_tip": "Fibres near the stroke point along it",
    "part": "Part",
    "part_tip": "Fibres point away from the stroke: a parting",
    "length": "Length",
    "length_tip": "Longer fibres under the brush (Ctrl: shorter)",
    "density": "Density",
    "density_tip": "Thin fibres out under the brush",
    "puff": "Puff",
    "puff_tip": "Lift fibres off the skin for volume",
    "clump": "Clump",
    "clump_tip": "Gather fibres into locks (Ctrl: loosen them)",
    "smooth": "Smooth",
    "smooth_tip": "Even out the shapes of neighbouring fibres (or hold Shift with any brush)",
    "tool_tip": "Drag on the skin to groom with the {brush} brush. Shift smooths, Ctrl inverts, F radius, "
                "Shift+F strength. Each stroke is one undo step",
    "no_groom": "Nothing to groom: add a Groom Fibres node first (Add > Hair and fur)",
}

EXPORT = {  # File > Export (app/export.py)
    "menu": "Export",
    "cache": "Cache (USD)…",
    "cache_tip": "The baked frames as one USD file for Blender, Houdini or Orrun Render: rigid bodies, fluid, "
                 "characters' skin and cloth, animated",
    "cache_hero": "Cache for Close-ups (USD)…",
    "cache_hero_tip": "The baked frames with each garment's thick shell (hems, seam ridges, pattern UVs) and fabric "
                      "surfels, for close-up renders (bigger files)",
    "gas": "Smoke and Fire (VDB)…",
    "gas_tip": "The smoke and fire at the last cooked frame as one OpenVDB file (density, temperature, flame, "
               "velocity) for Blender, Houdini or any renderer",
    "gas_seq": "Smoke and Fire Sequence (VDB)…",
    "gas_seq_tip": "The baked smoke and fire over the play range, one OpenVDB file per frame plus pyro.json, in a "
                   "folder for Blender (orrunfx-blender), Houdini or any renderer. Written by the bake, so the "
                   "scene here is not stepped",
    "hair": "Hair (USD)…",
    "hair_tip": "The selected hair node's fibres as USD curves for Orrun Render; a simulated groom writes the play range",
    "textured": "Textured Mesh (glTF, USD, MaterialX)…",
    "textured_tip": "The displayed field as clean quads with UVs and its surface textures baked to maps (colour, "
                    "roughness/metal, normal, emission, opacity, coat, height): one glTF, a USD file and an OpenPBR "
                    "MaterialX file side by side, for Blender, Unreal, Unity or any renderer",
    "greyed": "Greyed out",
    "need_bake": "bake first",
    "need_gas": "no smoke or fire in the scene",
    "need_hair": "select a hair node",
    "need_field": "show a field node first",
    "wait_bake": "a bake is running",
}

NAMES = {
    "command.pose": RIG["tool"],
    "command.key_pose": RIG["key"],
    "command.rest_pose": RIG["reset"],
    "command.mirror_pose": RIG["mirror"],
    "word.room": RIG["room"],
    **{f"command.groom_{b}": GROOM[b] for b in ("comb", "part", "length", "density", "puff", "clump", "smooth")},
    "command.export": EXPORT["menu"],
}

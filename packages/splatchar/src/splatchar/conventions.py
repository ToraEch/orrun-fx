# SPDX-License-Identifier: GPL-3.0-or-later
"""Units, axes and names every character package follows.

These match InsideOut's USD character package so either project can open the
other's files: metres, Z up, the character faces -Y, the character's left is +X,
A-pose rest. See docs/format/character-package.md for the full spec.
"""

from __future__ import annotations

FORMAT = "splatchar.package/1"
FORMAT_VERSION = "0.2"
READABLE_FORMAT_VERSIONS = ("0.1", "0.2")

METERS_PER_UNIT = 1.0
UP_AXIS = "Z"
FRONT = (0.0, -1.0, 0.0)  # the character looks down -Y
LEFT = (1.0, 0.0, 0.0)  # the character's left hand is on +X
REST_POSE = "A-pose"  # Anny's rest pose: arms down about 45 degrees, feet on Z = 0
TIME_CODES_PER_SECOND = 24.0

# Layers of a package, weakest first. The root layer sublayers them strongest first.
LAYERS = ("geo", "rig", "anatomy", "splats", "looks")
BINARY_LAYERS = {"splats": "usdc"}  # v0.2: written as binary crate files
REQUIRED_LAYERS = ("geo", "rig")

# Prim layout under the root /<Name> (a SkelRoot)
GEO = "Geo"
BODY = "Body"
PROXY_SUFFIX = "_Proxy"
SKEL = "Skel"
ANATOMY = "Anatomy"
MUSCLES = "Muscles"
JOINTS = "Joints"  # degrees of freedom and limits, one Scope per joint
ORGANS = "Organs"  # soft volumes under the muscles, one Scope each
FAT = "Fat"  # the field body's fat layer: default, per-owner thickness, skin blend
SPLATS = "Splats"
SKIN_SPLATS = "Skin"  # 2D Gaussian surfels lying in the skin (ParticleField + surflet kernel)
FUZZ_SPLATS = "Fuzz"  # full 3D Gaussians for vellus hair, fuzz, eyelashes (ParticleField3DGaussianSplat)
KERNEL_SURFEL = "surfel"
KERNEL_GAUSSIAN = "gaussian"
LOOKS = "Looks"

# Namespaces. InsideOut's attributes keep their names where we share a meaning,
# so its tools and Orrun FX read them unchanged; our additions use splatchar:.
NS = "splatchar"
IO = "insideout"

MAX_INFLUENCES = 8  # skin weights per vertex, same cap as InsideOut

# Splat binding primvars on the ParticleField3DGaussianSplat prim
BIND_TRIANGLE = "primvars:splatchar:bind:triangle"  # int3, body point indices
BIND_BARY = "primvars:splatchar:bind:barycentric"  # float3, sums to 1
BIND_OFFSET = "primvars:splatchar:bind:offset"  # float, metres along the rest normal
BIND_ORIENT = "primvars:splatchar:bind:localOrientation"  # quatf, in the triangle frame
BIND_SCALE = "primvars:splatchar:bind:localScale"  # float3, metres, in the triangle frame
# v0.2: how a splat prim is bound. "triangle" (v0.1, default when absent) or "sheet" (field-riding)
BIND_MODE = "splatchar:bind:mode"
BIND_MODE_TRIANGLE = "triangle"
BIND_MODE_SHEET = "sheet"
BIND_PARTICLES = "primvars:splatchar:bind:particles"  # int[], elementSize K, skin sheet particle ids
BIND_WEIGHTS = "primvars:splatchar:bind:weights"  # float[], elementSize K, sum to 1
BIND_REST_DELTA = "primvars:splatchar:bind:restDelta"  # float3, rest position minus weighted rest centroid
BIND_REST_ORIENT = "primvars:splatchar:bind:restOrientation"  # quatf, world rest frame, z = rest normal
SKIN_SHEET = "SkinSheet"  # /<Name>/Geo/SkinSheet: Points prim, the skin particles (v0.2)
SHEET_EDGES = "primvars:splatchar:sheet:edges"  # int2[], constant: neighbour pairs
SHEET_FAT_DEPTH = "primvars:splatchar:sheet:fatDepth"  # float, vertex: rest depth in the field, metres
SHEET_PINNED = "primvars:splatchar:sheet:pinned"  # bool, vertex
ALBEDO = "primvars:splatchar:albedo"  # color3f, linear ACEScg
ROUGHNESS = "primvars:splatchar:roughness"  # float, 0..1
SPECULAR = "primvars:splatchar:specular"  # float, 0..1 (F0 scale, 0.5 = 4% skin default)
NORMAL = "primvars:splatchar:normal"  # float3, unit, in the triangle frame
MELANIN = "primvars:splatchar:melanin"  # float, InsideOut's layered skin model
HEMOGLOBIN = "primvars:splatchar:hemoglobin"  # float

# Body model the package was built from. The file is always metres, Z up, -Y front,
# A-pose; a model with other units or axes (MHR is centimetres, Y up) is converted on load.
BODY_MODEL = "splatchar:bodyModel"
BODY_MODELS = ("mhr", "anny", "stub", "custom")
BODY_PLAN = "splatchar:bodyPlan"  # human (checked against population data) or creature
MUSCLE_SEGMENTS = "splatchar:muscleSegments"  # round cones per muscle in the field body
MUSCLE_TOLERANCE = "splatchar:muscleTolerance"  # metres; > 0: fewest cones per muscle within it (LOD)

FAT_THICKNESS = "primvars:splatchar:fatThickness"  # float per body point, metres

"""Render an Orrun Render Scene in Blender Cycles, through the ``bpy`` module (``pip install bpy``).

The scene is rebuilt one to one: the same triangles, Lambertian albedo, two-sided emission (an Emission
shader with strength 1 gives the same radiance as our ``emission``), constant world colour, pinhole
camera with the same horizontal field of view, box pixel filter one pixel wide, no clamping, no
denoising, no adaptive sampling and the same "Max Bounces".

2D surfels become one disc mesh each, cut at 3 sigma like ours. The disc's UVs hold the local
coordinates in units of sigma, and its shader mixes a Transparent BSDF with a Diffuse BSDF by
``opacity * exp(-0.5 * (u^2 + v^2))``: in expectation that is exactly our stochastic surfel.
Round 3D Gaussians have no Cycles equivalent, so scenes that hold them are refused.

Subsurface (R3) uses Cycles' "Subsurface Scattering" node with the Random Walk method: Color = albedo,
Scale 1, Radius = ``subsurface_radius``, the same IOR and roughness, anisotropy 0, mixed with the
Diffuse BSDF by the ``subsurface`` weight. On surfel discs Cycles' walk stops at every disc face
whatever its alpha (it does not run the shader inside the walk), which is one way it differs from ours.
"""

from __future__ import annotations

import math
import os
import tempfile
import time
from dataclasses import dataclass

import numpy as np

from .. import spectral as sp
from ..scene import CUTOFF_SIGMA, Scene

DISC_SEGMENTS = 32


@dataclass
class CyclesResult:
    image: np.ndarray  # (h, w, 3) float32, row 0 at the top
    seconds: float  # render time only (scene build excluded)
    samples: int
    device: str


def _bpy():
    try:
        import bpy  # noqa: PLC0415
    except ImportError as e:  # pragma: no cover - depends on the machine
        raise RuntimeError("Cycles benchmarks need Blender's Python module: pip install bpy") from e
    return bpy


def _set_device(bpy, scene, device: str) -> str:
    if device.upper() == "CPU":
        scene.cycles.device = "CPU"
        return "CPU"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
        try:
            prefs.compute_device_type = kind
        except TypeError:
            continue
        prefs.get_devices()
        devs = [d for d in prefs.devices if d.type == kind]
        if devs:
            for d in prefs.devices:
                d.use = d.type == kind
            scene.cycles.device = "GPU"
            return kind
    scene.cycles.device = "CPU"
    return "CPU"


def _subsurface(nt, diff, weight: float, radius, ior: float, rough: float, albedo):
    """Mix a Random Walk subsurface node into ``diff``; returns the shader output to use."""
    if weight <= 0.0:
        return diff.outputs[0]
    sss = nt.nodes.new("ShaderNodeSubsurfaceScattering")
    sss.falloff = "RANDOM_WALK"
    sss.inputs["Color"].default_value = (*albedo, 1.0)
    sss.inputs["Scale"].default_value = 1.0
    sss.inputs["Radius"].default_value = tuple(radius)
    sss.inputs["IOR"].default_value = ior
    sss.inputs["Roughness"].default_value = rough
    if "Anisotropy" in sss.inputs:
        sss.inputs["Anisotropy"].default_value = 0.0
    if weight >= 1.0:
        return sss.outputs[0]
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.inputs["Fac"].default_value = weight
    nt.links.new(diff.outputs[0], mix.inputs[1])
    nt.links.new(sss.outputs[0], mix.inputs[2])
    return mix.outputs[0]


def _material(bpy, name: str, m):
    albedo, emission = m.albedo, tuple(sp.emission_rgb(m))
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    diff = nt.nodes.new("ShaderNodeBsdfDiffuse")
    diff.inputs["Color"].default_value = (*albedo, 1.0)
    diff.inputs["Roughness"].default_value = 0.0
    surf = _subsurface(nt, diff, m.subsurface, m.subsurface_radius, m.subsurface_ior, m.subsurface_roughness,
                       albedo)
    if max(emission) > 0:
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Color"].default_value = (*emission, 1.0)
        em.inputs["Strength"].default_value = 1.0
        add = nt.nodes.new("ShaderNodeAddShader")
        nt.links.new(surf, add.inputs[0])
        nt.links.new(em.outputs[0], add.inputs[1])
        nt.links.new(add.outputs[0], out.inputs["Surface"])
        for owner in (mat, getattr(mat, "cycles", None)):
            if owner is not None and hasattr(owner, "emission_sampling"):
                owner.emission_sampling = "FRONT_BACK"
    else:
        nt.links.new(surf, out.inputs["Surface"])
    return mat


def _surfel_material(bpy, g):
    mat = bpy.data.materials.new("orrun_surfels")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    uv = nt.nodes.new("ShaderNodeUVMap")
    uv.uv_map = "gs_local"
    dot = nt.nodes.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    nt.links.new(uv.outputs[0], dot.inputs[0])
    nt.links.new(uv.outputs[0], dot.inputs[1])
    m2 = dot.outputs["Value"]
    half = nt.nodes.new("ShaderNodeMath")
    half.operation = "MULTIPLY"
    half.inputs[1].default_value = -0.5
    nt.links.new(m2, half.inputs[0])
    ex = nt.nodes.new("ShaderNodeMath")
    ex.operation = "EXPONENT"
    nt.links.new(half.outputs[0], ex.inputs[0])
    inside = nt.nodes.new("ShaderNodeMath")
    inside.operation = "LESS_THAN"
    inside.inputs[1].default_value = CUTOFF_SIGMA**2
    nt.links.new(m2, inside.inputs[0])
    op = nt.nodes.new("ShaderNodeAttribute")
    op.attribute_type = "GEOMETRY"
    op.attribute_name = "gs_opacity"
    a1 = nt.nodes.new("ShaderNodeMath")
    a1.operation = "MULTIPLY"
    nt.links.new(ex.outputs[0], a1.inputs[0])
    nt.links.new(inside.outputs[0], a1.inputs[1])
    alpha = nt.nodes.new("ShaderNodeMath")
    alpha.operation = "MULTIPLY"
    nt.links.new(a1.outputs[0], alpha.inputs[0])
    nt.links.new(op.outputs["Fac"], alpha.inputs[1])
    alb = nt.nodes.new("ShaderNodeAttribute")
    alb.attribute_type = "GEOMETRY"
    alb.attribute_name = "gs_albedo"
    diff = nt.nodes.new("ShaderNodeBsdfDiffuse")
    diff.inputs["Roughness"].default_value = 0.0
    nt.links.new(alb.outputs["Color"], diff.inputs["Color"])
    surf = diff.outputs[0]
    if np.any(g.subsurface > 0):
        w = nt.nodes.new("ShaderNodeAttribute")
        w.attribute_type = "GEOMETRY"
        w.attribute_name = "gs_sss"
        rad = nt.nodes.new("ShaderNodeAttribute")
        rad.attribute_type = "GEOMETRY"
        rad.attribute_name = "gs_sss_r"
        sss = nt.nodes.new("ShaderNodeSubsurfaceScattering")
        sss.falloff = "RANDOM_WALK"
        nt.links.new(alb.outputs["Color"], sss.inputs["Color"])
        sss.inputs["Scale"].default_value = 1.0
        nt.links.new(rad.outputs["Vector"], sss.inputs["Radius"])
        sss.inputs["IOR"].default_value = g.subsurface_ior
        sss.inputs["Roughness"].default_value = g.subsurface_roughness
        if "Anisotropy" in sss.inputs:
            sss.inputs["Anisotropy"].default_value = 0.0
        smix = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(w.outputs["Fac"], smix.inputs["Fac"])
        nt.links.new(diff.outputs[0], smix.inputs[1])
        nt.links.new(sss.outputs[0], smix.inputs[2])
        surf = smix.outputs[0]
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(alpha.outputs[0], mix.inputs["Fac"])
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(surf, mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    return mat


def _surfel_mesh(bpy, g):
    if not np.all(g.is_surfel):
        raise ValueError("Cycles benchmark scenes can hold only 2D surfels (round 3D Gaussians have no Cycles equivalent)")
    rot = g.rotation_matrices()
    n = len(g)
    k = DISC_SEGMENTS
    ang = 2 * math.pi * np.arange(k) / k
    # local disc coordinates in units of sigma, centre first, then the rim at 3 sigma
    local = np.concatenate([[[0.0, 0.0]], CUTOFF_SIGMA * np.column_stack([np.cos(ang), np.sin(ang)])])
    verts = (g.positions[:, None, :]
             + local[None, :, 0:1] * (g.scales[:, None, 0:1] * rot[:, None, :, 0])
             + local[None, :, 1:2] * (g.scales[:, None, 1:2] * rot[:, None, :, 1]))
    verts = verts.reshape(-1, 3)
    base = (np.arange(n) * (k + 1))[:, None]
    j = np.arange(k)
    tris = np.stack([np.zeros(k, int), 1 + j, 1 + (j + 1) % k], axis=1)[None] + base[:, :, None]
    tris = tris.reshape(-1, 3)
    me = bpy.data.meshes.new("orrun_surfels")
    me.from_pydata(verts.tolist(), [], tris.tolist())
    me.update()
    uvl = me.uv_layers.new(name="gs_local")
    corner_local = local[tris.reshape(-1) % (k + 1)]
    uvl.data.foreach_set("uv", corner_local.astype(np.float32).ravel())
    face_owner = np.repeat(np.arange(n), k)
    opa = me.attributes.new("gs_opacity", "FLOAT", "FACE")
    opa.data.foreach_set("value", g.opacities[face_owner].astype(np.float32))
    col = me.attributes.new("gs_albedo", "FLOAT_COLOR", "FACE")
    rgba = np.column_stack([g.albedos[face_owner], np.ones(len(face_owner))]).astype(np.float32)
    col.data.foreach_set("color", rgba.ravel())
    if np.any(g.subsurface > 0):
        ws = me.attributes.new("gs_sss", "FLOAT", "FACE")
        ws.data.foreach_set("value", g.subsurface[face_owner].astype(np.float32))
        rs = me.attributes.new("gs_sss_r", "FLOAT_VECTOR", "FACE")
        rs.data.foreach_set("vector", g.subsurface_radius[face_owner].astype(np.float32).ravel())
    return me


def build(scene: Scene, spp: int, device: str = "GPU", seed: int = 0, time_limit: float = 0.0):
    bpy = _bpy()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    used = _set_device(bpy, sc, device)
    cy = sc.cycles
    cy.samples = int(spp)
    cy.use_adaptive_sampling = False
    cy.use_denoising = False
    cy.seed = int(seed)
    cy.sample_clamp_direct = 0.0
    cy.sample_clamp_indirect = 0.0
    cy.max_bounces = scene.max_bounces
    cy.diffuse_bounces = scene.max_bounces
    cy.glossy_bounces = scene.max_bounces
    cy.transmission_bounces = scene.max_bounces
    cy.transparent_max_bounces = 256
    cy.pixel_filter_type = "BOX"
    cy.filter_width = 1.0
    cy.time_limit = float(time_limit)
    sc.view_settings.view_transform = "Standard"
    sc.view_settings.look = "None"
    sc.view_settings.exposure = 0.0
    sc.view_settings.gamma = 1.0
    cam = scene.camera
    sc.render.resolution_x = cam.width
    sc.render.resolution_y = cam.height
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "OPEN_EXR"
    sc.render.image_settings.color_depth = "32"
    sc.render.image_settings.color_mode = "RGB"

    world = bpy.data.worlds.new("orrun_world")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background") or world.node_tree.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (*scene.environment, 1.0)
    bg.inputs["Strength"].default_value = 1.0
    sc.world = world

    mats = [_material(bpy, f"m{i}", m) for i, m in enumerate(scene.materials)]
    for mesh in scene.meshes:
        me = bpy.data.meshes.new(mesh.name)
        me.from_pydata(mesh.vertices.tolist(), [], mesh.triangles.tolist())
        me.update()
        me.materials.append(mats[mesh.material])
        sc.collection.objects.link(bpy.data.objects.new(mesh.name, me))
    if scene.gaussians is not None and len(scene.gaussians):
        me = _surfel_mesh(bpy, scene.gaussians)
        me.materials.append(_surfel_material(bpy, scene.gaussians))
        sc.collection.objects.link(bpy.data.objects.new("orrun_surfels", me))

    import mathutils  # noqa: PLC0415

    cd = bpy.data.cameras.new("cam")
    cd.sensor_fit = "HORIZONTAL"
    cd.angle = math.radians(cam.fov_deg)
    cd.clip_start = 1e-3
    cd.clip_end = 1e4
    co = bpy.data.objects.new("cam", cd)
    co.location = cam.position
    direction = mathutils.Vector(cam.target) - mathutils.Vector(cam.position)
    co.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    sc.collection.objects.link(co)
    sc.camera = co
    return bpy, sc, used


def render(scene: Scene, spp: int = 256, device: str = "GPU", seed: int = 0, time_limit: float = 0.0) -> CyclesResult:
    """Render in Cycles. With ``time_limit`` > 0, Cycles stops after that many seconds (equal-time runs)
    and ``spp`` is only the upper limit."""
    bpy, sc, used = build(scene, spp, device, seed, time_limit)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "cycles.exr")
        sc.render.filepath = path
        t0 = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        seconds = time.perf_counter() - t0
        img = bpy.data.images.load(path)
        w, h = img.size
        px = np.empty(w * h * img.channels, dtype=np.float32)
        img.pixels.foreach_get(px)
        px = px.reshape(h, w, img.channels)[::-1, :, :3].copy()
        bpy.data.images.remove(img)
    return CyclesResult(px, seconds, int(spp), used)

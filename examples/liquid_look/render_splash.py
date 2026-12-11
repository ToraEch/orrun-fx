# SPDX-License-Identifier: GPL-3.0-or-later
"""Render one Orrun FX fluid frame as realistic water in Cycles.

    blender --background --factory-startup --python render_splash.py -- --npz f010.npz --out water.png

Particles -> Points to Volume -> Volume to Mesh (geometry nodes), smoothed,
shaded as water (IOR 1.333 with light absorption) in a glass tank.
"""
import argparse
import math
import sys

import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
ap = argparse.ArgumentParser()
ap.add_argument("--npz", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--samples", type=int, default=512)
ap.add_argument("--res", default="1920x1080")
ap.add_argument("--device", default="GPU")
ap.add_argument("--blend", default="")
a = ap.parse_args(argv)

d = np.load(a.npz)
X = d["x"].astype(np.float32)
sp = float(d["spacing"])
blk = d["block"]  # px py pz qx qy qz qw
he = d["block_he"]
TANK = (1.2, 0.6, 1.0)
WATER_TOP = 0.25

bpy.ops.wm.read_factory_settings(use_empty=True)
scn = bpy.context.scene

# ---------------------------------------------------------------- water mesh
me = bpy.data.meshes.new("particles")
me.vertices.add(len(X))
me.vertices.foreach_set("co", X.ravel())
me.update()
water = bpy.data.objects.new("Water", me)
scn.collection.objects.link(water)

ng = bpy.data.node_groups.new("ParticlesToSurface", "GeometryNodeTree")
ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
N = ng.nodes
L = ng.links
gi = N.new("NodeGroupInput")
go = N.new("NodeGroupOutput")
m2p = N.new("GeometryNodeMeshToPoints")
p2v = N.new("GeometryNodePointsToVolume")
p2v.inputs["Density"].default_value = 1.0
try:
    p2v.resolution_mode = "VOXEL_SIZE"
except Exception:
    pass
p2v.inputs["Voxel Size"].default_value = sp * 0.4
p2v.inputs["Radius"].default_value = sp * 1.1
v2m = N.new("GeometryNodeVolumeToMesh")
v2m.inputs["Threshold"].default_value = 0.35
v2m.inputs["Adaptivity"].default_value = 0.0
pos = N.new("GeometryNodeInputPosition")
blur = N.new("GeometryNodeBlurAttribute")
blur.data_type = "FLOAT_VECTOR"
blur.inputs["Iterations"].default_value = 4
setp = N.new("GeometryNodeSetPosition")
smooth = N.new("GeometryNodeSetShadeSmooth")
setmat = N.new("GeometryNodeSetMaterial")
L.new(gi.outputs[0], m2p.inputs["Mesh"])
L.new(m2p.outputs["Points"], p2v.inputs["Points"])
L.new(p2v.outputs["Volume"], v2m.inputs["Volume"])
L.new(v2m.outputs["Mesh"], setp.inputs["Geometry"])
L.new(pos.outputs[0], blur.inputs["Value"])
L.new(blur.outputs["Value"], setp.inputs["Position"])
L.new(setp.outputs[0], smooth.inputs["Geometry"])
L.new(smooth.outputs[0], setmat.inputs["Geometry"])
L.new(setmat.outputs[0], go.inputs[0])
mod = water.modifiers.new("Surface", "NODES")
mod.node_group = ng


def principled(name, **kw):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    for k, v in kw.items():
        b.inputs[k].default_value = v
    return m, b


wmat, wb = principled("Water", **{"Base Color": (1, 1, 1, 1), "Roughness": 0.0, "IOR": 1.333, "Transmission Weight": 1.0})
absn = wmat.node_tree.nodes.new("ShaderNodeVolumeAbsorption")
absn.inputs["Color"].default_value = (0.55, 0.82, 0.86, 1)
absn.inputs["Density"].default_value = 1.6
wmat.node_tree.links.new(absn.outputs[0], wmat.node_tree.nodes["Material Output"].inputs["Volume"])
setmat.inputs["Material"].default_value = wmat

# ---------------------------------------------------------------- glass tank
gmat, _ = principled("Glass", **{"Base Color": (0.96, 1.0, 0.99, 1), "Roughness": 0.0, "IOR": 1.5, "Transmission Weight": 1.0})
t = 0.008  # wall thickness, outside the fluid domain


def box(name, lo, hi, mat):
    bpy.ops.mesh.primitive_cube_add()
    o = bpy.context.active_object
    o.name = name
    o.location = [(l + h) / 2 for l, h in zip(lo, hi)]
    o.scale = [(h - l) / 2 for l, h in zip(lo, hi)]
    o.data.materials.append(mat)
    return o


W, D, H = TANK
GH = 0.62  # tank wall height shown
box("GlassFloor", (-t, -t, -t), (W + t, D + t, 0), gmat)
box("GlassXlo", (-t, -t, 0), (0, D + t, GH), gmat)
box("GlassXhi", (W, -t, 0), (W + t, D + t, GH), gmat)
box("GlassYlo", (0, -t, 0), (W, 0, GH), gmat)
box("GlassYhi", (0, D, 0), (W, D + t, GH), gmat)
fmat, _ = principled("Frame", **{"Base Color": (0.02, 0.02, 0.022, 1), "Metallic": 1.0, "Roughness": 0.35})
f = 0.018
for x in (-t - f, W + t):
    for y in (-t - f, D + t):
        box("Post", (x, y, -t - 0.04), (x + f, y + f, GH), fmat)
box("Base", (-t - f - 0.02, -t - f - 0.02, -t - 0.06), (W + t + f + 0.02, D + t + f + 0.02, -t), fmat)

# ---------------------------------------------------------------- stone block
smat = bpy.data.materials.new("Stone")
smat.use_nodes = True
nt = smat.node_tree
sb = nt.nodes["Principled BSDF"]
noise = nt.nodes.new("ShaderNodeTexNoise")
noise.inputs["Scale"].default_value = 60.0
noise.inputs["Detail"].default_value = 12.0
ramp = nt.nodes.new("ShaderNodeValToRGB")
ramp.color_ramp.elements[0].color = (0.015, 0.015, 0.015, 1)
ramp.color_ramp.elements[1].color = (0.12, 0.11, 0.1, 1)
bump = nt.nodes.new("ShaderNodeBump")
bump.inputs["Strength"].default_value = 0.25
nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
nt.links.new(ramp.outputs["Color"], sb.inputs["Base Color"])
nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
nt.links.new(bump.outputs["Normal"], sb.inputs["Normal"])
sb.inputs["Roughness"].default_value = 0.55
bpy.ops.mesh.primitive_cube_add()
stone = bpy.context.active_object
stone.name = "Stone"
stone.scale = [float(v) for v in he]
stone.location = [float(v) for v in blk[:3]]
stone.rotation_mode = "QUATERNION"
stone.rotation_quaternion = (float(blk[6]), float(blk[3]), float(blk[4]), float(blk[5]))
bev = stone.modifiers.new("Bevel", "BEVEL")
bev.width = 0.006
bev.segments = 3
stone.data.materials.append(smat)

# ---------------------------------------------------------------- studio
# Classic liquid photography: dark glossy floor, a big soft lit backdrop behind
# the tank (water reads through refraction against it) and a soft top key.
cmat, _ = principled("Floor", **{"Base Color": (0.01, 0.011, 0.012, 1), "Roughness": 0.18})
bpy.ops.mesh.primitive_plane_add(size=1)
floor = bpy.context.active_object
floor.scale = (14, 14, 1)
floor.location = (0.6, 0.3, -t - 0.06)
floor.data.materials.append(cmat)

bmat = bpy.data.materials.new("Backdrop")
bmat.use_nodes = True
bt = bmat.node_tree
for n in list(bt.nodes):
    if n.type != "OUTPUT_MATERIAL":
        bt.nodes.remove(n)
em = bt.nodes.new("ShaderNodeEmission")
tc_ = bt.nodes.new("ShaderNodeTexCoord")
sep = bt.nodes.new("ShaderNodeSeparateXYZ")
mp = bt.nodes.new("ShaderNodeMapRange")
mp.inputs["From Min"].default_value = 0.0
mp.inputs["From Max"].default_value = 1.0
mp.inputs["To Min"].default_value = 0.0
mp.inputs["To Max"].default_value = 1.0
grad = bt.nodes.new("ShaderNodeValToRGB")
grad.color_ramp.interpolation = "EASE"
grad.color_ramp.elements[0].position = 0.0
grad.color_ramp.elements[0].color = (0.01, 0.012, 0.016, 1)
grad.color_ramp.elements[1].position = 0.75
grad.color_ramp.elements[1].color = (0.62, 0.72, 0.82, 1)
bt.links.new(tc_.outputs["Generated"], sep.inputs[0])
bt.links.new(sep.outputs["Z"], mp.inputs["Value"])
bt.links.new(mp.outputs["Result"], grad.inputs["Fac"])
bt.links.new(grad.outputs["Color"], em.inputs["Color"])
em.inputs["Strength"].default_value = 2.2
bt.links.new(em.outputs[0], bt.nodes["Material Output"].inputs["Surface"])
bpy.ops.mesh.primitive_plane_add(size=1)
bd = bpy.context.active_object
bd.name = "Backdrop"
bd.scale = (9.0, 2.2, 1)
bd.rotation_euler = (math.radians(90), 0, math.radians(-14))
bd.location = (0.15, 2.6, 1.0)
bd.data.materials.append(bmat)


def area(name, loc, size, power, color=(1, 1, 1), target=(0.6, 0.3, 0.25), sy=None):
    li = bpy.data.lights.new(name, "AREA")
    li.energy = power
    li.color = color
    li.shape = "RECTANGLE"
    li.size = size
    li.size_y = sy or size
    o = bpy.data.objects.new(name, li)
    o.location = loc
    scn.collection.objects.link(o)
    c = o.constraints.new("TRACK_TO")
    e = bpy.data.objects.new(name + "_aim", None)
    e.location = target
    scn.collection.objects.link(e)
    c.target = e
    return o


area("Top", (0.3, 0.0, 2.4), 1.6, 380, (1.0, 0.97, 0.93), sy=0.8)
area("RimL", (-1.6, 1.4, 0.9), 0.4, 260, (0.85, 0.92, 1.0), sy=1.6)
area("RimR", (2.8, 1.2, 0.9), 0.4, 260, (0.85, 0.92, 1.0), sy=1.6)

world = bpy.data.worlds.new("World")
scn.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.004, 0.0045, 0.005, 1)

# ---------------------------------------------------------------- camera
cam = bpy.data.cameras.new("Cam")
cam.lens = 50
cam.dof.use_dof = True
cam.dof.aperture_fstop = 4.0
co = bpy.data.objects.new("Cam", cam)
co.location = (1.55, -1.95, 0.95)
scn.collection.objects.link(co)
aim = bpy.data.objects.new("CamAim", None)
aim.location = (0.6, 0.3, 0.27)
scn.collection.objects.link(aim)
tc = co.constraints.new("TRACK_TO")
tc.target = aim
cam.dof.focus_object = aim
scn.camera = co

# ---------------------------------------------------------------- render
scn.render.engine = "CYCLES"
rx, ry = (int(v) for v in a.res.split("x"))
scn.render.resolution_x, scn.render.resolution_y = rx, ry
scn.render.resolution_percentage = 100
cy = scn.cycles
cy.samples = a.samples
cy.use_denoising = True
cy.max_bounces = 32
cy.transmission_bounces = 32
cy.glossy_bounces = 8
cy.transparent_max_bounces = 32
cy.volume_bounces = 2
cy.caustics_refractive = True
cy.caustics_reflective = True
cy.blur_glossy = 0.5
dev = "CPU"
if a.device == "GPU":
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind
            prefs.refresh_devices()
            gpus = [x for x in prefs.devices if x.type == kind]
            if gpus:
                for x in prefs.devices:
                    x.use = x.type == kind
                dev = kind
                break
        except Exception:
            pass
cy.device = "GPU" if dev != "CPU" else "CPU"
if dev != "CPU":
    cy.denoiser = "OPTIX" if dev == "OPTIX" else "OPENIMAGEDENOISE"
try:
    scn.view_settings.view_transform = "AgX"
    scn.view_settings.look = "AgX - Medium High Contrast"
except Exception:
    pass
scn.render.image_settings.file_format = "PNG"
scn.render.filepath = a.out
print(f"particles={len(X)} spacing={sp} device={dev}", flush=True)
if a.blend:
    bpy.ops.wm.save_as_mainfile(filepath=a.blend)
bpy.ops.render.render(write_still=True)
print("wrote", a.out, flush=True)

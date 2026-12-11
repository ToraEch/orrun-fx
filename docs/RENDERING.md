# Rendering in Blender

Final frames are rendered outside the engine. Export a cache from orrun-fx (the `export_cache`
command, or the File menu), then render it in Blender Cycles:

    orrunfx-blender shot.usda --frames 1-48 --samples 256 --res 1920x1080
    orrunfx-blender shot.usda --blend shot.blend --no-render     # build the scene, light it by hand

- **Finding Blender.** In this order: `--blender PATH`, the `ORRUNFX_BLENDER` env var, `blender` on PATH, then
  the usual install folders (Program Files, the Windows user Programs folder, Steam, /Applications, /opt).
  Blender 4.2 or newer is needed.
- **What gets built** (`src/orrunfx/render/blender_scene.py`, runs inside Blender):
  - the cache through Blender's USD importer, with animated boxes and animated fluid points;
  - fluid points meshed every frame (points to volume to mesh, smoothed) and shaded as water;
  - the tank (a guide cube in the cache) rebuilt as glass on a dark frame;
  - boxes bevelled and coloured;
  - a studio with a glossy floor, a lit backdrop, a key light and a camera framing the tank.
- **Output.** `--out renders/shot_####` writes PNGs, with `####` replaced by the frame number. `--frames`
  takes `all`, `12`, `1-48`, `1-48x2` (every 2nd frame) or `3 4 8`.
- **GPU.** Cycles tries OptiX, then CUDA (and HIP, Metal or oneAPI elsewhere), and falls back to the CPU.
  Use `--device CPU` to force the CPU.
- **Many frames.** For long shots, split the frames across RunPod pods with `orrunfx-render`
  ([CLOUD_GPU.md](CLOUD_GPU.md)). Renders over 30 minutes wait for the local 4090.
- **Tests.** `tests/render` covers this. The Blender half runs in CI against Blender as a Python module
  (`pip install bpy`).

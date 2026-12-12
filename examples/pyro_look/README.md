# Smoke and fire look test

Proves the gas solver's smoke and fire render as film-grade volumes in Cycles.

1. `pyro_sim.py` runs pyro presets (default campfire, explosion and smoke column, voxel detail 2) on CUDA,
   with a crate beside each fire that the smoke flows around, and writes `gas_####.vdb` + `pyro.json` per preset
   (`export_gas_sequence`).
2. `orrunfx-blender <folder>` (src/orrunfx/render/blender_pyro.py) shades them in Blender: soot as a warm grey
   scattering volume, fire as blackbody emission at the simulated temperature, a dark ground and a cool key light.

The `pyro-look` workflow runs both on the local RTX 4090 runner (RunPod 4090 when it is busy) and uploads the PNGs.

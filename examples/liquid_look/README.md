# Liquid look test

Proves the phase-1 SPH fluid can be rendered as realistic water.

1. `splash_sim.py` drops a stone block into a pool at ~850k particles (spacing 0.006 m) on CUDA
   and saves particle frames (`.npz`).
2. `render_splash.py` runs inside Blender: particles -> Points to Volume -> Volume to Mesh
   (geometry nodes, smoothed), water shading (IOR 1.333 + absorption) in a glass tank, Cycles.

The `look-test` workflow runs both on the local RTX 4090 runner and uploads the PNGs.
Production liquids (FLIP, whitewater) arrive in phase 4.

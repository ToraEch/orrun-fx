"""Liquid look test: heavy_splash at film-ish resolution, dumps particle frames."""
import argparse, math, os, sys, time
import numpy as np
from orrunfx.scene.scene import FluidBlock, RigidBox, Scene, Settings, Tank
from orrunfx.core.simulation import Simulation

ap = argparse.ArgumentParser()
ap.add_argument("--spacing", type=float, default=0.008)
ap.add_argument("--frames", type=int, default=20)
ap.add_argument("--dump-from", type=int, default=6)
ap.add_argument("--out", default="splash_frames")
ap.add_argument("--device", default=None)
ap.add_argument("--speed", type=float, default=7.0)
ap.add_argument("--vmax", type=float, default=12.0)
a = ap.parse_args()

s = Scene(settings=Settings(fps=24.0, seed=0, device=a.device), tank=Tank((0.0, 0.0, 0.0), (1.2, 0.6, 1.0)))
s.fluids.append(FluidBlock("water", (0.0, 0.0, 0.0), (1.2, 0.6, 0.25), spacing=a.spacing, density=1000.0, viscosity=0.002))
s.rigid_boxes.append(RigidBox("block", (0.6, 0.3, 0.42), (0.1, 0.08, 0.05), density=2500.0, velocity=(0.0, 0.0, -a.speed)))
s.coupling.append({"source": "rigid", "target": "fluid", "mode": "lagged"})
# keep the acoustic CFL like the 0.04 default: substeps scale with 1/spacing
sub = int(math.ceil(48 * 0.04 / a.spacing))
sim = Simulation(s, substeps=sub)
fl = sim.solvers["fluid"]
fl.vmax = max(fl.vmax, a.vmax)  # let the spray fly faster than the phase-1 safety clamp
print("particles", fl.n, "substeps", sub, "device", sim.device, flush=True)
os.makedirs(a.out, exist_ok=True)
t0 = time.time()
for f in range(1, a.frames + 1):
    sim.step(1)
    if f >= a.dump_from:
        x = fl.x.numpy(); v = fl.v.numpy()
        q = sim.solvers["rigid"].body_transforms()
        np.savez_compressed(os.path.join(a.out, f"f{f:03d}.npz"), x=x.astype(np.float32), v=v.astype(np.float16),
                            spacing=np.float32(a.spacing), block=np.asarray(q[0], np.float32), block_he=np.float32([0.1, 0.08, 0.05]))
    print(f"frame {f} {time.time()-t0:.1f}s", flush=True)

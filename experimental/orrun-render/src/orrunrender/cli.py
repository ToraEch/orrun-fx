"""``orrunrender``: render a saved scene (``Scene.save``) or a benchmark scene to a PNG and a .npy."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import metrics as M
from .bench import scenes as S
from .exr import write_exr
from .render import Renderer
from .scene import Scene


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="orrunrender", description=__doc__)
    ap.add_argument("scene", help="a benchmark scene name (cornell, hybrid, furnace) or a saved scene path")
    ap.add_argument("--spp", type=int, default=256)
    ap.add_argument("--res", type=int, default=None, help="square resolution (overrides the scene's)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--spectral", action="store_true", help="four wavelengths per path (R2) instead of RGB")
    ap.add_argument("--space", default="srgb", choices=["srgb", "acescg"], help="colour space of the .npy and .exr")
    ap.add_argument("--exr", action="store_true", help="also write an OpenEXR file (float, with chromaticities)")
    ap.add_argument("--out", default="render")
    a = ap.parse_args(argv)
    scene = S.SCENES[a.scene]() if a.scene in S.SCENES else Scene.load(a.scene)
    if a.res:
        scene.camera.width = scene.camera.height = a.res
    r = Renderer(scene, device=a.device, spectral=a.spectral)
    r.render(a.spp, seed=a.seed)
    out = Path(a.out)
    img = r.image(a.space)
    np.save(out.with_suffix(".npy"), img)
    if a.exr:
        write_exr(out.with_suffix(".exr"), img, a.space)
    M.write_png(out.with_suffix(".png"), M.to_srgb8(r.image("srgb")))
    st = r.stats
    print(f"{a.spp} spp in {st.seconds:.2f} s on {st.device} ({st.samples_per_second:.1f} spp/s) -> {out}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

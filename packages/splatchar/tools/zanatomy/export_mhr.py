# SPDX-License-Identifier: GPL-3.0-or-later
"""Write MHR's neutral body (skeleton, LOD 4 mesh, skin weights) to src/splatchar/data/mhr_neutral.json.

Needs the MHR loader (src/splatchar/mhr.py) and MHR's converted assets:

    pip install mhr && mhr-download-assets --lod 4 --dest /tmp/mhr
    python tools/zanatomy/export_mhr.py /tmp/mhr/assets src/splatchar/data/mhr_neutral.json

MHR (Momentum Human Rig, Meta) is Apache-2.0; the notice goes into the file.
"""

import json
import sys

import numpy as np


def main(assets: str, out: str, lod: int = 4) -> None:
    from splatchar.mhr import MHRModel

    m = MHRModel.load(assets, lod=lod)
    ch = m.character("MHRNeutral")
    sk, body = ch.skeleton, ch.body
    w = np.asarray(body.joint_weights)
    idx = np.where(w > 1e-4, np.asarray(body.joint_indices), 0)
    w = np.where(w > 1e-4, w, 0.0)
    w = w / w.sum(1, keepdims=True)
    data = {
        "about": "Meta MHR (Momentum Human Rig) neutral body: identity 0, zero pose (an A-pose), LOD "
        f"{lod}, converted to the package frame (metres, Z up, -Y front, feet on Z = 0) by splatchar's MHR loader.",
        "license": "Apache-2.0",
        "attribution": "MHR, Copyright (c) Meta Platforms, Inc. and affiliates, Apache License 2.0, "
        "https://github.com/facebookresearch/MHR",
        "lod": lod,
        "height_cm": ch.measurements["height_cm"],
        "joints": list(sk.joints),
        "parents": [int(p) for p in sk.parents],
        "bind": np.round(sk.bind[:, :3, :], 6).tolist(),
        "points": np.round(body.points, 5).tolist(),
        "faces": np.asarray(body.face_indices).reshape(-1, 3).tolist(),
        "joint_indices": idx.astype(int).tolist(),
        "joint_weights": np.round(w, 4).tolist(),
    }
    with open(out, "w") as f:
        json.dump(data, f, separators=(",", ":"))
    print(f"{out}: {len(sk.joints)} joints, {len(body.points)} points")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

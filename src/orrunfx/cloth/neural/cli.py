# SPDX-License-Identifier: GPL-3.0-or-later
"""orrunfx-drape: make drape training data with our cloth engine, train the network, check it.

    orrunfx-drape gen DIR --start 0 --count 500 [--backend zozo] [--seconds 3] [--steps 8] [--batch 4] [--seed 0]
    orrunfx-drape train DIR OUT.npz [--iterations 20000] [--latent 64] [--passes 8] [--device cuda]
    orrunfx-drape eval WEIGHTS.npz DIR [--limit 50]
    orrunfx-drape info WEIGHTS.npz
"""

from __future__ import annotations

import argparse
import json
import sys


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="orrunfx-drape", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("gen", help="simulate random garments into training samples")
    g.add_argument("folder")
    g.add_argument("--start", type=int, default=0)
    g.add_argument("--count", type=int, default=100)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--backend", default="zozo", choices=("zozo", "vbd"))
    g.add_argument("--seconds", type=float, default=3.0)
    g.add_argument("--steps", type=int, default=8)
    g.add_argument("--device", default=None)
    g.add_argument("--batch", type=int, default=1, help="garments sharing one simulation (each on its own mannequin)")
    g.add_argument("--time-limit", type=float, default=600.0, help="seconds one simulation may run before it is dropped")

    t = sub.add_parser("train", help="train the drape network on a sample folder")
    t.add_argument("folder")
    t.add_argument("out")
    t.add_argument("--iterations", type=int, default=20000)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--batch-vertices", type=int, default=40000)
    t.add_argument("--noise", type=float, default=0.003)
    t.add_argument("--latent", type=int, default=64)
    t.add_argument("--hidden", type=int, default=64)
    t.add_argument("--layers", type=int, default=2)
    t.add_argument("--passes", type=int, default=8)
    t.add_argument("--device", default=None)
    t.add_argument("--seed", type=int, default=0)

    e = sub.add_parser("eval", help="drape held-out samples and compare with the simulation")
    e.add_argument("weights")
    e.add_argument("folder")
    e.add_argument("--limit", type=int, default=50)

    i = sub.add_parser("info", help="what a weights file holds")
    i.add_argument("weights")

    a = ap.parse_args(argv)
    if a.cmd == "gen":
        from .data import generate

        report = generate(a.folder, a.start, a.count, a.seed, a.backend, a.seconds, a.steps, a.device, a.batch, a.time_limit)
        print(json.dumps({k: v for k, v in report.items() if k != "failed"} | {"failed": len(report["failed"])}))
        return 0
    if a.cmd == "train":
        from .model import Config
        from .train import TrainOptions, train

        cfg = Config(latent=a.latent, hidden=a.hidden, layers=a.layers, passes=a.passes)
        opts = TrainOptions(iterations=a.iterations, lr=a.lr, batch_vertices=a.batch_vertices, noise=a.noise,
                            device=a.device, seed=a.seed)  # fmt: skip
        train(a.folder, a.out, cfg, opts)
        return 0
    if a.cmd == "eval":
        from .data import Sample, list_samples
        from .model import DrapeModel
        from .train import rollout_error, split

        model = DrapeModel.load(a.weights)
        frac = model.meta.get("options", {}).get("val_fraction", 0.05)
        _, val = split(list_samples(a.folder), frac)
        print(json.dumps(rollout_error(model, [Sample.load(p) for p in val[: a.limit]]), indent=1))
        return 0
    from .model import DrapeModel

    model = DrapeModel.load(a.weights)
    print(json.dumps({"config": model.config.__dict__, "megabytes": round(model.size_bytes / 1e6, 3),
                      **{k: v for k, v in model.meta.items() if k != "history"}}, indent=1))  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())

# SPDX-License-Identifier: GPL-3.0-or-later
"""Train the drape network with PyTorch and export it to the numpy weights file the app runs.

PyTorch is needed only here (``pip install -e .[train]``; on the 4090 use a CUDA build). Each training
example is one step of one sample: the garment at snapshot k, with a little noise added so the network
learns to correct its own small errors during a multi-step drape, and the move to snapshot k + 1 as the
target. Features come from ``features.py``, the same code the app runs, so training and the app agree.

The torch network mirrors ``model.DrapeModel`` layer for layer; ``export`` copies its weights across and
``tests/cloth/test_neural_cloth.py`` checks both give the same answer.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass

import numpy as np

from .data import Sample, list_samples
from .features import edge_features, node_features
from .model import LN_EPS, Config, DrapeModel


def _torch():
    try:
        import torch
    except ImportError:  # pragma: no cover - exercised only on machines without the train extra
        raise SystemExit("training needs PyTorch: pip install -e .[train] (a CUDA build on the 4090)") from None
    return torch


@dataclass
class TrainOptions:
    iterations: int = 20000
    lr: float = 1e-3
    lr_end: float = 1e-5
    batch_vertices: int = 40000  # examples are added to a batch until it holds this many vertices
    noise: float = 0.003  # [m] standard deviation added to the input positions
    val_fraction: float = 0.05
    seed: int = 0
    device: str | None = None  # None: cuda if available, else cpu
    log_every: int = 100
    checkpoint_every: int = 1000


# -- examples -------------------------------------------------------------------------------------
def make_example(s: Sample, k: int, steps: int, noise: float, rng: np.random.Generator) -> dict:
    """Inputs and target for step ``k`` (0-based) of sample ``s``."""
    frames = s.frames
    x = frames[k] + (rng.normal(0.0, noise, frames[k].shape) if noise > 0 else 0.0)
    prev = frames[k - 1] if k > 0 else None
    return {
        "nodes": node_features(s.graph, s.body, x, prev, k / steps),
        "edges": edge_features(s.graph, x),
        "senders": s.graph.edges[:, 0],
        "receivers": s.graph.edges[:, 1],
        "target": (frames[k + 1] - x).astype(np.float32),
    }


def collate(examples: list[dict]) -> dict:
    off, s, r = 0, [], []
    for e in examples:
        s.append(e["senders"] + off)
        r.append(e["receivers"] + off)
        off += len(e["nodes"])
    return {
        "nodes": np.concatenate([e["nodes"] for e in examples]),
        "edges": np.concatenate([e["edges"] for e in examples]),
        "senders": np.concatenate(s),
        "receivers": np.concatenate(r),
        "target": np.concatenate([e["target"] for e in examples]),
    }


def statistics(samples: list[Sample], steps: int, rng: np.random.Generator, count: int = 256) -> dict[str, np.ndarray]:
    """Mean and spread of every input and output, over up to ``count`` examples (constant columns get 1)."""
    ex = []
    for _ in range(count):
        s = samples[int(rng.integers(len(samples)))]
        ex.append(make_example(s, int(rng.integers(steps)), steps, 0.0, rng))
    b = collate(ex)
    out = {}
    for key, name in (("nodes", "node"), ("edges", "edge"), ("target", "out")):
        mean, std = b[key].mean(axis=0), b[key].std(axis=0)
        out[f"{name}_mean"] = mean.astype(np.float32)
        out[f"{name}_std"] = np.where(std < 1e-8, 1.0, std).astype(np.float32)
    return out


# -- the torch network ------------------------------------------------------------------------------
def build_torch(config: Config, stats: dict[str, np.ndarray]):
    torch = _torch()
    nn = torch.nn

    class MLP(nn.Module):
        def __init__(self, n_in: int, n_out: int, ln: bool):
            super().__init__()
            dims = [n_in] + [config.hidden] * config.layers + [n_out]
            self.lin = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:], strict=True))
            self.ln = nn.LayerNorm(n_out, eps=LN_EPS) if ln else None

        def forward(self, x):
            for i, layer in enumerate(self.lin):
                x = layer(x)
                if i < len(self.lin) - 1:
                    x = nn.functional.silu(x)
            return self.ln(x) if self.ln is not None else x

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = config
            self.mlps = nn.ModuleDict({name: MLP(i, o, ln) for name, i, o, ln in config.mlp_names()})
            for k, v in stats.items():
                self.register_buffer(k, torch.as_tensor(v, dtype=torch.float32))

        def forward(self, nodes, edges, senders, receivers):
            """Normalised output (the move divided by its spread); see ``model.DrapeModel.forward``."""
            m = self.mlps
            h = m["enc_node"]((nodes - self.node_mean) / self.node_std)
            e = m["enc_edge"]((edges - self.edge_mean) / self.edge_std)
            for p in range(config.passes):
                e = e + m[f"proc{p}_edge"](torch.cat([e, h[senders], h[receivers]], dim=1))
                agg = torch.zeros_like(h).index_add_(0, receivers, e)
                h = h + m[f"proc{p}_node"](torch.cat([h, agg], dim=1))
            return m["dec"](h)

    return Net()


def export(net, meta: dict | None = None) -> DrapeModel:
    """The numpy model with the torch network's weights."""
    w = {k: v.detach().cpu().numpy() for k, v in net.named_buffers()}
    for name, mlp in net.mlps.items():
        for i, layer in enumerate(mlp.lin):
            w[f"{name}.{i}.w"] = layer.weight.detach().cpu().numpy().T.copy()  # numpy computes x @ w
            w[f"{name}.{i}.b"] = layer.bias.detach().cpu().numpy()
        if mlp.ln is not None:
            w[f"{name}.ln.g"] = mlp.ln.weight.detach().cpu().numpy()
            w[f"{name}.ln.b"] = mlp.ln.bias.detach().cpu().numpy()
    return DrapeModel(net.config, w, meta)


# -- training ------------------------------------------------------------------------------------
def split(paths: list[str], val_fraction: float) -> tuple[list[str], list[str]]:
    """Every n-th sample is held out for checking, so the split never changes as a dataset grows."""
    if val_fraction <= 0 or len(paths) < 2:
        return paths, []
    every = max(2, int(round(1.0 / val_fraction)))
    return [p for i, p in enumerate(paths) if i % every], [p for i, p in enumerate(paths) if not i % every]


def rollout_error(model: DrapeModel, samples: list[Sample]) -> dict:
    """How far the full multi-step drape lands from ZOZO's settled garment (with and without clean-up)."""
    if not samples:
        return {}
    raw, clean, gaps, ms = [], [], [], []
    for s in samples:
        t = time.perf_counter()
        x = model.drape(s.graph, s.body, s.layout, clean=False)
        xc = model.drape(s.graph, s.body, s.layout, clean=True)
        ms.append((time.perf_counter() - t) * 500)  # two drapes were timed
        target = s.snapshots[-1]
        raw.append(np.linalg.norm(x - target, axis=1).mean())
        clean.append(np.linalg.norm(xc - target, axis=1).mean())
        if len(s.graph.seams):
            gaps.append(np.linalg.norm(xc[s.graph.seams[:, 0]] - xc[s.graph.seams[:, 1]], axis=1).max())
    return {"mean_error_mm": float(np.mean(raw) * 1e3), "mean_error_clean_mm": float(np.mean(clean) * 1e3),
            "seam_gap_mm": float(np.max(gaps) * 1e3) if gaps else 0.0, "ms_per_drape": float(np.mean(ms)),
            "samples": len(samples)}  # fmt: skip


def train(data: str | list[str], out: str, config: Config | None = None, opts: TrainOptions | None = None,
          log=print) -> dict:  # fmt: skip
    """Train on the samples in folder ``data`` (or a list of sample files); write the weights to ``out``.

    A checkpoint (``out`` + ``.ckpt``) is saved as it goes; run again with the same arguments to resume.
    """
    torch = _torch()
    config = config or Config()
    opts = opts or TrainOptions()
    paths = list_samples(data) if isinstance(data, str) else list(data)
    if not paths:
        raise SystemExit(f"no usable samples in {data}")
    train_p, val_p = split(paths, opts.val_fraction)
    samples = [Sample.load(p) for p in train_p]
    val = [Sample.load(p) for p in val_p]
    steps = len(samples[0].snapshots)
    if any(len(s.snapshots) != steps for s in samples + val):
        raise SystemExit("every sample needs the same number of snapshots")
    config.steps = steps
    rng = np.random.default_rng(opts.seed)
    torch.manual_seed(opts.seed)
    device = opts.device or ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = f"{out}.ckpt"
    stats = statistics(samples, steps, rng)
    net = build_torch(config, stats).to(device)
    optim = torch.optim.AdamW(net.parameters(), lr=opts.lr, weight_decay=1e-5)
    start, history = 0, []
    if os.path.exists(ckpt):
        state = torch.load(ckpt, map_location=device, weights_only=False)
        if state.get("config") == asdict(config):
            net.load_state_dict(state["net"])
            optim.load_state_dict(state["optim"])
            start, history = state["iteration"], state.get("history", [])
            log(f"resuming from iteration {start}")

    def lr_at(i: int) -> float:  # cosine from lr to lr_end
        return opts.lr_end + 0.5 * (opts.lr - opts.lr_end) * (1 + math.cos(math.pi * min(1.0, i / max(1, opts.iterations))))

    def batch(pool: list[Sample], noise: float) -> dict:
        ex, n = [], 0
        while n < opts.batch_vertices or not ex:
            s = pool[int(rng.integers(len(pool)))]
            e = make_example(s, int(rng.integers(steps)), steps, noise, rng)
            ex.append(e)
            n += len(e["nodes"])
        b = collate(ex)
        t = {k: torch.as_tensor(v).to(device) for k, v in b.items()}
        t["senders"], t["receivers"] = t["senders"].long(), t["receivers"].long()
        return t

    def loss_of(b):
        pred = net(b["nodes"], b["edges"], b["senders"], b["receivers"])
        goal = (b["target"] - net.out_mean) / net.out_std
        return ((pred - goal) ** 2).mean()

    t0, run = time.time(), []
    net.train()
    for i in range(start, opts.iterations):
        for grp in optim.param_groups:
            grp["lr"] = lr_at(i)
        loss = loss_of(batch(samples, opts.noise))
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optim.step()
        run.append(loss.item())
        if (i + 1) % opts.log_every == 0 or i + 1 == opts.iterations:
            entry = {"iteration": i + 1, "loss": float(np.mean(run)), "seconds": round(time.time() - t0, 1)}
            if val:
                with torch.no_grad():
                    net.eval()
                    entry["val_loss"] = float(loss_of(batch(val, 0.0)))
                    net.train()
            history.append(entry)
            run = []
            log(json.dumps(entry))
        if (i + 1) % opts.checkpoint_every == 0:
            torch.save({"net": net.state_dict(), "optim": optim.state_dict(), "iteration": i + 1, "config": asdict(config),
                        "history": history}, ckpt)  # fmt: skip
    net.eval()
    meta = {"trained_on": len(samples), "held_out": len(val), "iterations": opts.iterations, "options": asdict(opts),
            "history": history[-20:], "date": time.strftime("%Y-%m-%d"), "torch": torch.__version__}  # fmt: skip
    model = export(net, meta)
    model.meta["validation"] = rollout_error(model, val[:32])
    model.save(out)
    log(f"saved {out} ({model.size_bytes / 1e6:.2f} MB of weights); held-out drape: {json.dumps(model.meta['validation'])}")
    return model.meta

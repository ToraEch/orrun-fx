# SPDX-License-Identifier: GPL-3.0-or-later
"""The drape network in plain numpy, the step-by-step drape, and a quick clean-up pass.

The network is a mesh graph network: small MLPs encode every vertex and edge, a few rounds of message
passing spread information along the cloth (and across seams), and a decoder gives each vertex its next
move. A drape is a few such steps from the pattern laid around the body to the sewn, settled garment,
the same steps the training samples were cut into. A short clean-up then closes seams, keeps the cloth
outside the body and limits stretch, so a preview never shows a garment through the body.

The weights file is a numpy ``.npz`` (format ``orrun-drape``): no PyTorch at run time.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .features import EDGE_DIM, NODE_DIM, edge_features, node_features
from .graph import MESH, SEAM, BodyCloud, ClothGraph

FORMAT = "orrun-drape"
FORMAT_VERSION = 1
LN_EPS = 1e-5
ENV_WEIGHTS = "ORRUNFX_DRAPE_WEIGHTS"


def _silu(x: np.ndarray) -> np.ndarray:
    """x * sigmoid(x), in place on a temporary (numpy's exp is the fastest route; overflow gives -0)."""
    with np.errstate(over="ignore"):
        t = np.negative(x)
        np.exp(t, out=t)
        t += 1.0
        return np.divide(x, t, out=t)


@dataclass
class Config:
    latent: int = 64
    hidden: int = 64
    layers: int = 2  # hidden layers per MLP
    passes: int = 8  # message-passing rounds per step
    steps: int = 8  # steps per drape (the samples' snapshot count minus one)
    node_dim: int = NODE_DIM
    edge_dim: int = EDGE_DIM

    def mlp_names(self) -> list[tuple[str, int, int, bool]]:
        """(name, inputs, outputs, layer norm) for every MLP, in the order the network runs them."""
        d = self.latent
        out = [("enc_node", self.node_dim, d, True), ("enc_edge", self.edge_dim, d, True)]
        for p in range(self.passes):
            out += [(f"proc{p}_edge", 3 * d, d, True), (f"proc{p}_node", 2 * d, d, True)]
        out.append(("dec", d, 3, False))
        return out


class DrapeModel:
    """A trained drape network, loaded from its weights file."""

    def __init__(self, config: Config, weights: dict[str, np.ndarray], meta: dict | None = None):
        self.config = config
        self.w = {k: np.asarray(v, np.float32) for k, v in weights.items()}
        self.meta = meta or {}
        missing = [k for k in self.expected_keys() if k not in self.w]
        if missing:
            raise ValueError(f"weights file lacks {missing[:4]}{' ...' if len(missing) > 4 else ''}")

    def expected_keys(self) -> list[str]:
        keys = ["node_mean", "node_std", "edge_mean", "edge_std", "out_mean", "out_std"]
        for name, _, _, ln in self.config.mlp_names():
            keys += [f"{name}.{i}.{p}" for i in range(self.config.layers + 1) for p in ("w", "b")]
            if ln:
                keys += [f"{name}.ln.g", f"{name}.ln.b"]
        return keys

    # -- file ------------------------------------------------------------------------------------
    @classmethod
    def load(cls, path: str | os.PathLike) -> DrapeModel:
        with np.load(path, allow_pickle=False) as z:
            head = json.loads(str(z["config"]))
            if head.pop("format", None) != FORMAT:
                raise ValueError(f"{path} is not an Orrun drape weights file")
            if head.pop("version", None) != FORMAT_VERSION:
                raise ValueError(f"{path}: unsupported drape weights version")
            meta = json.loads(str(z["meta"])) if "meta" in z else {}
            weights = {k: z[k] for k in z.files if k not in ("config", "meta")}
        return cls(Config(**head), weights, meta)

    def save(self, path: str | os.PathLike) -> None:
        head = {"format": FORMAT, "version": FORMAT_VERSION, **self.config.__dict__}
        np.savez_compressed(path, config=np.array(json.dumps(head)), meta=np.array(json.dumps(self.meta)), **self.w)

    @property
    def size_bytes(self) -> int:
        return int(sum(v.nbytes for v in self.w.values()))

    # -- network ----------------------------------------------------------------------------------
    def _mlp(self, name: str, x: np.ndarray, start: int = 0) -> np.ndarray:
        """Run MLP ``name``; ``start`` = 1 when ``x`` already is its first layer's output (before activation)."""
        n = self.config.layers + 1
        for i in range(n):
            if i >= start:
                x = x @ self.w[f"{name}.{i}.w"] + self.w[f"{name}.{i}.b"]
            if i < n - 1:
                x = _silu(x)
        g = self.w.get(f"{name}.ln.g")
        if g is not None:
            x -= x.mean(axis=1, keepdims=True)
            scale = 1.0 / np.sqrt(np.einsum("ij,ij->i", x, x) / x.shape[1] + LN_EPS)
            x *= scale[:, None]
            x *= g
            x += self.w[f"{name}.ln.b"]
        return x

    def forward(self, nodes: np.ndarray, edges: np.ndarray, senders: np.ndarray, receivers: np.ndarray,
                gather: sparse.csr_matrix | None = None) -> np.ndarray:  # fmt: skip
        """Raw network: features in, each vertex's move out [m]."""
        w = self.w
        h = self._mlp("enc_node", (nodes - w["node_mean"]) / w["node_std"])
        e = self._mlp("enc_edge", (edges - w["edge_mean"]) / w["edge_std"])
        if gather is None:
            gather = incidence(receivers, len(nodes), len(senders))
        d = self.config.latent
        for p in range(self.config.passes):
            # first edge layer on [e, h_sender, h_receiver], with the vertex parts applied per vertex before
            # gathering (vertices are ~10x fewer than edges): the same sum, far fewer multiplications
            name = f"proc{p}_edge"
            w0 = w[f"{name}.0.w"]
            first = e @ w0[:d] + (h @ w0[d : 2 * d])[senders] + (h @ w0[2 * d :])[receivers] + w[f"{name}.0.b"]
            e = e + self._mlp(name, first, start=1)
            h = h + self._mlp(f"proc{p}_node", np.concatenate([h, gather @ e], axis=1))
        return self._mlp("dec", h) * w["out_std"] + w["out_mean"]

    def step(self, g: ClothGraph, body: BodyCloud, x: np.ndarray, x_prev: np.ndarray | None, phase: float,
             gather: sparse.csr_matrix | None = None) -> np.ndarray:  # fmt: skip
        nf = node_features(g, body, x, x_prev, phase)
        ef = edge_features(g, x)
        return self.forward(nf, ef, g.edges[:, 0], g.edges[:, 1], gather).astype(np.float64)

    def drape(self, g: ClothGraph, body: BodyCloud, x0: np.ndarray, steps: int | None = None, clean: bool = True,
              trajectory: bool = False):  # fmt: skip
        """From the start layout ``x0`` to the draped garment. ``trajectory`` also returns every step."""
        k = steps or self.config.steps
        gather = incidence(g.edges[:, 1], g.n, len(g.edges))
        x, prev, traj = np.asarray(x0, np.float64).copy(), None, []
        for i in range(k):
            dx = self.step(g, body, x, prev, i / self.config.steps, gather)
            prev, x = x, x + dx
            if trajectory:
                traj.append(x.copy())
        if clean:
            x = cleanup(g, body, x)
        return (x, traj) if trajectory else x


def incidence(receivers: np.ndarray, n_nodes: int, n_edges: int) -> sparse.csr_matrix:
    """Sum of incoming edge messages per vertex, as a sparse matrix (much faster than np.add.at)."""
    return sparse.csr_matrix((np.ones(n_edges, np.float32), (receivers, np.arange(n_edges))), shape=(n_nodes, n_edges))


# -- clean-up -------------------------------------------------------------------------------------
def cleanup(g: ClothGraph, body: BodyCloud, x: np.ndarray, iterations: int = 20, stretch: float = 0.03,
            margin: float | None = None) -> np.ndarray:  # fmt: skip
    """A few constraint passes (position-based): sewn pairs meet, mesh edges stretch at most ``stretch``,
    and every vertex stays ``margin`` outside the body (default: half the cloth's thickness plus 1 mm).

    It only nudges: a good prediction comes out almost unchanged, a slightly wrong one loses the faults a
    viewer would notice first (open seams, cloth inside the body).
    """
    x = np.asarray(x, np.float64).copy()
    if margin is None:
        margin = 0.0005 * g.material[:, 3].astype(np.float64) + 0.001  # thickness is stored in mm
    margin = np.broadcast_to(np.asarray(margin, np.float64), (g.n,))
    one_way = g.edges[:, 0] < g.edges[:, 1]
    mesh = one_way & (g.kind == MESH)
    seam = one_way & (g.kind == SEAM)
    ms, mr, rest = g.edges[mesh, 0], g.edges[mesh, 1], g.rest_len[mesh]
    ss, sr = g.edges[seam, 0], g.edges[seam, 1]
    deg = np.bincount(np.concatenate([ms, mr]), minlength=g.n).astype(np.float64)[:, None]
    for _ in range(iterations):
        if len(ss):
            mid = 0.5 * (x[ss] + x[sr])
            x[ss], x[sr] = mid, mid
        if len(ms):
            d = x[mr] - x[ms]
            length = np.linalg.norm(d, axis=1)
            over = np.maximum(length - rest * (1.0 + stretch), 0.0)
            corr = (0.5 * over / np.maximum(length, 1e-12))[:, None] * d
            push = np.zeros_like(x)
            np.add.at(push, ms, corr)
            np.add.at(push, mr, -corr)
            x += push / np.maximum(deg, 1.0)
        _, n, sd = body.nearest(x)
        inside = sd < margin
        if inside.any():
            x[inside] += (margin[inside] - sd[inside])[:, None] * n[inside]
    return x


# -- shipped weights --------------------------------------------------------------------------------
def find_weights() -> str | None:
    """The drape weights the app uses: ``ORRUNFX_DRAPE_WEIGHTS``, else the copy installed with Orrun FX."""
    env = os.environ.get(ENV_WEIGHTS)
    if env and os.path.isfile(env):
        return env
    here = os.path.join(os.path.dirname(__file__), "weights", "drape.npz")
    return here if os.path.isfile(here) else None

# SPDX-License-Identifier: GPL-3.0-or-later
"""Moves colliders and forces between solvers at sync points."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .interfaces import ColliderConsumer, ColliderProvider, ForceEmitter, ForceReceiver


class CouplingMode(str, Enum):
    ONE_WAY = "one_way"  # source pushes target; target does not push back
    LAGGED = "lagged"  # two-way; source feels target's reaction one sync step late
    STRONG = "strong"  # two-way, iterated to balance; interface only in phase 1


@dataclass(frozen=True)
class CouplingRule:
    source: str  # solver providing colliders (e.g. "rigid")
    target: str  # solver receiving them (e.g. "fluid")
    mode: CouplingMode = CouplingMode.LAGGED

    @classmethod
    def from_dict(cls, d: dict) -> CouplingRule:
        return cls(d["source"], d["target"], CouplingMode(d.get("mode", "lagged")))


class Coupler:
    def __init__(self, solvers: dict, rules: list[CouplingRule]):
        self.solvers = solvers
        self.rules = list(rules)
        for r in self.rules:
            if r.mode is CouplingMode.STRONG:
                raise NotImplementedError("strong two-way coupling is planned for a later phase")
            src, dst = self._get(r.source), self._get(r.target)
            if not isinstance(src, ColliderProvider) or not isinstance(dst, ColliderConsumer):
                raise TypeError(f"{r.source} -> {r.target}: solvers do not support collider exchange")
            if r.mode is CouplingMode.LAGGED and not (
                isinstance(dst, ForceEmitter) and isinstance(src, ForceReceiver)
            ):
                raise TypeError(f"{r.source} <-> {r.target}: solvers do not support force exchange")

    def _get(self, name: str):
        try:
            return self.solvers[name]
        except KeyError:
            raise KeyError(f"coupling names unknown solver {name!r}") from None

    def push_colliders(self) -> None:
        """Before the substeps: each target gets the latest colliders of its sources."""
        for r in self.rules:
            cols = self.solvers[r.source].colliders()
            if cols is not None:
                self.solvers[r.target].set_colliders(r.source, cols)

    def pull_forces(self) -> None:
        """After the substeps: two-way sources receive the reactions, applied next sync step."""
        for r in self.rules:
            if r.mode is CouplingMode.LAGGED:
                batch = self.solvers[r.target].reaction_forces(r.source)
                if batch is not None:
                    self.solvers[r.source].apply_forces(batch)

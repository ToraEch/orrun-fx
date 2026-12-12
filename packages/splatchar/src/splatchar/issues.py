# SPDX-License-Identifier: GPL-3.0-or-later
"""The structured issue every check returns, so agents and people read the same list."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class Issue:
    code: str  # stable, e.g. "dof_unactuated"
    severity: str  # "error" or "warning"
    path: str  # prim path or muscle/joint name
    message: str  # one sentence a person can act on

    def to_dict(self) -> dict:
        return asdict(self)

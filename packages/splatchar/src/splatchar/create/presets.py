# SPDX-License-Identifier: GPL-3.0-or-later
"""Body and face presets: named slider values (sigmas) kept as data.

The bundled presets are ``data/create/presets.json``. Users add their own in a JSON file with the
same layout (``save_preset``); listing merges both, a user preset overriding a bundled one with
the same id."""

from __future__ import annotations

import json
from importlib import resources
from pathlib import Path


def _bundled() -> list[dict]:
    return json.loads(resources.files("splatchar").joinpath("data/create/presets.json").read_text())["presets"]


def _user(path: str | Path | None) -> list[dict]:
    if not path or not Path(path).is_file():
        return []
    return json.loads(Path(path).read_text()).get("presets", [])


def list_presets(user_file: str | Path | None = None, panel: str = "") -> list[dict]:
    """Bundled and user presets (user ones marked ``"user": true``), optionally only one panel's."""
    out: dict[str, dict] = {p["id"]: {**p, "user": False} for p in _bundled()}
    for p in _user(user_file):
        out[p["id"]] = {**p, "user": True}
    return [p for p in out.values() if not panel or p.get("panel") == panel]


def get_preset(pid: str, user_file: str | Path | None = None) -> dict:
    for p in list_presets(user_file):
        if p["id"] == pid:
            return p
    raise ValueError(f"no preset {pid!r}; known: {[p['id'] for p in list_presets(user_file)]}")


def preset_targets(preset: dict, current: dict[str, float], amount: float = 1.0) -> dict[str, float]:
    """Slider targets for applying a preset partway: current + amount * (preset - current)."""
    a = float(amount)
    if not 0.0 <= a <= 1.0:
        raise ValueError("amount must be between 0 and 1")
    return {k: current[k] + a * (float(v) - current[k]) for k, v in preset["sliders"].items()}


def save_preset(user_file: str | Path, pid: str, label: str, panel: str, sliders: dict[str, float]) -> dict:
    """Add or replace a user preset in ``user_file`` (created when missing)."""
    if not pid or not pid.replace("_", "").isalnum():
        raise ValueError("preset id must be letters, digits and underscores")
    if panel not in ("body", "face"):
        raise ValueError("panel must be 'body' or 'face'")
    path = Path(user_file)
    data = json.loads(path.read_text()) if path.is_file() else {"presets": []}
    entry = {
        "id": pid,
        "label": label or pid.replace("_", " ").capitalize(),
        "panel": panel,
        "sliders": {k: round(float(v), 4) for k, v in sliders.items()},
    }
    data["presets"] = [p for p in data.get("presets", []) if p["id"] != pid] + [entry]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))
    return entry

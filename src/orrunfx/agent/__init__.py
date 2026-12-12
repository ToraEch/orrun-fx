# SPDX-License-Identifier: GPL-3.0-or-later
"""The agent skill: a guide for any AI agent driving orrun-fx, shipped with the app.

The same text is served by the MCP server (resource ``orrunfx://skill``), installed as a
Claude or Hermes skill (``orrunfx-skill install``), and kept current: the reference half is
generated from the command API and the node registry, and tests check the hand-written half
against them.
"""

from __future__ import annotations

import inspect
from importlib import resources

from .. import __version__
from ..character.commands import CHAR_GROUPS

NAME = "orrun-fx"
DESCRIPTION = ("Drive the orrun-fx simulation engine through its MCP tools: build scenes from nodes, couple "
               "rigid bodies and fluids, run frames and read results. Use when working with orrun-fx scenes, "
               "nodes or simulations.")

# Tool groups for clients that want to load fewer tools at once (small context windows). This is a loading
# option only: every group together is the full API, and the full API is the default.
GROUPS: dict[str, tuple[str, ...]] = {
    "scene": ("new_scene", "list_presets", "describe_presets", "describe_scene", "set_settings", "set_tank",
              "create_object", "delete_object", "get_object", "set_param", "get_param", "translate_object",
              "set_coupling", "remove_coupling", "describe_params", "save_scene", "load_scene"),
    "nodes": ("describe_node_types", "describe_graph", "graph_status", "create_node", "delete_node", "get_node",
              "set_node_param", "connect", "disconnect", "set_node_layout", "set_node_flag", "get_node_status"),
    "geometry": ("describe_geometry", "get_geometry"),
    "animation": ("set_keyframe", "delete_keyframe", "set_keyframes", "set_expression", "clear_animation",
                  "get_animation", "evaluate_param", "sample_channel"),
    "cloth": ("plan_outfit", "dress", "import_character", "attach", "detach", "list_materials"),
    "destruction": ("add_joint", "remove_joint", "list_joints", "import_sim_ready", "destruction_sound"),
    "run": ("build", "step", "reset", "get_scene_stats", "sim_health"),
    "cache": ("start_recording", "export_cache"),
    "gas": ("list_pyro_presets", "create_pyro", "export_gas_vdb", "export_gas_sequence"),
    "history": ("undo", "redo", "get_history"),
    "images": ("capture_view", "scene_image", "contact_sheet", "compare_images", "graph_image"),
    "markers": ("add_marker", "remove_marker", "list_markers"),
    "sound": ("list_sound_materials", "object_modes", "render_sound", "panel_modes", "strike_panel", "crumple_sound"),
    "acoustics": ("acoustics_status", "acoustics_fetch_steam_audio", "acoustics_load", "acoustics_export_blend",
                  "acoustics_box", "acoustics_add_box", "acoustics_place", "acoustics_remove",
                  "acoustics_set_material", "acoustics_materials", "acoustics_estimate", "acoustics_bake",
                  "acoustics_convolve"),
    "foley": ("foley_spot", "foley_render", "foley_build_dataset", "foley_train_plan"),
    "voice": ("voice_fx", "voice_clean", "voice_profiles", "voice_lines", "voice_design_reference", "voice_a2f_importer"),
    "assembly": ("assembly_new", "assembly_elements", "assembly_render", "assembly_change", "assembly_edit", "assembly_undo"),
    # anatomical characters (packages/splatchar): body, look (appearance, painting) and field modeling
    **CHAR_GROUPS,
}  # fmt: skip


def guide() -> str:
    return resources.files(__package__).joinpath("guide.md").read_text(encoding="utf-8")


def _signature(method) -> str:
    parts = []
    for p in inspect.signature(method).parameters.values():
        if p.kind is p.VAR_KEYWORD:
            parts.append("params={...}")
        elif p.default is p.empty:
            parts.append(p.name)
        else:
            parts.append(f"{p.name}={p.default!r}")
    return ", ".join(parts)


def reference() -> str:
    """Every tool (by group) and every node type, from the code."""
    from ..core.commands import PRESETS, Engine
    from ..core.nodegraph import NODE_TYPES

    out = ["# Reference", "", f"Generated from orrun-fx {__version__}.", "", "## Tools", ""]
    for group, names in GROUPS.items():
        out += [f"### {group}", ""]
        for n in names:
            m = getattr(Engine, n)
            doc = " ".join((inspect.getdoc(m) or "").split())
            out.append(f"- `{n}({_signature(m)})`" + (f": {doc}" if doc else ""))
        out.append("")
    out += ["## Node types", ""]
    for t in NODE_TYPES.values():
        ins = ", ".join(f"{s.name} ({s.type}{', many' if s.multi else ''})" for s in t.inputs) or "none"
        outs = ", ".join(f"{s.name} ({s.type})" for s in t.outputs) or "none"
        out += [f"### {t.label} (`{t.name}`)", "", t.help, "", f"- Inputs: {ins}", f"- Outputs: {outs}"]
        for k, spec in t.params.items():
            lim = f"{_num(spec.min)} to {_num(spec.max)}"
            unit = f" {spec.unit}" if spec.unit else ""
            kind = "x, y, z" if spec.vector else ("whole number" if spec.integer else "number")
            if spec.choices:
                kind, lim, unit = "one of " + ", ".join(spec.choices), "", ""
            elif spec.text:
                kind, lim, unit = "text", "", ""
            elif spec.toggle:
                kind, lim, unit = "true or false", "", ""
            rng = f"{kind}, {lim}{unit}" if lim else kind
            out.append(f"- `{k}` ({rng}, default {_plain(t.defaults[k])}): {spec.label}"
                       + (f". {spec.help}" if spec.help else ""))
        out.append("")
    out += ["## Presets", ""] + [f"- `{k}`: {p.description}" for k, p in PRESETS.items()]
    return "\n".join(out) + "\n"


def _num(v: float) -> str:
    return "any" if abs(v) == float("inf") else f"{v:g}"


def _plain(v):
    return list(v) if isinstance(v, tuple) else v


def skill_md() -> str:
    """The skill as a SKILL.md file (agentskills.io format, read by Claude and Hermes)."""
    head = f"---\nname: {NAME}\ndescription: {DESCRIPTION}\n---\n\n"
    return head + guide().rstrip() + "\n\n" + reference()

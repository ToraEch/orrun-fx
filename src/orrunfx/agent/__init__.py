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
    "scene": ("api_info", "new_scene", "list_presets", "describe_presets", "describe_scene", "set_settings", "set_tank",
              "create_object", "delete_object", "get_object", "set_param", "get_param", "translate_object",
              "set_coupling", "remove_coupling", "describe_params", "save_scene", "load_scene"),
    "nodes": ("describe_node_types", "describe_graph", "graph_status", "profile_graph", "node_cache_info",
              "clear_node_cache", "create_node", "delete_node", "get_node",
              "set_node_param", "connect", "disconnect", "set_node_layout", "set_node_flag", "get_node_status",
              "get_handles", "move_handle", "upgrade_node"),
    "network": ("copy_nodes", "paste_nodes", "delete_nodes", "insert_node", "create_wired_node", "swap_node",
                "set_wire_dots", "set_network_box", "delete_network_box", "set_sticky_note", "delete_sticky_note",
                "move_network_items"),
    "assets": ("create_asset", "explode_asset", "list_assets", "describe_asset", "install_asset", "save_asset",
               "look_inside_asset", "edit_asset", "finish_asset_edit"),
    "subnets": ("create_subnet", "explode_subnet", "set_subnet", "move_to_subnet", "promote_param", "set_promoted",
                "unpromote_param", "describe_subnet", "node_help", "add_node_example"),
    "zones": ("create_zone", "describe_zone", "bake_node", "clear_node_bake"),
    "geometry": ("describe_geometry", "get_geometry"),
    "animation": ("set_keyframe", "delete_keyframe", "set_keyframes", "set_expression", "clear_animation",
                  "get_animation", "evaluate_param", "sample_channel"),
    "cloth": ("plan_outfit", "dress", "import_character", "attach", "drag", "detach", "list_materials"),
    "pattern": ("describe_pattern", "add_panel", "remove_panel", "set_panel", "duplicate_panel", "transform_panel",
                "move_pattern_points", "set_pattern_point", "insert_pattern_point", "delete_pattern_point",
                "set_edge_curve", "bend_edge", "add_dart", "add_hole", "add_fold", "add_notch", "remove_pattern_item",
                "add_seam", "remove_seam", "flip_seam", "arrangement_points", "arrange_panel", "set_edge_length",
                "list_stitch_styles", "set_seam_stitch", "list_fastener_styles", "add_fastener", "set_fastener",
                "remove_fastener", "add_tack", "remove_tack", "rip_seam", "remove_fray", "pinch", "add_size", "set_size", "remove_size", "place_hardware",
                "pattern_image", "auto_sew", "trace_pattern"),
    "hair": ("groom_stroke", "groom_clear", "export_hair", "export_hair_splats", "bake_hair_hull"),
    "destruction": ("add_joint", "remove_joint", "list_joints", "import_sim_ready", "field_to_physical", "field_to_hardware",
                    "destruction_sound"),
    "fields": ("field_shoot", "field_cut", "field_dent", "field_scorch", "field_damage_list", "field_damage_remove",
               "field_damage_from_sim", "field_pull", "field_bevel", "field_slot", "field_loopcut",
               "field_shapes", "field_reorder", "field_draw_cut",
               "field_plug", "field_plugs", "field_repeat", "field_bevel_edge",
               "field_panel_line", "field_torch", "field_melt_report", "field_jet", "field_acid",
               "field_pour", "field_heat_from_sim", "field_harden_from_sim", "field_collider", "field_grow"),
    "bricks": ("bricks_from_field", "brick_edit", "brick_stroke", "brick_info", "list_bricks", "remove_bricks"),
    "paint": ("paint_layers", "paint_add_layer", "paint_set_layer", "paint_remove_layer", "paint_add_mask",
              "paint_smart_material", "paint_stroke", "paint_project_image"),
    "compose": ("describe_composition", "add_sublayer", "remove_sublayer", "add_reference", "set_reference",
                "remove_reference", "set_brick_frames", "bake_brick_frames", "export_usd_layers"),
    "edit": ("field_pick", "field_select", "field_features", "field_edit_op", "field_edit_ops", "field_edit_set",
             "field_edit_repair", "field_edit_key", "field_edit_expand", "field_edit_collapse", "field_measure",
             "field_to_cage", "field_cage_import", "field_import", "field_export", "field_import_scan",
             "field_skin_adjust"),
    "sculpt": ("sculpt_stroke", "sculpt_layers", "sculpt_layer_add", "sculpt_layer_set", "sculpt_body"),
    "rig": ("rig_add", "rig_body", "rig_joint", "rig_joint_set", "rig_joint_remove", "rig_snap", "rig_pose_set",
            "rig_key", "rig_clear", "rig_mode", "rig_rocks", "rig_report", "rig_export", "rig_medial", "rig_bone",
            "rig_chain", "rig_bone_remove", "rig_bone_mirror", "rig_bind", "rig_bind_auto", "rig_ik", "rig_ik_fk",
            "rig_soft", "rig_weights", "rig_weight_paint", "rig_weight_transfer", "rig_weight_probe"),
    "run": ("build", "step", "reset", "get_scene_stats", "sim_health"),
    "cache": ("start_recording", "bake", "export_cache"),
    "gas": ("list_pyro_presets", "create_pyro", "export_gas_vdb", "export_gas_sequence", "export_baked_gas"),
    "history": ("undo", "redo", "get_history"),
    "code": ("search_api", "api_docs", "run_script"),  # code mode: find commands, run a script as one undo step
    "images": ("dump_ui", "capture_view", "scene_image", "contact_sheet", "compare_images", "graph_image"),
    "render": ("get_render_settings", "set_render_settings", "render_final"),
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

    from ..core.api import API_VERSION, DEPRECATED, deprecation_note

    out = ["# Reference", "", f"Generated from orrun-fx {__version__}, command API {API_VERSION}.", ""]
    if DEPRECATED:
        out += ["## Deprecated tools", "", "Still work, but stop using them; each is removed in the version named.", ""]
        out += [f"- `{n}`: {deprecation_note(n).strip()}" for n in sorted(DEPRECATED)] + [""]
    out += ["## Tools", ""]
    for group, names in GROUPS.items():
        out += [f"### {group}", ""]
        for n in names:
            m = getattr(Engine, n)
            doc = deprecation_note(n) + " ".join((inspect.getdoc(m) or "").split())
            out.append(f"- `{n}({_signature(m)})`" + (f": {doc}" if doc else ""))
        out.append("")
    out += ["## Node types", ""]
    from ..core import node_help

    for t in NODE_TYPES.values():
        out += node_help.markdown(node_help.card(t.name))  # the editor's help card (F1), same source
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


def code_guide() -> str:
    return resources.files("orrunfx.agent").joinpath("code_mode.md").read_text(encoding="utf-8")


def code_skill_md() -> str:
    """The code-mode skill (orrunfx-mcp --code-mode): how to search the API and write scripts, with recipes.
    No generated reference: search_api and api_docs serve it on demand."""
    head = (f"---\nname: {NAME}-code-mode\ndescription: Drive orrun-fx by writing Python scripts against its command "
            "API (search_api, api_docs, run_script). Use when the orrun-fx MCP server runs in code mode.\n---\n\n")
    return head + code_guide().rstrip() + "\n"


def skill_md() -> str:
    """The skill as a SKILL.md file (agentskills.io format, read by Claude and Hermes)."""
    head = f"---\nname: {NAME}\ndescription: {DESCRIPTION}\n---\n\n"
    return head + guide().rstrip() + "\n\n" + reference()

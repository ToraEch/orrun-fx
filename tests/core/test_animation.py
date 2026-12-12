# SPDX-License-Identifier: GPL-3.0-or-later
"""Keyframes, expressions and channel references on node parameters."""

import math

import pytest

from orrunfx.core import animation as A
from orrunfx.core import nodegraph as G
from orrunfx.core.commands import COMMANDS, CommandError, Engine


# -- keyframe curves ---------------------------------------------------------------------------------
def test_interpolations():
    k = [[0, 0.0, "linear"], [10, 1.0, "constant"], [20, 0.0, "smooth"], [30, 1.0, "ease"], [40, 0.0, "smooth"]]
    assert A.evaluate_keys(k, -5) == 0.0 and A.evaluate_keys(k, 99) == 0.0  # holds outside
    assert A.evaluate_keys(k, 5) == pytest.approx(0.5)
    assert A.evaluate_keys(k, 15) == 1.0
    assert A.evaluate_keys(k, 35) == pytest.approx(0.5)  # ease: symmetric, flat at both keys
    assert A.evaluate_keys(k, 10) == 1.0 and A.evaluate_keys(k, 20) == 0.0


def test_smooth_never_overshoots_its_keys():
    k = [[0, 0.0, "smooth"], [10, 1.0, "smooth"], [11, 1.0, "smooth"], [20, 5.0, "smooth"], [30, 5.2, "smooth"]]
    for i in range(301):
        f = i / 10
        v = A.evaluate_keys(k, f)
        j = max(n for n in range(len(k)) if k[n][0] <= f) if f < 30 else len(k) - 1
        if j < len(k) - 1:
            lo, hi = sorted((k[j][1], k[j + 1][1]))
            assert lo - 1e-9 <= v <= hi + 1e-9, f"overshoot at frame {f}: {v}"


def test_set_key_replaces_same_frame_and_checks_input():
    keys = A.set_key([], 5, 1.0)
    keys = A.set_key(keys, 0, 0.0, "linear")
    keys = A.set_key(keys, 5, 2.0)
    assert keys == [[0, 0.0, "linear"], [5, 2.0, "smooth"]]
    with pytest.raises(A.AnimationError):
        A.set_key(keys, 1, math.nan)
    with pytest.raises(A.AnimationError):
        A.set_key(keys, 1, 1.0, "bounce")
    with pytest.raises(A.AnimationError, match="two keyframes"):
        A.check_keys([[1, 0, "linear"], [1, 2, "linear"]])


# -- expressions ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("text,want", [
    ("1 + 2 * 3", 7), ("F * 2", 20), ("T", 10 / 24), ("value * 2", 3.0), ("fit(F, 0, 20, 0, 1)", 0.5),
    ("clamp(F, 0, 5)", 5), ("1 if F > 5 else 0", 1), ("max(1, 2, 3)", 3), ("sin(pi / 2)", 1.0),
    ("smoothstep(0, 20, F)", 0.5), ("-F % 3", 2), ("2 ** 3", 8), ("F > 5 and F < 20", 1.0),
])  # fmt: skip
def test_expressions_evaluate(text, want):
    v = A.parse(text).evaluate({"F": 10.0, "T": 10 / 24, "FPS": 24.0, "value": 1.5}, lambda r: 0.0)
    assert v == pytest.approx(want)


@pytest.mark.parametrize("text", [
    "__import__('os')", "open('x')", "(1).real", "[1, 2]", "x", "lambda: 1", "F; 1", "a := 1", "'s'",
    "exec('1')", "{}", "F[0]", "ch(F)", "ch('a', 'b')", "sin(x=1)", "",
])  # fmt: skip
def test_expressions_refuse_anything_but_math(text):
    with pytest.raises(A.AnimationError):
        A.parse(text).evaluate({"F": 0, "T": 0, "FPS": 24, "value": 0}, lambda r: 0.0)


def test_expression_runtime_errors_say_which_frame():
    with pytest.raises(A.AnimationError, match="frame 0"):
        A.parse("1 / F").evaluate({"F": 0.0, "T": 0.0, "FPS": 24.0, "value": 0.0}, lambda r: 0.0)
    with pytest.raises(A.AnimationError, match="too large"):
        A.parse("2 ** 99999").evaluate({"F": 0.0, "T": 0.0, "FPS": 24.0, "value": 0.0}, lambda r: 0.0)


def test_noise_and_rand_are_repeatable_and_bounded():
    assert A._noise(3.7) == A._noise(3.7) and A._rand(5) == A._rand(5)
    vals = [A._noise(i * 0.13) for i in range(500)]
    assert all(-1 <= v <= 1 for v in vals) and max(vals) - min(vals) > 0.5
    assert A._noise(4.0) == pytest.approx(A._hash01(4) * 2 - 1)


# -- on the graph -------------------------------------------------------------------------------------
def test_channels_must_name_animatable_numbers():
    g = G.Graph()
    g.add_node("rigid_box", "b")
    with pytest.raises(G.GraphError, match="vector"):
        g.set_keyframe("b", "position", 0, 1.0)
    with pytest.raises(G.GraphError, match="not a number"):
        g.set_keyframe("b", "sound_material", 0, 1.0)
    with pytest.raises(G.GraphError, match="no parameter"):
        g.set_keyframe("b", "mass", 0, 1.0)
    with pytest.raises(G.GraphError, match="single number"):
        g.set_keyframe("b", "density.x", 0, 1.0)
    with pytest.raises(G.GraphError, match="outside its limits"):
        g.set_keyframe("b", "density", 0, -5.0)


def test_params_at_mixes_keys_expressions_and_refs():
    g = G.Graph()
    g.add_node("rigid_box", "a")
    g.add_node("rigid_box", "b")
    g.set_keyframe("a", "position.z", 0, 1.0, "linear")
    g.set_keyframe("a", "position.z", 10, 2.0, "linear")
    g.set_expression("b", "density", 'ch("a.position.z") * 1000')
    g.set_expression("b", "position.x", "value + F * 0.01")
    assert g.params_at("a", 5)["position"][2] == pytest.approx(1.5)
    pb = g.params_at("b", 5)
    assert pb["density"] == pytest.approx(1500.0) and pb["position"][0] == pytest.approx(0.05)
    assert g.time_dependent("a") and g.time_dependent("b")


def test_expression_loops_bad_refs_and_out_of_range_values_are_refused():
    g = G.Graph()
    g.add_node("rigid_box", "a")
    g.add_node("rigid_box", "b")
    g.set_expression("a", "density", 'ch("b.density")')
    with pytest.raises(G.GraphError, match="loop"):
        g.set_expression("b", "density", 'ch("a.density")')
    assert "expr" not in g.nodes["b"], "a refused expression leaves nothing behind"
    with pytest.raises(G.GraphError, match="no node"):
        g.set_expression("b", "density", 'ch("zz.density")')
    with pytest.raises(G.GraphError, match="outside its limits"):
        g.set_expression("b", "density", "-1")
    g.set_expression("b", "density", "1000 - F * 100")  # fine at frame 0 ...
    with pytest.raises(G.GraphError, match="frame 20"):  # ... past the limit later, named with the frame
        g.params_at("b", 20)


def test_integer_params_round_and_animation_drives_geometry_per_frame():
    g = G.Graph()
    g.add_node("line", "l", {"points": 2})
    g.set_keyframe("l", "points", 0, 2, "linear")
    g.set_keyframe("l", "points", 10, 12, "linear")
    assert g.params_at("l", 5)["points"] == 7 and isinstance(g.params_at("l", 5.3)["points"], int)
    cache = {}
    assert g.evaluate("l", cache, frame=0)["geometry"].count("point") == 2
    assert g.evaluate("l", cache, frame=10)["geometry"].count("point") == 12
    keys_before = set(cache)
    g.evaluate("l", cache, frame=10)
    assert set(cache) == keys_before, "the same values hit the cache"


def test_cooked_scene_uses_start_frame_values():
    g = G.Graph()
    g.add_node("rigid_box", "b", {"position": [0.0, 0.0, 0.5]})
    g.add_node("rigid_solver", "rigid_solver")
    g.add_node("output", "output")
    g.connect("b", "objects", "rigid_solver", "objects")
    g.connect("rigid_solver", "state", "output", "solvers")
    g.set_keyframe("b", "position.z", 0, 0.9)
    g.set_keyframe("b", "position.z", 24, 0.1)
    assert g.cook().rigid_boxes[0].position[2] == 0.9
    assert g.cook(frame=24).rigid_boxes[0].position[2] == pytest.approx(0.1)


# -- commands -----------------------------------------------------------------------------------------
def test_commands_round_trip_undo_and_save(tmp_path):
    e = Engine()
    e.new_scene("fluid_tank_gate", spacing=0.08)
    b = next(k for k, n in e.scene.graph["nodes"].items() if n["type"] == "rigid_box")
    z0 = e.get_node(b)["params"]["position"][2]
    e.set_keyframe(b, "position", 0, component="z")  # current value
    e.set_keyframe(b, "position", 24, z0 + 0.2, interpolation="linear", component="z")
    e.set_expression(b, "density", "value + 100 * sin(F)")
    anim = e.get_animation(b)
    assert anim["channels"]["position.z"]["keys"] == [[0, z0, "smooth"], [24, z0 + 0.2, "linear"]]
    assert anim["time_dependent"]
    assert e.evaluate_param(b, "position", 12)[2] == pytest.approx(z0 + 0.1, abs=0.03)
    curve = e.sample_channel(b, "position", 0, 24, 6, component="z")
    assert [f for f, _ in curve] == [0, 6, 12, 18, 24] and curve[-1][1] == pytest.approx(z0 + 0.2)
    e.save_scene(str(tmp_path / "a.orrun"))
    f = Engine()
    f.load_scene(str(tmp_path / "a.orrun"))
    assert f.get_animation(b) == anim
    e.undo()
    assert "density" not in e.get_animation(b)["channels"]
    e.delete_keyframe(b, "position", 24, component="z")
    e.set_keyframes(b, "position", [[0, z0, "constant"], [10, z0 + 0.1, "ease"]], component="z")
    assert e.get_animation(b)["channels"]["position.z"]["keys"][1] == [10, z0 + 0.1, "ease"]
    e.clear_animation(b, "position")
    assert e.get_animation(b)["channels"] == {}


def test_command_errors_are_clear():
    e = Engine()
    e.create_node("rigid_box", "b")
    with pytest.raises(CommandError, match="unknown name"):
        e.set_expression("b", "density", "speed * 2")
    with pytest.raises(CommandError, match="component"):
        e.set_keyframe("b", "position", 0, 1.0, component="w")
    with pytest.raises(CommandError, match="no keyframe at frame 3"):
        e.delete_keyframe("b", "density", 3)
    with pytest.raises(CommandError, match="no node"):
        e.get_animation("nope")
    assert e.get_animation("b")["channels"] == {}


def test_loaded_files_with_bad_animation_are_refused(tmp_path):
    import json

    e = Engine()
    e.create_node("rigid_box", "b")
    e.save_scene(str(tmp_path / "s.orrun"))
    data = json.loads((tmp_path / "s.orrun").read_text())
    data["graph"]["nodes"]["b"]["expr"] = {"density": "__import__('os').system('x')"}
    (tmp_path / "bad.orrun").write_text(json.dumps(data))
    with pytest.raises(CommandError, match="not allowed|unknown function"):
        Engine().load_scene(str(tmp_path / "bad.orrun"))


def test_animation_commands_are_mcp_tools():
    from orrunfx.agent import GROUPS

    names = {"set_keyframe", "delete_keyframe", "set_keyframes", "set_expression", "clear_animation",
             "get_animation", "evaluate_param", "sample_channel"}
    assert names <= set(COMMANDS) and names == set(GROUPS["animation"])


def test_geometry_at_a_frame():
    e = Engine()
    e.create_node("line", "l", {"points": 3})
    e.set_expression("l", "length", "1 + F")
    assert e.describe_geometry("l", frame=4)["bounds"]["max"][2] == pytest.approx(5.0)
    assert e.get_geometry("l", frame=0, count=3)["columns"]["P"][-1][2] == pytest.approx(1.0)

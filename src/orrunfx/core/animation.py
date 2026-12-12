# SPDX-License-Identifier: GPL-3.0-or-later
"""Keyframes and expressions on node parameters (Houdini channels, Blender F-curves).

A node may animate any number or vector parameter. Each animated value is a **channel**: the parameter
name for a number (``density``), or the parameter and a component for a vector (``position.z``).
A channel has keyframes, an expression, or both:

* **Keyframes** ``[frame, value, interpolation]`` with interpolation ``constant``, ``linear``, ``smooth``
  (Catmull-Rom tangents, clamped so the curve never overshoots between two keys) or ``ease`` (flat at
  every key). Before the first key and after the last the value holds.
* **An expression** in a small, safe subset of Python, evaluated at each frame::

      sin(F * 0.1) * 0.2 + 1          # F is the frame, T the time in seconds
      ch("box1.density") * 0.5        # another node's parameter at the same frame
      value + noise(T * 3) * 0.05      # value = the keyframed (or plain) value of this channel
      fit(F, 0, 48, 0, 2)              # map frames 0-48 onto 0-2

  Only arithmetic, comparisons, ``a if c else b`` and the functions in ``FUNCTIONS`` are allowed: no
  attribute access, no imports, no names other than the ones listed, so a scene file cannot run code.

Data lives on the graph node, next to ``params``::

    {"type": "rigid_box", "params": {...},
     "anim": {"position.z": [[0, 1.0, "smooth"], [24, 0.2, "linear"]]},
     "expr": {"density": "800 + 200 * sin(F / 8)"}}

``params`` keeps the plain value, which is what a channel without keys or expression uses.
"""

from __future__ import annotations

import ast
import bisect
import math
import operator
from collections.abc import Callable

INTERPOLATIONS = ("constant", "linear", "smooth", "ease")
MAX_KEYS = 100_000
MAX_EXPR = 2000
AXES = "xyz"


class AnimationError(ValueError):
    """A keyframe or expression that cannot work; the message says which and why."""


class RefError(Exception):
    """Raised by a ch() lookup; passes through expression evaluation unchanged (not a ValueError)."""


# -- channels ---------------------------------------------------------------------------------------
def split_channel(channel: str) -> tuple[str, int | None]:
    """``"position.z"`` -> ("position", 2); ``"density"`` -> ("density", None)."""
    if "." in channel:
        param, _, axis = channel.rpartition(".")
        if axis not in AXES or not param:
            raise AnimationError(f"channel {channel!r}: a vector component is .x, .y or .z")
        return param, AXES.index(axis)
    return channel, None


def channel_name(param: str, component: int | str | None) -> str:
    if component is None:
        return param
    if isinstance(component, str):
        if component not in AXES:
            raise AnimationError(f"component must be x, y or z; got {component!r}")
        return f"{param}.{component}"
    if component not in (0, 1, 2):
        raise AnimationError(f"component must be 0, 1 or 2 (x, y, z); got {component!r}")
    return f"{param}.{AXES[component]}"


# -- keyframes ----------------------------------------------------------------------------------------
def check_keys(keys) -> list[list]:
    if not isinstance(keys, list) or len(keys) > MAX_KEYS:
        raise AnimationError("keyframes are a list of [frame, value, interpolation]")
    out, frames = [], set()
    for k in keys:
        if not isinstance(k, (list, tuple)) or len(k) != 3:
            raise AnimationError(f"a keyframe is [frame, value, interpolation]; got {k!r}")
        f, v, interp = k
        if not _num(f) or not _num(v):
            raise AnimationError(f"keyframe {k!r}: frame and value must be finite numbers")
        if interp not in INTERPOLATIONS:
            raise AnimationError(f"keyframe interpolation must be one of {', '.join(INTERPOLATIONS)}; got {interp!r}")
        if f in frames:
            raise AnimationError(f"two keyframes at frame {f}")
        frames.add(f)
        out.append([f, v, interp])
    out.sort(key=lambda k: k[0])
    return out


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def evaluate_keys(keys: list[list], frame: float) -> float:
    """The value of a keyframed channel at ``frame`` (keys sorted by frame)."""
    if not keys:
        raise AnimationError("a channel without keyframes has no keyed value")
    frames = [k[0] for k in keys]
    if frame <= frames[0]:
        return float(keys[0][1])
    if frame >= frames[-1]:
        return float(keys[-1][1])
    i = bisect.bisect_right(frames, frame) - 1
    f0, v0, interp = keys[i]
    f1, v1, _ = keys[i + 1]
    if frame == f0:
        return float(v0)
    t = (frame - f0) / (f1 - f0)
    if interp == "constant":
        return float(v0)
    if interp == "linear":
        return v0 + (v1 - v0) * t
    if interp == "ease":
        m0 = m1 = 0.0
    else:  # smooth: Catmull-Rom slopes, clamped (no overshoot past either neighbour key)
        m0 = _slope(keys, i)
        m1 = _slope(keys, i + 1)
    h = f1 - f0
    t2, t3 = t * t, t * t * t
    return ((2 * t3 - 3 * t2 + 1) * v0 + (t3 - 2 * t2 + t) * h * m0
            + (-2 * t3 + 3 * t2) * v1 + (t3 - t2) * h * m1)  # fmt: skip


def _slope(keys, i) -> float:
    """Slope (value per frame) at key i: flat at the ends and at peaks and dips, else Catmull-Rom limited
    so the segment stays between its two keys (Fritsch-Carlson style clamp)."""
    if i == 0 or i == len(keys) - 1:
        return 0.0
    (fa, va, _), (fb, vb, _), (fc, vc, _) = keys[i - 1], keys[i], keys[i + 1]
    d0, d1 = (vb - va) / (fb - fa), (vc - vb) / (fc - fb)
    if d0 * d1 <= 0:
        return 0.0
    m = (vc - va) / (fc - fa)
    return math.copysign(min(abs(m), 3 * abs(d0), 3 * abs(d1)), m)


def set_key(keys: list[list], frame: float, value: float, interp: str = "smooth") -> list[list]:
    if interp not in INTERPOLATIONS:
        raise AnimationError(f"interpolation must be one of {', '.join(INTERPOLATIONS)}; got {interp!r}")
    if not _num(frame) or not _num(value):
        raise AnimationError("frame and value must be finite numbers")
    out = [k for k in keys if k[0] != frame] + [[frame, value, interp]]
    if len(out) > MAX_KEYS:
        raise AnimationError(f"a channel holds at most {MAX_KEYS} keyframes")
    return sorted(out, key=lambda k: k[0])


# -- expressions --------------------------------------------------------------------------------------
def _clamp(x, lo, hi):
    return max(lo, min(hi, x))


def _fit(x, a, b, c, d):
    if a == b:
        return c
    return c + _clamp((x - a) / (b - a), 0.0, 1.0) * (d - c)


def _smoothstep(a, b, x):
    if a == b:
        return 0.0 if x < a else 1.0
    t = _clamp((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _hash01(i: int, seed: int = 0) -> float:
    x = (int(i) * 0x9E3779B97F4A7C15 + int(seed) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x ^= x >> 30
    x = (x * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x ^= x >> 27
    x = (x * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    x ^= x >> 31
    return (x >> 11) / float(1 << 53)


def _rand(x, seed=0):
    """A random number in [0, 1) from x (the same x always gives the same number)."""
    return _hash01(math.floor(x * 1000003.0) if not float(x).is_integer() else int(x), int(seed))


def _noise(x, seed=0):
    """Smooth 1D value noise in [-1, 1]: the same x always gives the same value."""
    i = math.floor(x)
    t = x - i
    a, b = _hash01(i, int(seed)) * 2 - 1, _hash01(i + 1, int(seed)) * 2 - 1
    s = t * t * (3 - 2 * t)
    return a + (b - a) * s


FUNCTIONS: dict[str, Callable] = {
    "sin": math.sin, "cos": math.cos, "tan": math.tan, "asin": math.asin, "acos": math.acos, "atan": math.atan,
    "atan2": math.atan2, "sqrt": math.sqrt, "exp": math.exp, "log": math.log, "pow": math.pow,
    "abs": abs, "min": min, "max": max, "floor": math.floor, "ceil": math.ceil, "round": round,
    "clamp": _clamp, "lerp": lambda a, b, t: a + (b - a) * t, "fit": _fit, "smoothstep": _smoothstep,
    "radians": math.radians, "degrees": math.degrees, "sign": lambda x: (x > 0) - (x < 0),
    "rand": _rand, "noise": _noise,
}  # fmt: skip
CONSTANTS = {"pi": math.pi, "e": math.e}
VARIABLES = ("F", "T", "FPS", "value")
_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}  # fmt: skip
_CMP = {ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
        ast.Eq: operator.eq, ast.NotEq: operator.ne}  # fmt: skip
_UN = {ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Not: operator.not_}


class Expression:
    """A parsed, checked expression. ``refs`` lists the channels it reads with ch()."""

    def __init__(self, text: str):
        if not isinstance(text, str) or not text.strip():
            raise AnimationError("an expression is non-empty text")
        if len(text) > MAX_EXPR:
            raise AnimationError(f"an expression is at most {MAX_EXPR} characters")
        self.text = text
        try:
            self.tree = ast.parse(text.strip(), mode="eval").body
        except SyntaxError as e:
            raise AnimationError(f"expression {text!r} does not parse: {e.msg}") from None
        self.refs: list[str] = []
        self._check(self.tree)

    def _check(self, n: ast.AST, depth: int = 0) -> None:
        if depth > 60:
            raise AnimationError("expression is nested too deeply")
        if isinstance(n, ast.Constant):
            if not _num(n.value) and not isinstance(n.value, bool):
                if not isinstance(n.value, str):
                    raise AnimationError(f"expression: {n.value!r} is not a number")
            return
        if isinstance(n, ast.Name):
            if n.id not in VARIABLES and n.id not in CONSTANTS:
                raise AnimationError(f"expression: unknown name {n.id!r}; use F (frame), T (seconds), FPS, value, "
                                     f"pi, e, ch(\"node.param\") or a function ({', '.join(sorted(FUNCTIONS))})")
            return
        if isinstance(n, ast.BinOp) and type(n.op) in _BIN:
            self._check(n.left, depth + 1), self._check(n.right, depth + 1)
            return
        if isinstance(n, ast.UnaryOp) and type(n.op) in _UN:
            self._check(n.operand, depth + 1)
            return
        if isinstance(n, ast.BoolOp):
            for v in n.values:
                self._check(v, depth + 1)
            return
        if isinstance(n, ast.Compare) and all(type(o) in _CMP for o in n.ops):
            for v in (n.left, *n.comparators):
                self._check(v, depth + 1)
            return
        if isinstance(n, ast.IfExp):
            for v in (n.test, n.body, n.orelse):
                self._check(v, depth + 1)
            return
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and not n.keywords:
            name = n.func.id
            if name == "ch":
                if len(n.args) != 1 or not isinstance(n.args[0], ast.Constant) or not isinstance(n.args[0].value, str):
                    raise AnimationError('ch() takes one quoted channel, like ch("box1.density") or ch("box1.position.z")')
                self.refs.append(n.args[0].value)
                return
            if name not in FUNCTIONS:
                raise AnimationError(f"expression: unknown function {name!r}; functions are "
                                     f"{', '.join(sorted(FUNCTIONS))} and ch()")
            for a in n.args:
                self._check(a, depth + 1)
            return
        raise AnimationError(f"expression {self.text!r}: {type(n).__name__} is not allowed (only numbers, "
                             "arithmetic, comparisons, a if c else b, functions and ch())")

    def evaluate(self, env: dict, ch: Callable[[str], float]) -> float:
        try:
            v = self._eval(self.tree, env, ch)
        except AnimationError:
            raise
        except (ValueError, ZeroDivisionError, OverflowError, TypeError) as e:
            raise AnimationError(f"expression {self.text!r} failed at frame {env.get('F')}: {e}") from None
        if isinstance(v, bool):
            v = float(v)
        if not _num(v):
            raise AnimationError(f"expression {self.text!r} gave {v!r} at frame {env.get('F')}, not a finite number")
        return float(v)

    def _eval(self, n, env, ch):
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, ast.Name):
            return env[n.id] if n.id in env else CONSTANTS[n.id]
        if isinstance(n, ast.BinOp):
            a, b = self._eval(n.left, env, ch), self._eval(n.right, env, ch)
            if isinstance(n.op, ast.Pow) and abs(b) > 1000:
                raise AnimationError(f"expression {self.text!r}: power {b} is too large")
            return _BIN[type(n.op)](a, b)
        if isinstance(n, ast.UnaryOp):
            return _UN[type(n.op)](self._eval(n.operand, env, ch))
        if isinstance(n, ast.BoolOp):
            vals = [self._eval(v, env, ch) for v in n.values]
            return all(vals) if isinstance(n.op, ast.And) else any(vals)
        if isinstance(n, ast.Compare):
            left = self._eval(n.left, env, ch)
            for op, c in zip(n.ops, n.comparators, strict=True):
                right = self._eval(c, env, ch)
                if not _CMP[type(op)](left, right):
                    return False
                left = right
            return True
        if isinstance(n, ast.IfExp):
            return self._eval(n.body, env, ch) if self._eval(n.test, env, ch) else self._eval(n.orelse, env, ch)
        if isinstance(n, ast.Call):
            if n.func.id == "ch":
                return ch(n.args[0].value)
            return FUNCTIONS[n.func.id](*[self._eval(a, env, ch) for a in n.args])
        raise AnimationError("bad expression")  # unreachable: _check refused it


_PARSED: dict[str, Expression] = {}


def parse(text: str) -> Expression:
    e = _PARSED.get(text)
    if e is None:
        e = Expression(text)
        if len(_PARSED) > 4096:
            _PARSED.clear()
        _PARSED[text] = e
    return e

# SPDX-License-Identifier: GPL-3.0-or-later
"""Field modeling spike: experiments 2 (sharp edges) and 1b (an agent builds five props through MCP).

    python scripts/field_spike.py OUT_DIR [--skip-edges] [--skip-agent]

Writes OUT_DIR/report.json and pictures. Everything runs on CPU.

Experiment 2 (docs/research/field-modeling.md): a hero close-up where the object fills a
1080 pixel frame. Mesh export passes if 99% of points on the true edges are within 1 pixel
of the mesh. Surfels pass if 99% of footprints overhang the solid by under 1 pixel and
under 0.5% of the surface is a hole.

Experiment 1b: the call lists in field_agent_tasks.json were written by an AI agent (Claude)
from five text briefs, using model_check and model_render to see its work. They include the
agent's own fix-ups after failed checks. This script replays them through the real
``splatchar-mcp`` server over stdio, so the MCP door is what is tested.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from splatchar.model.cage import MeshField
from splatchar.model.contour import contour
from splatchar.model.recipe import Recipe
from splatchar.model.sdf import rotation_matrix
from splatchar.model.seed import quality, seed
from splatchar.model.view import render_surfels
from splatchar.preview import rasterize, write_png

HERE = Path(__file__).parent


def _box_edges(size, rot):
    h = 0.5 * np.asarray(size)
    R = rotation_matrix(rot)
    corners = {(sx, sy, sz): R @ (h * [sx, sy, sz]) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)}
    edges = []
    for k, a in corners.items():
        for ax in range(3):
            if k[ax] == -1:
                k2 = list(k)
                k2[ax] = 1
                edges.append((a, corners[tuple(k2)]))
    return edges


def _prism_edges(radius, depth, rot, n=6):
    R = rotation_matrix(rot)
    ring = [np.array([radius * np.cos(2 * np.pi * i / n), radius * np.sin(2 * np.pi * i / n)]) for i in range(n)]
    top = [R @ np.array([p[0], p[1], depth / 2]) for p in ring]
    bot = [R @ np.array([p[0], p[1], -depth / 2]) for p in ring]
    return (
        [(top[i], top[i - 1]) for i in range(n)]
        + [(bot[i], bot[i - 1]) for i in range(n)]
        + list(zip(top, bot, strict=True))
    )


def shapes():
    out = {}
    r = Recipe(name="rotated_box")
    r.add("box", {"kind": "box", "size": [0.1, 0.06, 0.04], "transform": {"rotate": [20, 30, 10]}})
    out["rotated_box"] = (r, _box_edges([0.1, 0.06, 0.04], [20, 30, 10]))
    hexagon = [[0.03 * np.cos(i * np.pi / 3), 0.03 * np.sin(i * np.pi / 3)] for i in range(6)]
    r = Recipe(name="hex_prism")
    r.add("hex", {"kind": "profile", "points": hexagon, "depth": 0.05, "transform": {"rotate": [35, -20, 15]}})
    out["hex_prism"] = (r, _prism_edges(0.03, 0.05, [35, -20, 15]))
    r = Recipe(name="box_minus_cylinder")
    r.add("box", {"kind": "box", "size": [0.1, 0.06, 0.04], "transform": {"rotate": [20, 30, 10]}})
    r.add("cyl", {"kind": "cylinder", "radius": 0.012, "height": 0.2, "transform": {"rotate": [90, 0, 0]}})
    r.add("cut", {"kind": "subtract", "children": ["box", "cyl"]})
    out["box_minus_cylinder"] = (r, None)
    return out


def edge_experiment(out: Path) -> dict:
    res = {}
    for name, (r, edges) in shapes().items():
        lo, hi = r.bounds()
        ext = float(np.max(hi - lo))
        px = ext / 1080.0
        row = {"extent_m": ext, "pixel_m_at_1080": px}
        meshes = {}
        for vox_div in (100, 200):
            voxel = ext / vox_div
            for mode in ("smooth", "sharp"):
                t = time.time()
                v, f = contour(r.distance, r.gradient, lo, hi, voxel, mode=mode)
                meshes[(mode, vox_div)] = (v, f)
                e = {"triangles": int(len(f)), "seconds": round(time.time() - t, 2)}
                se = np.abs(r.distance(v)) / px
                e["surface_error_p99_px"] = float(np.percentile(se, 99))
                e["surface_error_max_px"] = float(se.max())
                e["vertices_over_1px"] = float((se > 1).mean())
                if edges is not None:
                    pts = np.concatenate([a + np.linspace(0.02, 0.98, 200)[:, None] * (b - a) for a, b in edges])
                    d = np.abs(MeshField(v, f)(pts))
                    e["edge_error_p99_px"] = float(np.percentile(d, 99) / px)
                    e["edge_error_max_px"] = float(d.max() / px)
                row[f"mesh_{mode}_voxel_ext_over_{vox_div}"] = e
        spacing = ext / 100.0
        for crease in (False, True):
            t = time.time()
            s = seed(r, spacing, crease=crease)
            q = quality(r, s, spacing, n_check=100_000)
            row[f"surfels_{'crease' if crease else 'plain'}"] = {
                "surfels": q["surfels"],
                "overhang_p99_px": q["overhang_p99_m"] / px,
                "overhang_max_px": q["overhang_max_m"] / px,
                "hole_fraction": q["hole_fraction"],
                "seconds": round(time.time() - t, 2),
            }
            render_surfels(s, out / f"{name}_surfels_{'crease' if crease else 'plain'}.png", size=512)
            if edges is not None:
                corner = edges[0][0]
                render_surfels(
                    s, out / f"{name}_surfels_{'crease' if crease else 'plain'}_corner.png", size=384,
                    center=corner, extent=0.1 * ext,
                )  # fmt: skip
        for mode in ("smooth", "sharp"):
            v, f = meshes[(mode, 100)]
            img = rasterize([(v, f, (0.78, 0.79, 0.82))], view=((-0.55, 0.7, -0.45), (0, 0, 1)), size=512)
            write_png(out / f"{name}_mesh_{mode}.png", img)
        sharp = row["mesh_sharp_voxel_ext_over_200"]
        cr = row["surfels_crease"]
        row["gate"] = {
            "mesh_edges_within_1px": None if edges is None else sharp["edge_error_p99_px"] <= 1.0,
            "surfel_overhang_under_1px": cr["overhang_p99_px"] <= 1.0,
            "surfel_holes_under_0.5pct": cr["hole_fraction"] <= 0.005,
        }
        res[name] = row
        print(name, json.dumps(row["gate"]), flush=True)
    return res


async def _replay(tasks: dict, out: Path) -> dict:
    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    params = StdioServerParameters(command=sys.executable, args=["-m", "splatchar.mcp_server"])
    results = {}
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        tools = {t.name for t in (await session.list_tools()).tools}
        for name, calls in tasks.items():
            t0 = time.time()
            log, errors, last_check = [], 0, None
            for c in calls:
                args = json.loads(json.dumps(c["args"]).replace("{out}", str(out)))
                if c["tool"] not in tools:
                    raise RuntimeError(f"MCP server has no tool {c['tool']}")
                r = await session.call_tool(c["tool"], args)
                text = "".join(getattr(x, "text", "") for x in r.content)
                err = bool(r.is_error)
                errors += err
                entry = {"tool": c["tool"], "error": err}
                if c["tool"] == "model_check" and not err:
                    last_check = json.loads(text)
                    entry["ok"] = last_check["ok"]
                    entry["issues"] = [i["code"] for i in last_check["issues"]]
                log.append(entry)
            checks = [e for e in log if e["tool"] == "model_check"]
            results[name] = {
                "calls": len(calls),
                "tool_errors": errors,
                "checks": len(checks),
                "failed_checks_fixed_by_agent": sum(1 for e in checks[:-1] if not e.get("ok")),
                "final_check_ok": bool(last_check and last_check["ok"]),
                "final_pieces": last_check["pieces"] if last_check else None,
                "seconds": round(time.time() - t0, 1),
                "log": log,
            }
            print(name, {k: v for k, v in results[name].items() if k != "log"}, flush=True)
    return results


def agent_experiment(out: Path) -> dict:
    import anyio

    tasks = json.loads((HERE / "field_agent_tasks.json").read_text())
    res = anyio.run(_replay, tasks, out)
    res["gate"] = {
        "all_five_done_without_human_edits": all(v["final_check_ok"] and v["tool_errors"] == 0 for v in res.values())
    }
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--skip-edges", action="store_true")
    ap.add_argument("--skip-agent", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    if not a.skip_edges:
        report["edges"] = edge_experiment(out)
    if not a.skip_agent:
        report["agent"] = agent_experiment(out)
    (out / "report.json").write_text(json.dumps(report, indent=1, default=float))
    print("wrote", out / "report.json")


if __name__ == "__main__":
    main()

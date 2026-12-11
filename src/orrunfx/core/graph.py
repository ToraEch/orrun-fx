# SPDX-License-Identifier: GPL-3.0-or-later
"""The scene seen as a node graph.

Phase 1 keeps the scene as the single source of truth; the node editor shows
it as a graph and edits it through the command API: object nodes feed their
solver, colliders feed every solver, solvers feed the output, and coupling
rules are wires between solvers. A fully procedural graph (nodes that make
geometry) builds on this later.
"""

from __future__ import annotations

SOLVERS = ("rigid", "fluid")
COL_X = {"object": 0.0, "collider": 0.0, "solver": 260.0, "output": 520.0}
ROW_H = 62.0


def scene_graph(scene) -> dict:
    nodes: list[dict] = []
    edges: list[dict] = []
    present = [s for s, objs in (("rigid", scene.rigid_boxes), ("fluid", scene.fluids)) if objs]

    def add(id_, kind, title, cls, inputs=(), outputs=(), **extra):
        nodes.append({"id": id_, "kind": kind, "title": title, "class": cls,
                      "inputs": list(inputs), "outputs": list(outputs), **extra})

    for b in scene.rigid_boxes:
        add(f"obj:{b.name}", "object", b.name, "geometry", outputs=["body"], object=b.name, solver="rigid")
        edges.append({"from": f"obj:{b.name}", "out": "body", "to": "solver:rigid", "in": "objects", "fixed": True})
    for f in scene.fluids:
        add(f"obj:{f.name}", "object", f.name, "geometry", outputs=["fluid"], object=f.name, solver="fluid")
        edges.append({"from": f"obj:{f.name}", "out": "fluid", "to": "solver:fluid", "in": "objects", "fixed": True})
    if scene.tank is not None:
        add("collider:tank", "collider", "tank", "attribute", outputs=["collider"])
        for s in present:
            edges.append({"from": "collider:tank", "out": "collider", "to": f"solver:{s}", "in": "colliders",
                          "fixed": True})
    for s in present:
        add(f"solver:{s}", "solver", f"{s.title()} Solver", "filter",
            inputs=["objects", "colliders", "coupled in"], outputs=["state", "coupled out"], solver=s)
        edges.append({"from": f"solver:{s}", "out": "state", "to": "output", "in": "solvers", "fixed": True})
    if present:
        add("output", "output", "Output", "output", inputs=["solvers"], outputs=[])
    for r in scene.coupling:
        if r["source"] in present and r["target"] in present:
            edges.append({"from": f"solver:{r['source']}", "out": "coupled out", "to": f"solver:{r['target']}",
                          "in": "coupled in", "fixed": False, "mode": r["mode"]})

    # default layout: objects stacked on the left, each solver level with its objects,
    # the output level with the solvers. Saved positions win.
    pos: dict[str, list[float]] = {}
    y = 0.0
    for n in nodes:
        if n["kind"] in ("object", "collider"):
            pos[n["id"]] = [COL_X[n["kind"]], y]
            y += ROW_H
    solver_y = []
    for n in nodes:
        if n["kind"] == "solver":
            ys = [pos[e["from"]][1] for e in edges if e["to"] == n["id"] and e["from"] in pos
                  and not e["from"].startswith("collider")]
            sy = sum(ys) / len(ys) if ys else 0.0
            if solver_y and sy - solver_y[-1] < 110.0:
                sy = solver_y[-1] + 110.0  # keep solvers from overlapping
            solver_y.append(sy)
            pos[n["id"]] = [COL_X["solver"], sy]
    if "output" in [n["id"] for n in nodes]:
        pos["output"] = [COL_X["output"], sum(solver_y) / len(solver_y) if solver_y else 0.0]
    for n in nodes:
        n["pos"] = list(scene.node_layout.get(n["id"], pos[n["id"]]))
    return {"nodes": nodes, "edges": edges}

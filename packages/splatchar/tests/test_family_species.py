# SPDX-License-Identifier: GPL-3.0-or-later
"""Family traits phase 3: any species from a species file (regions, choices, seeds, sliders)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from splatchar.commands import run
from splatchar.family import Family
from splatchar.family.demo import demo_body
from splatchar.family.species import height_of, load_species

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "species" / "crested" / "species.json"


@pytest.fixture(scope="module")
def crested():
    return load_species(EXAMPLE)


def test_example_species_loads(crested):
    assert np.allclose(sum(crested.masks.values()), 1.0)
    kinds = {n: t.kind for n, t in crested.traits.items()}
    assert kinds["plate_layout"] == "seed" and kinds["crown_shape"] == "choice"
    assert kinds["crest"] == "shape" and kinds["body"] == "shape"
    assert crested.traits["height"].mean == pytest.approx(2.05)
    assert crested.has_sliders()
    assert set(crested.sliders().names) == {"age", "sex", "weight", "fitness", "frailty"}
    # the crest edit made the head taller than the human base it started from
    assert height_of(crested.base) > 1.73


def test_example_family_inherits_and_exports(crested, tmp_path):
    from splatchar.family.export import member_character
    from splatchar.package import publish
    from splatchar.validate import validate_path

    f = Family(crested, "Crested")
    f.add_founder("a", demo_body(crested, 5, 2.1), crown_shape="fan", plate_layout=4242, modifiers={"sex": 1})
    f.add_founder("b", demo_body(crested, 6, 1.95), crown_shape="ridge", plate_layout=777, modifiers={"sex": -1})
    for s in range(12):
        f.add_child(f"c{s}", ["a", "b"], seed=s)
    res = f.resolve()
    crowns = {str(res[f"c{s}"]["values"]["crown_shape"]) for s in range(12)}
    assert crowns >= {"fan", "ridge"}
    f.set_modifiers("c0", age=6)
    assert height_of(f.body("c0")) < 0.8 * height_of(f.body("c1"))
    pub = publish(member_character(f, "c0"), tmp_path)
    assert not [i for i in validate_path(pub.path) if i.severity == "error"]


def write_grid_species(folder: Path, sliders: dict | None = None) -> Path:
    n = 8
    x, z = np.meshgrid(np.linspace(-0.3, 0.3, n), np.linspace(0, 1.2, n))
    pts = np.stack([x.ravel(), 0.02 * np.sin(4 * x.ravel()), z.ravel()], 1)
    lines = [f"v {a:.6f} {b:.6f} {c:.6f}" for a, b, c in pts]
    for i in range(n - 1):
        for j in range(n - 1):
            a = i * n + j + 1
            lines.append(f"f {a} {a + 1} {a + n + 1} {a + n}")  # quads, fan-triangulated on load
    (folder / "base.obj").write_text("\n".join(lines))
    top = np.clip((pts[:, 2] - 0.6) / 0.3, 0, 1)
    rng = np.random.default_rng(0)
    modes = 0.01 * rng.standard_normal((4, len(pts), 3))
    np.savez(folder / "weights.npz", top=top, modes=modes)
    spec = {
        "format": "splatchar-species/1",
        "name": "stalk",
        "mesh": "base.obj",
        "weights": "weights.npz",
        "regions": {"cap": {"weights": "top", "heritability": 0.7}},
        "rest": {"name": "stem", "heritability": 0.3},
        "groups": {
            "lower": {"ellipsoids": [[[0, 0, 0.3], [1, 1, 0.4]]]},
            "upper": {"ellipsoids": [[[0, 0, 0.9], [1, 1, 0.4]]]},
        },
        "traits": [
            {"name": "spores", "kind": "choice", "options": ["dust", "puffs"], "heritability": 0.9},
            {"name": "hue", "kind": "color", "mean": [50, 10, 10], "sigma": [5, 2, 2]},
        ],
        "display_colour": "hue",
    }
    if sliders is not None:
        spec["sliders"] = sliders
    p = folder / "species.json"
    p.write_text(json.dumps(spec))
    return p


def test_mesh_species_with_painted_regions_and_modes(tmp_path):
    sp = load_species(write_grid_species(tmp_path))
    assert len(sp.faces) == 2 * 7 * 7
    assert sp.modes.shape == (4, 64, 3)
    assert sp.group_names == ["lower", "upper"]
    assert np.allclose(sp.groups.sum(0), 1.0)
    assert sp.masks["cap"].max() == pytest.approx(1.0)
    assert not sp.has_sliders()
    f = Family(sp)
    f.add_founder("p", spores="puffs", hue=[60, 12, 8])
    f.add_founder("q", spores="dust")
    f.add_child("k", ["p", "q"], seed=2)
    assert str(f.resolve()["k"]["values"]["spores"]) in ("dust", "puffs")
    with pytest.raises(ValueError, match="no age"):
        f.set_modifiers("k", age=3)
    with pytest.raises(ValueError, match="no rig"):
        from splatchar.family.export import member_character

        member_character(f, "k")


def test_species_listing_only_some_sliders(tmp_path):
    sp = load_species(write_grid_species(tmp_path, {"weight": {"push": 0.02}}))
    assert sp.sliders().names == ("weight",)
    f = Family(sp)
    f.add_founder("p")
    f.set_modifiers("p", weight=1)
    assert not np.allclose(f.body("p"), sp.base)
    with pytest.raises(ValueError, match="no \\['age'\\] slider"):
        f.set_modifiers("p", age=5)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"format": "nope"}, "is not a"),
        ({"traits": [{"name": "cap", "kind": "scalar"}]}, "defined twice"),
        ({"traits": [{"name": "x", "kind": "shape"}]}, "kind must be"),
        ({"regions": {"cap": {"weights": "missing"}}}, "no array"),
    ],
)
def test_bad_species_files_are_refused(tmp_path, change, message):
    p = write_grid_species(tmp_path)
    d = json.loads(p.read_text())
    d.update(change)
    p.write_text(json.dumps(d))
    with pytest.raises(ValueError, match=message):
        load_species(p)


def test_family_with_a_species_file_survives_a_move(tmp_path):
    sdir = tmp_path / "species"
    sdir.mkdir()
    sfile = write_grid_species(sdir)
    fam = tmp_path / "families" / "one"
    run("family_create", path=str(fam), species=str(sfile))
    assert json.loads((fam / "family.json").read_text())["species"]["path"] == "../../species/species.json"
    run("family_add_founder", path=str(fam), member="p", traits={"spores": "puffs"})
    run("family_add_child", path=str(fam), member="k", parents="p")
    (tmp_path / "families").rename(tmp_path / "families2")  # the relative species path still resolves
    out = run("family_resolve", path=str(tmp_path / "families2" / "one"))
    assert [m["id"] for m in out["members"]] == ["p", "k"]
    png = tmp_path / "s.png"
    run("family_render", path=str(tmp_path / "families2" / "one"), out_png=str(png), view="body", size=48)
    assert png.stat().st_size > 500

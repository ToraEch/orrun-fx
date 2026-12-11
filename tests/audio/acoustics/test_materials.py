import pytest

from orrunfx.audio.acoustics import materials as M
from orrunfx.cloth import materials as physical


def test_every_material_is_physically_valid():
    for m in M.LIBRARY.values():
        assert len(m.absorption) == 3 and len(m.transmission) == 3
        assert all(0 <= x <= 1 for x in (*m.absorption, *m.transmission, m.scattering))


def test_steam_defaults_are_copied_exactly():
    c = M.get("concrete")
    assert c.source == "steam" and c.absorption == (0.05, 0.07, 0.08) and c.transmission == (0.015, 0.002, 0.001)


def test_every_alias_points_at_a_material():
    for alias, target in M.ALIASES.items():
        assert target in M.LIBRARY, alias


def test_every_physical_preset_has_a_sound():
    """Tag a part once: every cloth and hardware preset in the physical library resolves acoustically."""
    for name in [*physical.SHEETS, *physical.RIGIDS]:
        assert M.get(name).name in M.LIBRARY


@pytest.mark.parametrize(("label", "expected"), [
    ("Concrete_Wall.001", "concrete"), ("M_brick_red", "brick"), ("sheet_steel", "metal_thin"),
    ("Floor Carpet", "carpet"), ("window-glass", "glass"), ("OakTable", "wood"), ("CURTAIN_HEAVY", "curtain_heavy"),
    ("plasterboard", "plasterboard"), ("snowbank", "snow"),
])
def test_guess_from_blender_names(label, expected):
    m, exact = M.guess(label)
    assert m.name == expected and exact


def test_unknown_names_fall_back_and_say_so():
    m, exact = M.guess("Material.042")
    assert m.name == "generic" and not exact


def test_get_unknown_raises_with_the_list():
    with pytest.raises(KeyError, match="known:"):
        M.get("unobtainium")


def test_overrides_validate():
    m = M.with_overrides(M.get("wood"), absorption=[0.5, 0.5, 0.5])
    assert m.absorption == (0.5, 0.5, 0.5) and m.source == "override"
    with pytest.raises(ValueError):
        M.with_overrides(M.get("wood"), absorption=[1.5, 0, 0])
    with pytest.raises(ValueError):
        M.with_overrides(M.get("wood"), colour="red")
    with pytest.raises(ValueError):
        M.AcousticMaterial("x", (0.1, 0.1), 0.1, (0, 0, 0))


def test_library_is_json_ready():
    import json

    lib = json.loads(json.dumps(M.library()))
    assert lib["bands_hz"] == [400, 2500, 15000] and "carpet" in lib["materials"]

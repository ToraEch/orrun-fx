# SPDX-License-Identifier: GPL-3.0-or-later
"""Keeps components.toml honest as Orrun FX grows.

* Any module that downloads (urlopen, urlretrieve, requests, httpx, Hugging Face hub...) must be listed
  under a component's ``modules`` or in ``[network]`` with a reason. Add a new tool, forget the list,
  and this fails.
* Every ``pins`` entry must match the constant in the code, so a version bump in one place and not
  the other fails too.
* docs/COMPONENTS.md names every component, so the docs cannot fall behind either.
"""

import importlib
import importlib.util
import re
from pathlib import Path

import pytest

from orrunfx.components import manifest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "orrunfx"
# workspace packages count too: once the app imports them, what they download is Orrun FX's download
PACKAGES = [ROOT / "packages" / "splatchar" / "src" / "splatchar"]
NETWORK = re.compile(r"\burlopen\(|\burlretrieve\(|\brequests\.(get|post|Session)\b|\bhttpx\.|"
                     r"\bhf_hub_download\(|\bsnapshot_download\(|\bfrom_pretrained\(|\bhttp\.client\b|\bwget\b|\bcurl\b|"
                     r"git\+https://|\bgit clone\b")


def exists(mod: str) -> bool:
    try:
        return importlib.util.find_spec(mod) is not None
    except ModuleNotFoundError:
        return False


def downloading_modules() -> dict[str, list[str]]:
    hits = {}
    for p in sorted(p for d in (SRC, *PACKAGES) for p in d.rglob("*.py")):
        lines = [f"{i}: {ln.strip()}" for i, ln in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
                 if NETWORK.search(ln) and not ln.lstrip().startswith("#")]
        if lines:
            base = next(d for d in (SRC, *PACKAGES) if p.is_relative_to(d)).parent
            mod = ".".join(p.relative_to(base).with_suffix("").parts)
            hits[mod.removesuffix(".__init__")] = lines
    return hits


def test_every_downloading_module_is_listed():
    m = manifest.load()
    listed = {mod for c in m for mod in c.modules} | set(m.network)
    unlisted = {mod: lines for mod, lines in downloading_modules().items() if mod not in listed}
    assert not unlisted, (
        "These modules fetch things from the internet but components.toml does not list them. Add a "
        "[[component]] (or list the module under an existing one's `modules`), or, if it downloads no "
        "component (an API call), add it to [network] with the reason:\n"
        + "\n".join(f"  {mod}: {lines[0]}" for mod, lines in unlisted.items()))


def test_network_allowlist_has_no_stale_entries():
    m = manifest.load()
    for mod in m.network:
        assert exists(mod), f"[network] lists {mod}, which no longer exists"


def _pins():
    for c in manifest.load():
        for key, value in c.pins.items():
            yield pytest.param(c.id, key, value, id=f"{c.id}:{key}")


@pytest.mark.parametrize("cid, key, value", list(_pins()))
def test_pins_match_the_code(cid, key, value):
    mod, const = key.split(":")
    if not exists(mod):
        pytest.skip(f"{mod} is not in this branch yet")
    got = getattr(importlib.import_module(mod), const)
    assert got == value, f"{cid}: {key} is {got!r} in the code but {value!r} in components.toml; update both"


def test_steam_audio_url_matches_its_module():
    if not exists("orrunfx.audio.acoustics.steam"):
        pytest.skip("set acoustics is not in this branch yet")
    steam = importlib.import_module("orrunfx.audio.acoustics.steam")
    c = manifest.load().get("steam-audio")
    assert [f.url for f in c.files] == [steam.URL] and c.files[0].sha256 == steam.SHA256


def test_docs_name_every_component():
    text = (ROOT / "docs" / "COMPONENTS.md").read_text(encoding="utf-8")
    missing = [c.id for c in manifest.load() if f"`{c.id}`" not in text]
    assert not missing, f"docs/COMPONENTS.md does not mention {missing}: add them to its table"


def test_the_rule_is_written_down_for_contributors_and_agents():
    text = (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    assert "components.toml" in text

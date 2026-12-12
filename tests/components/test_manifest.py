# SPDX-License-Identifier: GPL-3.0-or-later
"""components.toml: the shipped list is valid, and the rules catch the mistakes people make."""

import pytest

from orrunfx.components import manifest

GOOD = """
[[component]]
id = "x"
name = "X"
purpose = "p"
group = "G"
product = "orrun-fx"
licence = "MIT"
licence_url = "https://example.org"
source = "url"
dest = "{components}/x"
redistribute = true
bundle = true
[[component.files]]
url = "https://example.org/x.bin"
sha256 = "%s"
size = 10
path = "x.bin"
""" % ("a" * 64)


def test_shipped_manifest_is_valid():
    m = manifest.load()
    assert {"zozo", "steam-audio"} <= {c.id for c in m}
    for c in m:
        assert c.size > 0, c.id
        assert not c.bundle or c.redistribute, c.id


def test_good_entry_parses():
    c = manifest.parse("schema = 1\n" + GOOD).components[0]
    assert c.size == 10 and c.bundle and c.platforms == manifest.PLATFORMS


@pytest.mark.parametrize("change, why", [
    (("redistribute = true", "redistribute = false"), "bundle = true needs redistribute"),
    (("https://example.org/x.bin", "http://example.org/x.bin"), "not https"),
    (('sha256 = "' + "a" * 64, 'sha256 = "' + "A" * 64), "sha256"),
    (("size = 10", "size = 0"), "size"),
    (('path = "x.bin"', 'path = "../x.bin"'), "inside dest"),
    (('dest = "{components}/x"', 'dest = "C:/x"'), "dest must start"),
    (('product = "orrun-fx"', 'product = "houdini"'), "product"),
    (('source = "url"', 'source = "ftp"'), "source"),
    (('licence = "MIT"', 'licence = ""'), "licence is required"),
    (('group = "G"', 'group = "G"\nsize_mb = 3'), "unknown fields"),
    (('id = "x"', 'id = "X Y"'), "ids are"),
])
def test_rules(change, why):
    with pytest.raises(manifest.ManifestError, match=why):
        manifest.parse("schema = 1\n" + GOOD.replace(*change))


def test_duplicate_ids():
    with pytest.raises(manifest.ManifestError, match="duplicate"):
        manifest.parse("schema = 1\n" + GOOD + GOOD)


def test_github_release_needs_a_picker():
    text = GOOD.split("[[component.files]]")[0].replace('source = "url"', 'source = "github-release"\nrepo = "a/b"')
    with pytest.raises(manifest.ManifestError, match="asset"):
        manifest.parse("schema = 1\n" + text)


def test_override_file(tmp_path, monkeypatch):
    p = tmp_path / "c.toml"
    p.write_text("schema = 1\n" + GOOD)
    monkeypatch.setenv("ORRUNFX_COMPONENTS_MANIFEST", str(p))
    assert [c.id for c in manifest.load()] == ["x"]

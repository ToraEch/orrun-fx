# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender from setup: the user's own Blender is found and used; otherwise the official build is downloaded,
checked against blender.org's sha256 list, and ORRUNFX_BLENDER points at it."""

import hashlib
from dataclasses import replace

import pytest

from orrunfx.components import manifest, store
from orrunfx.render import blender

from .conftest import make_zip

EXE = "blender" + manifest.platform_tokens()["exe"]


def _entry(server, data: bytes, listed: bytes | None = None):
    name, sha, size = server.add("blender-9.9.9-test.zip", data)
    sums = listed if listed is not None else f"{'0' * 64}  other.zip\n{sha}  {name}\n".encode()
    server.add("blender-9.9.9.sha256", sums)
    c = manifest.load().get("blender")
    f = manifest.FileSpec(url=f"{server.url}/{name}", sha256="", size=0, checksums=f"{server.url}/blender-9.9.9.sha256",
                          extract={"strip": "blender-9.9.9-test/", "keep": ["*"]})
    return replace(c, platforms=manifest.PLATFORMS, files=(f,), locate="")


def test_the_manifest_entry_is_the_official_build():
    c = manifest.load().get("blender")
    files = {f.platforms: f for f in c.files}
    win = files[("windows",)]
    assert win.url == f"https://download.blender.org/release/Blender5.3/blender-{c.version}-windows-x64.zip"
    assert win.checksums.endswith(f"blender-{c.version}.sha256") and not win.sha256
    assert c.locate == "orrunfx.render.blender:installed" and not c.bundle


def test_download_checks_the_published_sha256_and_sets_the_variable(server, home):
    data = make_zip({f"blender-9.9.9-test/{EXE}": b"exe", "blender-9.9.9-test/5.3/scripts/x.py": b""})
    c = _entry(server, data)
    events = []
    st = store.install(c, emit=events.append)
    assert st.installed and st.where == "user"
    assert (home / "blender" / "5.3.1" / EXE).read_bytes() == b"exe"
    assert store.env_for(c, st) == {"ORRUNFX_BLENDER": str(home / "blender" / "5.3.1" / EXE)}
    # size was unknown up front: the bar learns it from the server and ends full
    last = [e for e in events if e.state == "downloading"][-1]
    assert last.total == len(data) and last.done == len(data)


def test_a_file_missing_from_the_list_or_a_wrong_hash_is_refused(server, home):
    data = make_zip({f"blender-9.9.9-test/{EXE}": b"exe"})
    with pytest.raises(store.fetch.DownloadError, match="no sha256"):
        store.install(_entry(server, data, listed=b"abc  other.zip\n"))
    bad = hashlib.sha256(b"something else").hexdigest()
    with pytest.raises(store.fetch.DownloadError):
        store.install(_entry(server, data, listed=f"{bad}  blender-9.9.9-test.zip\n".encode()))
    assert not (home / "blender" / "5.3.1").exists()


def test_the_users_own_blender_counts_as_installed(tmp_path, home, monkeypatch):
    own = tmp_path / "Blender Foundation" / EXE
    own.parent.mkdir(parents=True)
    own.write_bytes(b"")
    monkeypatch.setattr(blender, "candidates", lambda env=None, platform=None: [str(own)])
    c = manifest.load().get("blender")
    st = store.status(c)
    assert st.installed and st.where == "system" and st.dest == str(own.parent)
    assert store.env_for(c, st) == {"ORRUNFX_BLENDER": str(own)}
    assert not store.uninstall(c) and own.exists()  # never touches the user's own copy


def test_our_own_download_is_not_mistaken_for_the_users(home, monkeypatch):
    ours = home / "blender" / "5.3.1" / EXE
    ours.parent.mkdir(parents=True)
    ours.write_bytes(b"")
    monkeypatch.setattr(blender, "candidates", lambda env=None, platform=None: [str(ours)])
    assert blender.installed() is None


def test_a_finder_that_trips_does_not_break_status(home, monkeypatch):
    def boom(env=None, platform=None):
        raise OSError("no drive")

    monkeypatch.setattr(blender, "candidates", boom)
    assert not store.status(manifest.load().get("blender")).installed


def test_checksum_files_are_validated():
    body = """schema = 1
[[component]]
id = "b"
name = "B"
purpose = "p"
group = "G"
product = "orrun-fx"
licence = "MIT"
licence_url = "https://e.org"
source = "url"
dest = "{components}/b"
[[component.files]]
url = "https://e.org/b.zip"
checksums = "http://e.org/sums"
extract = { keep = ["*"] }
"""
    with pytest.raises(manifest.ManifestError, match="https"):
        manifest.parse(body)
    with pytest.raises(manifest.ManifestError, match="not both"):
        manifest.parse(body.replace("http://e.org/sums", "https://e.org/sums") + f'sha256 = "{"a" * 64}"\n')
    ok = manifest.parse(body.replace("http://e.org/sums", "https://e.org/sums"))
    assert ok.get("b").files[0].size == 0


def test_only_this_platforms_file_is_fetched(monkeypatch):
    c = manifest.load().get("blender")
    monkeypatch.setattr(store, "_checked", lambda f: f)
    monkeypatch.setattr(manifest, "this_platform", lambda: "linux")
    files, _ = store.resolve(c)
    assert [f.url.rsplit("-", 1)[-1] for f in files] == ["x64.tar.xz"]

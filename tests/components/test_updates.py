# SPDX-License-Identifier: GPL-3.0-or-later
"""Update checks: a newer release (or a newer pinned version after an app update) is offered; bundled
tools, the user's own copies and offline lookups are left alone."""

import os
from dataclasses import replace

import pytest

from orrunfx.components import cli, manifest, store

from .conftest import make_zip
from .test_store import model_component


def release_component(server, state):
    def releases(url):
        name, sha, size = server.add("tool.zip", make_zip({"tool/main.bin": state["tag"].encode()}))
        return [{"tag_name": state["tag"], "draft": False, "assets": [
            {"name": name, "size": size, "digest": f"sha256:{sha}", "browser_download_url": f"{server.url}/{name}"}]}]

    return manifest.Component(id="tool", name="Tool", purpose="p", group="G", product="orrun-fx", licence="MIT",
                              licence_url="https://e.org", source="github-release", repo="o/tool", tag="latest",
                              asset="orrunfx.components.pickers:uv_for_platform", dest="{components}/tool",
                              extract={"keep": ["*"]}), releases


@pytest.fixture
def tool(server, home, monkeypatch):
    state = {"tag": "v1"}
    c, releases = release_component(server, state)
    monkeypatch.setattr(store, "_github_json", releases)
    monkeypatch.setattr("orrunfx.components.pickers.uv_for_platform", lambda names: names[0])
    return c, state


def test_newer_release_is_offered_then_installed(tool, home):
    c, state = tool
    m = manifest.Manifest((c,), {})
    store.install(c)
    assert store.check_updates(m) == {}
    state["tag"] = "v2"
    assert store.check_updates(m) == {"tool": "v2"}
    assert store.check_updates(m, online=False) == {}  # offline: never looked up
    store.install(c)
    assert store.status(c).version == "v2" and store.check_updates(m) == {}


def test_pinned_version_changes_with_the_list(server, home):
    c = replace(model_component(server), version="1.0")
    store.install(c)
    m = manifest.Manifest((replace(c, version="1.1"),), {})
    assert store.check_updates(m, online=False) == {"model": "1.1"}


def test_failed_lookup_and_foreign_copies_are_skipped(tool, home, tmp_path, monkeypatch):
    c, state = tool
    store.install(c)
    state["tag"] = "v2"

    def down(url):
        raise OSError("offline")

    monkeypatch.setattr(store, "_github_json", down)
    assert store.check_updates(manifest.Manifest((c,), {})) == {}
    own = tmp_path / "own.exe"
    own.write_bytes(b"")
    monkeypatch.setattr("orrunfx.components.store.located", lambda comp: own)
    blender = replace(c, id="b", locate="x:y")
    assert store.status(blender).where == "system"
    assert store.check_updates(manifest.Manifest((blender,), {})) == {}


def test_bundled_copies_are_left_to_the_installer(tool, home, tmp_path, monkeypatch):
    c, state = tool
    bundled = tmp_path / "bundled"
    store.install(c, home=bundled)
    monkeypatch.setenv("ORRUNFX_BUNDLED_COMPONENTS", str(bundled))
    state["tag"] = "v2"
    assert store.status(c).where == "bundled" and store.check_updates(manifest.Manifest((c,), {})) == {}


def test_pinned_versions():
    m = manifest.load()
    assert store.pinned_version(m.get("zozo")) is None  # follows the newest release
    assert store.pinned_version(m.get("comfyui-ipadapter-plus")) == m.get("comfyui-ipadapter-plus").commit[:12]
    assert store.pinned_version(m.get("steam-audio")) == "4.8.1"


def test_cli_updates(tool, home, capsys, monkeypatch):
    c, state = tool
    store.install(c)
    monkeypatch.setattr(cli, "load", lambda: manifest.Manifest((c,), {}))
    assert cli.main(["updates"]) == 0
    assert "up to date" in capsys.readouterr().out
    state["tag"] = "v2"
    assert cli.main(["updates", "--install"]) == 0
    assert "tool: v1 -> v2" in capsys.readouterr().out
    assert store.status(c).version == "v2"
    assert os.path.exists(home / "tool" / "tool" / "main.bin")

# SPDX-License-Identifier: GPL-3.0-or-later
"""ComfyUI from setup: picking its portable build, unpacking .7z, keeping models on update, models land in it."""

import io

import pytest

from orrunfx.components import manifest, store
from orrunfx.components.pickers import comfyui_windows

from .conftest import make_zip

py7zr = pytest.importorskip("py7zr")


def make_7z(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with py7zr.SevenZipFile(buf, "w") as z:
        for n, d in entries.items():
            z.writef(io.BytesIO(d), n)
    return buf.getvalue()


def test_picker_prefers_the_nvidia_portable_build():
    assert comfyui_windows(["ComfyUI_windows_portable_nvidia.7z", "ComfyUI_windows_portable_nvidia_cu128.7z"]) \
        == "ComfyUI_windows_portable_nvidia.7z"
    assert comfyui_windows(["ComfyUI_windows_portable_amd.7z", "ComfyUI_windows_portable_nvidia_cu126.7z",
                            "ComfyUI_windows_portable_nvidia_cu130.7z"]) == "ComfyUI_windows_portable_nvidia_cu130.7z"
    with pytest.raises(RuntimeError):
        comfyui_windows(["ComfyUI_windows_portable_amd.7z", "source.zip"])


def portable(version: bytes) -> bytes:
    return make_7z({"ComfyUI_windows_portable/ComfyUI/main.py": version,
                    "ComfyUI_windows_portable/ComfyUI/models/checkpoints/put_checkpoints_here": b"",
                    "ComfyUI_windows_portable/python_embeded/python.exe": b"py",
                    "ComfyUI_windows_portable/run_nvidia_gpu.bat": b"run"})


@pytest.fixture
def comfy(server, home, monkeypatch):
    monkeypatch.delenv("ORRUNFX_COMFYUI")
    state = {"tag": "v1", "data": portable(b"v1")}

    def releases(url):
        name, sha, size = server.add("ComfyUI_windows_portable_nvidia.7z", state["data"])
        return [{"tag_name": state["tag"], "draft": False, "assets": [
            {"name": name, "size": size, "digest": f"sha256:{sha}", "browser_download_url": f"{server.url}/{name}"},
            {"name": "ComfyUI_windows_portable_amd.7z", "size": 1, "browser_download_url": "x"}]}]

    monkeypatch.setattr(store, "_github_json", releases)
    c = manifest.load().get("comfyui")
    from dataclasses import replace

    return replace(c, platforms=manifest.PLATFORMS), state


def test_portable_build_unpacks_and_becomes_the_comfyui_folder(comfy, home):
    c, _ = comfy
    st = store.install(c)
    assert st.installed and st.version == "v1"
    assert (home / "comfyui" / "ComfyUI" / "main.py").read_bytes() == b"v1"
    assert (home / "comfyui" / "run_nvidia_gpu.bat").exists()
    assert store.comfyui_dir() == home / "comfyui" / "ComfyUI"  # models now go into this ComfyUI


def test_update_keeps_the_models(comfy, home):
    c, state = comfy
    store.install(c)
    mine = home / "comfyui" / "ComfyUI" / "models" / "checkpoints" / "mine.safetensors"
    mine.write_bytes(b"weights")
    state.update(tag="v2", data=portable(b"v2"))
    st = store.install(c)
    assert st.version == "v2" and (home / "comfyui" / "ComfyUI" / "main.py").read_bytes() == b"v2"
    assert mine.read_bytes() == b"weights"


def test_comfyui_installs_before_the_models_that_go_into_it(comfy, server, home):
    c, _ = comfy
    name, sha, size = server.add("m.safetensors", b"m" * 100)
    model = manifest.Component(id="model", name="M", purpose="p", group="AI", product="insideout", licence="MIT",
                               licence_url="https://e.org", source="url", dest="{comfyui}/models/checkpoints",
                               files=(manifest.FileSpec(f"{server.url}/{name}", sha, size, path="m.safetensors"),))
    res = store.install_many([model, c], workers=2)
    assert res == {"model": None, "comfyui": None}
    assert (home / "comfyui" / "ComfyUI" / "models" / "checkpoints" / "m.safetensors").exists()


def test_custom_node_from_a_pinned_commit(server, home, tmp_path, monkeypatch):
    c = manifest.load().get("comfyui-ipadapter-plus")
    files, version = store.resolve(c)
    assert files[0].url == f"https://codeload.github.com/{c.repo}/zip/{c.commit}" and version == c.commit[:12]
    data = make_zip({f"ComfyUI_IPAdapter_plus-{c.commit}/__init__.py": b"nodes",
                     f"ComfyUI_IPAdapter_plus-{c.commit}/IPAdapterPlus.py": b"x"})
    name, _, _ = server.add("node.zip", data)
    from dataclasses import replace

    real = store.resolve
    monkeypatch.setattr(store, "resolve", lambda comp: ([replace(real(comp)[0][0], url=f"{server.url}/{name}")],
                                                       real(comp)[1]))
    st = store.install(c)
    assert (tmp_path / "ComfyUI" / "custom_nodes" / "ComfyUI_IPAdapter_plus" / "__init__.py").read_bytes() == b"nodes"
    assert st.installed


def test_github_commit_needs_a_full_commit():
    text = """schema = 1
[[component]]
id = "n"
name = "N"
purpose = "p"
group = "G"
product = "insideout"
licence = "MIT"
licence_url = "https://e.org"
source = "github-commit"
repo = "a/b"
commit = "abc"
dest = "{comfyui}/custom_nodes/n"
"""
    with pytest.raises(manifest.ManifestError, match="40-digit"):
        manifest.parse(text)


def test_start_comfyui_uses_the_portable_python(comfy, home):
    c, _ = comfy
    store.install(c)
    calls = []
    assert store.start_comfyui(popen=lambda cmd, **kw: calls.append((cmd, kw)))
    cmd, kw = calls[0]
    assert cmd[0].endswith("python.exe") and "python_embeded" in cmd[0]
    assert cmd[2].endswith("main.py") and kw["cwd"] == str(home / "comfyui")


def test_start_comfyui_without_a_python_does_nothing(tmp_path):
    d = tmp_path / "ComfyUI"
    d.mkdir()
    (d / "main.py").write_text("")
    assert store.comfyui_command(d) is None
    assert not store.start_comfyui(d, popen=lambda *a, **k: pytest.fail("started"))
    (d / ".venv" / "bin").mkdir(parents=True)
    (d / ".venv" / "bin" / "python").write_text("")
    assert store.comfyui_command(d) == ([str(d / ".venv" / "bin" / "python"), str(d / "main.py")], d)

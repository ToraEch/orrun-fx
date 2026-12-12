# SPDX-License-Identifier: GPL-3.0-or-later
"""Python-tool components (Qwen3-TTS, MeanVC, Stable Audio 3): environment by uv, Hugging Face models
fetched into the cache layout, manual files, environment variables. uv and the Hub are local stand-ins."""

import hashlib
import json
import os
import stat
import sys
import threading
from pathlib import Path

import pytest

from orrunfx.components import hf, manifest, python_tool, store

from .conftest import make_zip

COMMIT = "c" * 40


def hub(server, repo: str, files: dict[str, bytes], gated_token: str | None = None):
    """Serve one model repo the way the Hub's API and resolve URLs do."""
    server.add(f"api/models/{repo}/revision/main", json.dumps({"sha": COMMIT}).encode())
    server.add(f"api/models/{repo}/revision/{COMMIT}", json.dumps({"sha": COMMIT}).encode())
    tree = []
    for path, data in files.items():
        e = {"type": "file", "path": path, "size": len(data), "oid": hashlib.sha1(data).hexdigest()}
        if path.endswith(".safetensors"):
            e["lfs"] = {"oid": hashlib.sha256(data).hexdigest(), "size": len(data)}
        tree.append(e)
        server.add(f"{repo}/resolve/{COMMIT}/{path}", data)
    tree.append({"type": "directory", "path": "speech_tokenizer", "oid": "x", "size": 0})
    server.add(f"api/models/{repo}/tree/{COMMIT}?recursive=true", json.dumps(tree).encode())


@pytest.fixture
def hub_env(server, monkeypatch):
    monkeypatch.setenv("HF_ENDPOINT", server.url)
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    return server


def test_repo_lands_in_the_cache_layout(hub_env, tmp_path):
    files = {"config.json": b"{}", "model.safetensors": b"w" * 5000, "speech_tokenizer/config.json": b"{}"}
    hub(hub_env, "Qwen/TTS", files)
    seen = []
    commit, total = hf.fetch_repo("Qwen/TTS", tmp_path / "hf", progress=lambda d, t: seen.append((d, t)))
    snap = tmp_path / "hf" / "hub" / "models--Qwen--TTS" / "snapshots" / COMMIT
    assert commit == COMMIT and total == sum(map(len, files.values()))
    assert (snap / "speech_tokenizer" / "config.json").read_bytes() == b"{}"
    assert (snap / "model.safetensors").stat().st_size == 5000
    assert (tmp_path / "hf" / "hub" / "models--Qwen--TTS" / "refs" / "main").read_text() == COMMIT
    assert seen[-1] == (total, total)


def test_allow_patterns_and_plain_folder(hub_env, tmp_path):
    hub(hub_env, "ASLP-lab/MeanVC", {"model_200ms.safetensors": b"a" * 10, "vocos.pt": b"v", "README.md": b"r"})
    hf.fetch_repo("ASLP-lab/MeanVC", tmp_path, allow=["model_200ms.safetensors", "vocos.pt"], into=tmp_path / "ckpt")
    assert sorted(p.name for p in (tmp_path / "ckpt").iterdir()) == ["model_200ms.safetensors", "vocos.pt"]


def test_corrupt_model_file_is_refused(hub_env, tmp_path):
    hub(hub_env, "o/m", {"model.safetensors": b"good" * 100})
    hub_env.data[f"o/m/resolve/{COMMIT}/model.safetensors"] = b"evil" * 100
    with pytest.raises(hf.fetch.DownloadError, match="sha256"):
        hf.fetch_repo("o/m", tmp_path)


def test_gated_repo_explains_what_to_do(hub_env, tmp_path):
    hub_env.status["api/models/stabilityai/sa3/revision/main"] = 401
    with pytest.raises(hf.HubError, match="accept its licence"):
        hf.plan("stabilityai/sa3")


def test_token_comes_from_env_settings_or_login(monkeypatch, tmp_path):
    # comparisons are reduced to booleans first, so a failure can never print a token
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "nohome")
    found = hf.token({}) is not None
    assert not found, "a Hugging Face login leaked into the test"
    login = tmp_path / "login-token"
    login.write_text("hf_login\n")
    monkeypatch.setenv("HF_TOKEN_PATH", str(login))
    ok = hf.token({}) == "hf_login"
    assert ok, "HF_TOKEN_PATH not read"
    monkeypatch.delenv("HF_TOKEN_PATH")
    (tmp_path / "hf").mkdir()
    (tmp_path / "hf" / "token").write_text("hf_home_login")
    ok = hf.token({}) == "hf_home_login"
    assert ok, "$HF_HOME/token not read"
    ok = hf.token({"hf_token": "hf_settings"}) == "hf_settings"
    assert ok, "settings token not preferred"
    monkeypatch.setenv("HF_TOKEN", "hf_env")
    ok = hf.token({"hf_token": "hf_settings"}) == "hf_env"
    assert ok, "HF_TOKEN not preferred"


FAKE_UV = r'''
import os, sys, time
args = sys.argv[1:]
log = os.environ.get("FAKE_UV_LOG")
if log:
    open(log, "a").write(" ".join(args) + "\n")
if args[0] == "venv":
    d = args[1]
    py = os.path.join(d, "Scripts", "python.exe") if os.name == "nt" else os.path.join(d, "bin", "python")
    os.makedirs(os.path.dirname(py), exist_ok=True)
    open(py, "w").write("")
    print("Creating virtual environment at:", d)
elif args[:2] == ["pip", "install"]:
    if os.environ.get("FAKE_UV_SLOW"):
        for i in range(200):
            print("Downloading torch", i, flush=True)
            time.sleep(0.05)
    if os.environ.get("FAKE_UV_FAIL"):
        print("error: No solution found when resolving dependencies", flush=True)
        sys.exit(2)
    print("Installed 42 packages in 3.1s")
'''


@pytest.fixture
def fake_uv(tmp_path, monkeypatch):
    script = tmp_path / "fakeuv.py"
    script.write_text(FAKE_UV)
    if sys.platform.startswith("win"):
        exe = tmp_path / "uv.cmd"
        exe.write_text(f'@"{sys.executable}" "{script}" %*\n')
    else:
        exe = tmp_path / "uv"
        exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n')
        exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    log = tmp_path / "uv.log"
    monkeypatch.setenv("FAKE_UV_LOG", str(log))
    monkeypatch.setattr(python_tool, "uv_executable", lambda home: str(exe))
    return log


def tool(**kw):
    base = dict(id="tts", name="TTS", purpose="p", group="Film audio", product="orrun-fx", licence="Apache-2.0",
                licence_url="https://e.org", source="python-tool", dest="{components}/tts", python="3.12",
                packages=("qwen-tts==0.1.1",), torch_backend="cu128",
                env={"ORRUNFX_TTS_PYTHON": "{venv_python}", "HF_HOME": "{hf_home}"})
    base.update(kw)
    return manifest.Component(**base)


def test_environment_and_models(hub_env, home, fake_uv):
    hub(hub_env, "Qwen/TTS", {"config.json": b"{}", "model.safetensors": b"w" * 3000})
    c = tool(hf=({"repo": "Qwen/TTS"},))
    events = []
    st = store.install(c, events.append)
    assert st.installed
    calls = fake_uv.read_text().splitlines()
    assert calls[0].startswith("venv ") and "--python 3.12" in calls[0]
    assert calls[1].startswith("pip install") and "--torch-backend cu128" in calls[1] and "qwen-tts==0.1.1" in calls[1]
    states = [e.state for e in events]
    assert "installing" in states and "downloading" in states and states[-1] == "done"
    assert any("Installed 42 packages" in e.message for e in events)
    env = store.env_for(c, st)
    assert env["ORRUNFX_TTS_PYTHON"] == str(python_tool.venv_python(home / "tts"))
    assert env["HF_HOME"] == str(home / "huggingface")
    assert (home / "huggingface" / "hub" / "models--Qwen--TTS" / "snapshots" / COMMIT / "model.safetensors").exists()


def test_pip_failure_is_reported_with_its_output(hub_env, home, fake_uv, monkeypatch):
    monkeypatch.setenv("FAKE_UV_FAIL", "1")
    res = store.install_many([tool()])
    assert "No solution found" in res["tts"]
    assert not store.status(tool()).installed


def test_cancel_stops_the_package_install(hub_env, home, fake_uv, monkeypatch):
    monkeypatch.setenv("FAKE_UV_SLOW", "1")
    cancel = threading.Event()

    def emit(e):
        if e.state == "installing" and "torch 3" in e.message:
            cancel.set()

    res = store.install_many([tool()], emit, cancel)
    assert res == {"tts": "cancelled"}


def test_tree_requirements_and_a_manual_file(hub_env, home, fake_uv, server, tmp_path, monkeypatch):
    commit = "f" * 40
    data = make_zip({f"MeanVC-{commit}/src/infer/infer_ref.py": b"", f"MeanVC-{commit}/requirements.txt": b"torch"})
    name, _, _ = server.add("meanvc.zip", data)
    hub(hub_env, "ASLP-lab/MeanVC", {"model_200ms.safetensors": b"m" * 100, "vocos.pt": b"v"})
    c = tool(id="meanvc", dest="{components}/meanvc", packages=(), python="3.11", torch_backend="",
             tree={"repo": "ASLP-lab/MeanVC", "commit": commit, "requirements": "requirements.txt"},
             hf=({"repo": "ASLP-lab/MeanVC", "allow": ["model_200ms.safetensors", "vocos.pt"],
                  "into": "src/src/ckpt"},),
             manual=({"name": "wavlm.pth", "url": "https://drive.example/x", "into": "src/src/runtime/sv"},),
             env={"ORRUNFX_MEANVC_ROOT": "{dest}/src", "ORRUNFX_MEANVC_PYTHON": "{venv_python}"})
    real = store.resolve
    monkeypatch.setattr(store, "resolve", lambda comp: ([__import__("dataclasses").replace(
        real(comp)[0][0], url=f"{server.url}/{name}")], real(comp)[1]))
    st = store.install(c)
    root = home / "meanvc" / "src"
    assert (root / "src" / "infer" / "infer_ref.py").exists() and (root / "src" / "ckpt" / "vocos.pt").exists()
    assert "-r " + str(root / "requirements.txt") in fake_uv.read_text()
    assert not st.installed and st.needs == ("wavlm.pth",)  # waits for the hand-fetched file
    assert store.env_for(c, st) == {}
    w = tmp_path / "wavlm.pth"
    w.write_bytes(b"sv")
    python_tool.add_manual(c, Path(st.dest), "wavlm.pth", w)
    st = store.status(c)
    assert st.installed and store.env_for(c, st)["ORRUNFX_MEANVC_ROOT"] == str(root)


def test_shipped_python_tools_are_well_formed():
    m = manifest.load()
    for cid in ("qwen3-tts", "meanvc", "stable-audio-3-sfx"):
        c = m.get(cid)
        assert c.source == "python-tool" and c.python and c.env
    sa3 = m.get("stable-audio-3-sfx")
    assert sa3.accept_licence and not sa3.redistribute and sa3.hf[0]["gated"]


def test_manifest_rejects_a_bad_python_tool():
    text = """schema = 1
[[component]]
id = "t"
name = "T"
purpose = "p"
group = "G"
product = "orrun-fx"
licence = "MIT"
licence_url = "https://e.org"
source = "python-tool"
dest = "{components}/t"
manual = [{ name = "x", url = "http://insecure", into = "a" }]
packages = ["x"]
"""
    with pytest.raises(manifest.ManifestError, match="manual"):
        manifest.parse(text)


def test_model_repo_requirements_then_no_deps_parts(hub_env, home, fake_uv):
    hub(hub_env, "laion/Humaneness-Voice-Converter",
        {"infer.py": b"", "model.safetensors": b"w" * 500, "requirements.txt": b"numpy", "research/big.bin": b"x"})
    real = manifest.load().get("humaneness-vc")
    c = __import__("dataclasses").replace(real)
    st = store.install(c)
    model = home / "humaneness-vc" / "model"
    assert (model / "infer.py").exists() and (model / "model.safetensors").exists()
    assert not (model / "research").exists()  # only what inference needs
    calls = fake_uv.read_text().splitlines()
    assert calls[0].startswith("venv ") and "--python 3.13" in calls[0]
    assert "-r " + str(model / "requirements.txt") in calls[1] and "torch==2.9.1" in calls[1]
    assert calls[2].endswith("--no-deps chatterbox-tts==0.1.7")
    env = store.env_for(c, st)
    assert env == {"ORRUNFX_HUMANENESS_DIR": str(model),
                   "ORRUNFX_HUMANENESS_PYTHON": str(python_tool.venv_python(home / "humaneness-vc"))}


def test_hf_requirements_need_a_folder():
    body = """schema = 1
[[component]]
id = "v"
name = "V"
purpose = "p"
group = "G"
product = "orrun-fx"
licence = "MIT"
licence_url = "https://e.org"
source = "python-tool"
dest = "{components}/v"
hf = [{ repo = "o/m", requirements = "requirements.txt" }]
"""
    with pytest.raises(manifest.ManifestError, match="into"):
        manifest.parse(body)

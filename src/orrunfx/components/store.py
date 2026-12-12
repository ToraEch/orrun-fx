# SPDX-License-Identifier: GPL-3.0-or-later
"""Install, find and switch on the components listed in ``components.toml``.

Where things go:

* the **components folder** (``ORRUNFX_COMPONENTS_HOME``, default ``%LOCALAPPDATA%\\orrun-fx\\components``
  on Windows and ``~/.local/share/orrun-fx/components`` elsewhere) holds what setup downloads;
* the **bundled folder** (``components`` beside ``orrunfx.exe``, or ``ORRUNFX_BUNDLED_COMPONENTS``) holds
  what the installer shipped; it is read only;
* **ComfyUI models** go into the ComfyUI folder the user picks (``settings.json`` in the components folder,
  or ``ORRUNFX_COMFYUI``).

Each installed component gets a marker (``.markers/<id>.json``) naming its version and files, so a
half-finished install never counts. :func:`activate` sets the environment variables the solvers read
(``ORRUNFX_ZOZO_ROOT``, ``ORRUNFX_STEAMAUDIO_HOME``...) unless the user already set them.
"""

from __future__ import annotations

import dataclasses
import fnmatch
import importlib
import json
import os
import re
import shutil
import sys
import tarfile
import threading
import time
import urllib.request
import zipfile
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from . import fetch
from .manifest import Component, FileSpec, Manifest, load, platform_tokens

MARKERS = ".markers"
CACHE = ".cache"
WORKERS = 3  # downloads at once


# -- folders ----------------------------------------------------------------------------------------
def components_home() -> Path:
    env = os.environ.get("ORRUNFX_COMPONENTS_HOME")
    if env:
        return Path(env)
    if sys.platform.startswith("win"):
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "orrun-fx" / "components"
    base = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share"
    return Path(base) / "orrun-fx" / "components"


def bundled_home() -> Path | None:
    env = os.environ.get("ORRUNFX_BUNDLED_COMPONENTS")
    if env:
        return Path(env)
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent / "components"
    return None


def settings_path(home: Path | None = None) -> Path:
    return (home or components_home()) / "settings.json"


def read_settings(home: Path | None = None) -> dict:
    try:
        return json.loads(settings_path(home).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def write_settings(values: dict, home: Path | None = None) -> None:
    p = settings_path(home)
    p.parent.mkdir(parents=True, exist_ok=True)
    merged = {**read_settings(home), **values}
    p.write_text(json.dumps(merged, indent=2), encoding="utf-8")


def comfyui_dir(home: Path | None = None) -> Path:
    env = os.environ.get("ORRUNFX_COMFYUI")
    if env:
        return Path(env)
    s = read_settings(home).get("comfyui")
    if s:
        return Path(s)
    installed = _installed_comfyui(home)
    return installed or Path.home() / "ComfyUI"


def comfyui_command(d: Path | None = None) -> tuple[list[str], Path] | None:
    """How to start the ComfyUI in folder ``d`` (the folder with main.py): the command and the folder to
    run it in, or None when there is no Python for it. Portable builds carry python_embeded beside it."""
    d = Path(d or comfyui_dir())
    if not (d / "main.py").is_file():
        return None
    portable = d.parent / "python_embeded" / "python.exe"
    if portable.is_file():
        return [str(portable), "-s", str(d / "main.py"), "--windows-standalone-build"], d.parent
    for py in (d / ".venv" / "Scripts" / "python.exe", d / "venv" / "Scripts" / "python.exe",
               d / ".venv" / "bin" / "python", d / "venv" / "bin" / "python"):
        if py.is_file():
            return [str(py), str(d / "main.py")], d
    return None


def start_comfyui(d: Path | None = None, popen=None) -> bool:
    """Start ComfyUI in its own window (its log stays visible). Returns whether it was started."""
    import subprocess

    cmd = comfyui_command(d)
    if cmd is None:
        return False
    flags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
    (popen or subprocess.Popen)(cmd[0], cwd=str(cmd[1]), creationflags=flags)
    return True


def _installed_comfyui(home: Path | None) -> Path | None:
    """The ComfyUI folder inside a ComfyUI that setup installed, if there is one."""
    m = None
    try:
        m = json.loads(((home or components_home()) / MARKERS / "comfyui.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    dest = Path(m.get("dest", ""))
    if not dest.is_absolute():
        dest = (home or components_home()) / dest
    hit = _found(dest, "main.py") if dest.is_dir() else None
    return hit


def dest_of(c: Component, home: Path | None = None) -> Path:
    home = home or components_home()
    text = c.dest.replace("{components}", str(home)).replace("{comfyui}", str(comfyui_dir()))
    for k, v in platform_tokens().items():
        text = text.replace("{" + k + "}", v)
    return Path(text)


# -- status -----------------------------------------------------------------------------------------
@dataclass
class Status:
    id: str
    installed: bool
    where: str | None = None  # "bundled", "user" or "system" (the user's own copy, found by locate)
    version: str = ""
    dest: str = ""
    needs: tuple[str, ...] = ()  # manual files still to add (installed stays False until they are there)


def _marker(home: Path, cid: str) -> Path:
    return home / MARKERS / f"{cid}.json"


def _read_marker(home: Path, c: Component) -> dict | None:
    try:
        m = json.loads(_marker(home, c.id).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    dest = Path(m.get("dest", ""))
    if not dest.is_absolute():  # inside the folder it was installed under (bundled copies move with the app)
        dest = home / dest
    m["dest"] = str(dest)
    if not dest.is_dir() or not all((dest / f).exists() for f in m.get("files", [])):
        return None  # the files were moved or deleted since
    return m


def status(c: Component, home: Path | None = None) -> Status:
    home = home or components_home()
    for where, h in (("user", home), ("bundled", bundled_home())):
        if h is None:
            continue
        m = _read_marker(h, c)
        if m is not None:
            needs = tuple(x["name"] for x in c.manual if not (Path(m["dest"]) / x["into"] / x["name"]).is_file())
            return Status(c.id, not needs, where, m.get("version", ""), m.get("dest", ""), needs)
    found = located(c)
    if found is not None:
        return Status(c.id, True, "system", "", str(found.parent))
    return Status(c.id, False)


def located(c: Component) -> Path | None:
    """The user's own copy (say Blender from blender.org), when the component names a finder for it."""
    if not c.locate:
        return None
    try:
        hit = _picker(c.locate)()
    except Exception:  # noqa: BLE001 - a finder that trips must not break the setup window
        return None
    return Path(hit) if hit and Path(hit).is_file() else None


def missing_required(manifest: Manifest | None = None, product: str = "orrun-fx") -> list[Component]:
    manifest = manifest or load()
    return [c for c in manifest.for_platform() if c.required and c.product == product and not status(c).installed]


# -- environment ------------------------------------------------------------------------------------
def _found(dest: Path, rel: str) -> Path | None:
    """The shallowest folder under ``dest`` that holds ``rel``."""
    queue = [dest]
    while queue:
        d = queue.pop(0)
        if (d / rel).exists():
            return d
        try:
            queue += sorted(p for p in d.iterdir() if p.is_dir() and not p.name.startswith(".") and p.name != "__pycache__")
        except OSError:
            continue
    return None


def env_for(c: Component, st: Status) -> dict[str, str]:
    if not st.installed:
        return {}
    from .python_tool import hf_home, venv_python

    dest = Path(st.dest)
    home = dest
    # {components} in env means the folder the component was installed under (user or bundled)
    for h in (components_home(), bundled_home()):
        if h is not None and (h == dest or h in dest.parents):
            home = h
            break
    out = {}
    for k, v in c.env.items():
        for tk, tv in platform_tokens().items():
            v = v.replace("{" + tk + "}", tv)
        if v.startswith("{file:") and v.endswith("}"):  # a file somewhere under dest, such as blender.exe
            rel = v[len("{file:"):-1]
            hit = _found(dest, rel)
            if hit is None:
                continue
            out[k] = str(hit / rel)
        elif v.startswith("{found:") and v.endswith("}"):
            hit = _found(dest, v[len("{found:"):-1])
            if hit is None:
                continue
            out[k] = str(hit)
        else:
            text = (v.replace("{components}", str(home)).replace("{dest}", str(dest))
                    .replace("{venv_python}", str(venv_python(dest))).replace("{hf_home}", str(hf_home(home))))
            out[k] = str(Path(text)) if text != v else text  # native separators
    return out


def activate(manifest: Manifest | None = None) -> dict[str, str]:
    """Point the app at every installed component. Variables the user set already win. Returns what was set."""
    try:
        manifest = manifest or load()
    except Exception:  # noqa: BLE001 - a broken manifest must never stop the app from starting
        return {}
    done = {}
    for c in manifest.for_platform():
        for k, v in env_for(c, status(c)).items():
            if k not in os.environ:
                os.environ[k] = v
                done[k] = v
    return done


# -- installing -------------------------------------------------------------------------------------
@dataclass
class Event:
    id: str
    state: str  # queued resolving downloading unpacking done failed cancelled
    done: int = 0
    total: int = 0
    message: str = ""
    speed: float = 0.0  # bytes per second, smoothed

    @property
    def fraction(self) -> float:
        return min(1.0, self.done / self.total) if self.total else 0.0

    def as_dict(self) -> dict:
        return asdict(self)


Listener = Callable[[Event], None]


def _picker(spec: str) -> Callable[[list[str]], str]:
    mod, fn = spec.split(":", 1)
    return getattr(importlib.import_module(mod), fn)


def _github_json(url: str) -> object:
    headers = {"Accept": "application/vnd.github+json", "User-Agent": fetch.USER_AGENT}
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:  # noqa: S310
        return json.load(r)


def resolve(c: Component) -> tuple[list[FileSpec], str]:
    """The files to fetch and the version they are. GitHub releases are looked up now."""
    if c.source == "url":
        files = [f for f in c.files if f.supported()]
        if not files:
            raise fetch.DownloadError(f"{c.id}: nothing to download for this platform")
        return [_checked(f) for f in files], c.version
    if c.source == "python-tool":
        if not c.tree:
            return [], c.version
        t = c.tree
        name = f"{t['repo'].split('/')[-1]}-{t['commit']}.zip"
        url = f"https://codeload.github.com/{t['repo']}/zip/{t['commit']}"
        rules = {"strip": t.get("strip", f"{t['repo'].split('/')[-1]}-{t['commit']}/"), "keep": ["*"], "into": "src/"}
        return [FileSpec(url=url, sha256="", size=0, path=name, extract=rules)], c.version or t["commit"][:12]
    if c.source == "github-commit":
        # pinned by commit: GitHub serves that exact tree; the archive's bytes are not hashed by GitHub
        name = f"{c.repo.split('/')[-1]}-{c.commit}.zip"
        url = f"https://codeload.github.com/{c.repo}/zip/{c.commit}"
        return [FileSpec(url=url, sha256="", size=0, path=name, extract=c.extract or {"keep": ["*"]})], c.commit[:12]
    pick = _picker(c.asset)
    for repo, only in ((c.repo, c.only_tags), (c.fallback_repo, ())):
        if not repo:
            continue
        api = f"https://api.github.com/repos/{repo}/releases"
        if c.tag == "latest":
            releases = [r for r in _github_json(f"{api}?per_page=50") if not r.get("draft")
                        and not any(r["tag_name"].startswith(s) for s in c.skip_tags)
                        and (not only or any(r["tag_name"].startswith(s) for s in only))]
        elif repo == c.repo:
            releases = [_github_json(f"{api}/tags/{c.tag}")]
        else:
            continue  # a pinned tag names a release of the main repo only
        for rel in releases:
            assets = {a["name"]: a for a in rel.get("assets", [])}
            try:
                name = pick(list(assets))
            except (RuntimeError, ValueError):
                continue
            a = assets[name]
            digest = (a.get("digest") or "").removeprefix("sha256:") or None
            spec = FileSpec(url=a["browser_download_url"], sha256=digest or "", size=int(a["size"]), path=name,
                            extract=c.extract or {"strip": "", "keep": ["*"]})
            return [spec], rel["tag_name"]
    raise fetch.DownloadError(f"{c.id}: no release of {c.repo} has a file for this machine")


def pinned_version(c: Component) -> str | None:
    """The version the list pins, or None when it follows the newest release (looked up online)."""
    if c.source == "github-release" and c.tag == "latest":
        return None
    if c.source == "github-release":
        return c.tag
    if c.source == "github-commit":
        return c.commit[:12]
    if c.source == "python-tool" and not c.version and c.tree:
        return c.tree["commit"][:12]
    return c.version


def check_updates(manifest: Manifest | None = None, online: bool = True) -> dict[str, str]:
    """{id: newer version} for each tool setup installed whose version is not the one it would fetch now.
    Bundled tools are left to the installer and the user's own copies (Blender) to the user. Offline, or
    when a release lookup fails, that tool is just skipped."""
    manifest = manifest or load()
    out = {}
    for c in manifest.for_platform():
        st = status(c)
        if not st.installed or st.where != "user":
            continue
        want = pinned_version(c)
        if want is None:
            if not online:
                continue
            try:
                want = resolve(c)[1]
            except Exception:  # noqa: BLE001 - no network, rate limit: no update offered
                continue
        if want and st.version and want != st.version:
            out[c.id] = want
    return out


def _checked(f: FileSpec) -> FileSpec:
    """Fill in a file's sha256 from the publisher's checksum list (``hash  name`` lines)."""
    if f.sha256 or not f.checksums:
        return f
    name = Path(f.url).name
    req = urllib.request.Request(f.checksums, headers={"User-Agent": fetch.USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=fetch.TIMEOUT) as r:  # noqa: S310 (https from the manifest)
            text = r.read(1 << 20).decode("utf-8", "replace")
    except OSError as e:
        raise fetch.DownloadError(f"{f.checksums}: could not read the checksum list ({e})") from e
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].lstrip("*") == name and re.fullmatch(r"[0-9a-fA-F]{64}", parts[0]):
            return dataclasses.replace(f, sha256=parts[0].lower())
    raise fetch.DownloadError(f"{f.checksums} has no sha256 for {name}")


def _safe_join(root: Path, rel: str) -> Path | None:
    out = (root / rel).resolve()
    return out if out == root.resolve() or root.resolve() in out.parents else None


def _unpack(archive: Path, staging: Path, rules: dict) -> list[str]:
    tokens = platform_tokens()
    strip = rules.get("strip", "")
    keep = [k.format(**tokens) for k in rules.get("keep", ["*"])]
    prefix = rules.get("into", "")
    written = []

    def want(name: str) -> str | None:
        if strip:
            if strip not in name:
                return None
            name = name.split(strip, 1)[1]
        if not name or name.endswith("/"):
            return None
        return prefix + name if any(fnmatch.fnmatch(name, k) for k in keep) else None

    lower = archive.name.lower()
    if lower.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                rel = want(info.filename)
                if rel is None or info.is_dir():
                    continue
                out = _safe_join(staging, rel)
                if out is None:
                    raise fetch.DownloadError(f"{archive.name}: {info.filename} would land outside the folder")
                out.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info) as src, open(out, "wb") as dst:
                    shutil.copyfileobj(src, dst, fetch.CHUNK)
                written.append(rel)
    elif lower.endswith((".tar.gz", ".tgz", ".tar.xz", ".tar")):
        with tarfile.open(archive) as t:
            members = []
            for m in t.getmembers():
                rel = want(m.name)
                if rel is None or not (m.isfile() or m.issym()):
                    continue
                m.name = rel
                members.append(m)
            t.extractall(staging, members=members, filter="data")
            written += [m.name for m in members if m.isfile()]
    elif lower.endswith(".7z"):
        import tempfile

        import py7zr  # LGPL-2.1-or-later; only ComfyUI's portable build comes as .7z

        with tempfile.TemporaryDirectory(dir=staging.parent) as tmp, py7zr.SevenZipFile(archive) as z:
            names = [n for n in z.getnames() if want(n) is not None]
            for n in names:
                if _safe_join(Path(tmp), n) is None:
                    raise fetch.DownloadError(f"{archive.name}: {n} would land outside the folder")
            z.extract(path=tmp, targets=names)
            for n in names:
                src = Path(tmp) / n
                if not src.is_file():
                    continue
                rel = want(n)
                out = _safe_join(staging, rel)
                if out is None:
                    raise fetch.DownloadError(f"{archive.name}: {n} would land outside the folder")
                out.parent.mkdir(parents=True, exist_ok=True)
                os.replace(src, out)
                written.append(rel)
    else:
        raise fetch.DownloadError(f"{archive.name}: unpacking this kind of archive is not supported")
    if not written:
        raise fetch.DownloadError(f"{archive.name}: nothing in it matched {keep}")
    return written


class _Meter:
    """Adds up the bytes of a component's files and smooths the speed."""

    def __init__(self, c: Component, files: list[FileSpec], emit: Listener):
        self.c, self.emit = c, emit
        self.total = sum(f.size for f in files) or c.approx_size
        self.base = 0
        self.exact = all(f.size for f in files)  # else learn the size from the server as it answers
        self.t0, self.b0, self.speed = time.monotonic(), 0, 0.0

    def __call__(self, done: int, total: int) -> None:
        if not self.exact and total:
            self.total = self.base + total
        self.last = done
        now = time.monotonic()
        absolute = self.base + done
        dt = now - self.t0
        if dt >= 0.5:
            inst = (absolute - self.b0) / dt
            self.speed = inst if self.speed == 0 else 0.7 * self.speed + 0.3 * inst
            self.t0, self.b0 = now, absolute
        self.emit(Event(self.c.id, "downloading", absolute, self.total, speed=self.speed))

    def next_file(self, size: int) -> None:
        self.base += size or getattr(self, "last", 0)
        self.last = 0


def install(c: Component, emit: Listener | None = None, cancel: threading.Event | None = None,
            home: Path | None = None, keep_cache: bool = False) -> Status:
    """Download, check and unpack one component. Raises on failure; ``emit`` hears every step."""
    home = home or components_home()
    emit = emit or (lambda e: None)
    if not c.supported():
        raise fetch.DownloadError(f"{c.name} is not available for this platform")
    emit(Event(c.id, "resolving", 0, c.size, "finding the download"))
    files, version = resolve(c)
    dest = dest_of(c, home)
    cache = home / CACHE / c.id
    meter = _Meter(c, files, emit)
    fetched = []
    for f in files:
        target = cache / (f.path or Path(f.url).name)
        fetch.download(f.url, target, size=f.size or None, sha256=f.sha256 or None, progress=meter, cancel=cancel)
        meter.next_file(f.size)
        fetched.append((f, target))
    emit(Event(c.id, "unpacking", meter.total, meter.total, "unpacking"))
    if cancel is not None and cancel.is_set():
        raise fetch.Cancelled(c.id)
    archives = [(f, t) for f, t in fetched if f.extract is not None]
    plain = [(f, t) for f, t in fetched if f.extract is None]
    names: list[str] = []
    if archives:
        # unpack beside the destination, then swap it in, so a failed unpack leaves the old version working
        staging = dest.with_name(dest.name + ".staging")
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True)
        for f, t in archives:
            names += _unpack(t, staging, f.extract or {})
        for f, t in plain:
            shutil.copy2(t, staging / f.path)
            names.append(f.path)
        if dest.exists():
            for keep in c.preserve:  # e.g. ComfyUI's models: an update must not delete what the user added
                old, new = dest / keep, staging / keep
                if old.exists():
                    shutil.rmtree(new, ignore_errors=True)
                    new.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(old, new)
            shutil.rmtree(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        os.replace(staging, dest)
        for pattern in c.drop:
            for p in list(dest.glob(pattern)):
                if p.is_file():
                    p.unlink()
                    rel = p.relative_to(dest).as_posix()
                    names = [n for n in names if n != rel]
    else:
        # loose files (models) go into a folder that may hold other things: only our files are touched
        dest.mkdir(parents=True, exist_ok=True)
        for f, t in plain:
            out = dest / f.path
            out.parent.mkdir(parents=True, exist_ok=True)
            if keep_cache:
                shutil.copy2(t, out)
            else:
                os.replace(t, out)
            names.append(f.path)
    if c.source == "python-tool":
        from . import python_tool

        names += python_tool.setup(c, dest, home, emit, cancel, read_settings(home))
    marker = _marker(home, c.id)
    marker.parent.mkdir(parents=True, exist_ok=True)
    try:
        stored = dest.relative_to(home).as_posix()
    except ValueError:
        stored = str(dest)
    marker.write_text(json.dumps({"id": c.id, "version": version, "dest": stored, "files": sorted(names)},
                                 indent=2), encoding="utf-8")
    if not keep_cache:
        shutil.rmtree(cache, ignore_errors=True)
    st = status(c, home)
    emit(Event(c.id, "done", meter.total, meter.total, f"installed {version}".strip()))
    return st


def uninstall(c: Component, home: Path | None = None) -> bool:
    """Remove a downloaded component (never a bundled one). Returns whether anything was removed."""
    home = home or components_home()
    m = _read_marker(home, c)
    marker = _marker(home, c.id)
    if m is None:
        marker.unlink(missing_ok=True)
        return False
    dest = Path(m["dest"])
    if c.uses_comfyui:
        for f in m["files"]:
            (dest / f).unlink(missing_ok=True)
    else:
        shutil.rmtree(dest, ignore_errors=True)
    marker.unlink(missing_ok=True)
    return True


def install_many(components: Iterable[Component], emit: Listener | None = None,
                 cancel: threading.Event | None = None, workers: int = WORKERS, home: Path | None = None
                 ) -> dict[str, str | None]:
    """Install several at once. Returns {id: None if it worked, else the reason}. One failure stops no other."""
    emit = emit or (lambda e: None)
    comps = list(components)
    lock = threading.Lock()

    def safe(e: Event) -> None:
        with lock:
            emit(e)

    for c in comps:
        safe(Event(c.id, "queued", 0, c.size))
    # ComfyUI first: models that go into "{comfyui}" then land in the ComfyUI it just installed
    first = [c for c in comps if c.id == "comfyui"]

    def one(c: Component) -> str | None:
        try:
            install(c, safe, cancel, home)
            return None
        except fetch.Cancelled:
            safe(Event(c.id, "cancelled", message="stopped; it resumes where it left off"))
            return "cancelled"
        except Exception as e:  # noqa: BLE001 - every failure is reported in the window, per component
            safe(Event(c.id, "failed", message=str(e)))
            return str(e)

    done = {c.id: one(c) for c in first}
    rest = [c for c in comps if c.id not in done]
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        results = list(pool.map(one, rest))
    done.update({c.id: r for c, r in zip(rest, results, strict=True)})
    return {c.id: done[c.id] for c in comps}


__all__ = ["Event", "Status", "activate", "bundled_home", "check_updates", "comfyui_command", "comfyui_dir", "components_home",
           "dest_of", "env_for", "install", "install_many", "located", "missing_required", "pinned_version", "read_settings",
           "resolve", "start_comfyui", "status", "uninstall", "write_settings"]

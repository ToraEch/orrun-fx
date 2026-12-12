# SPDX-License-Identifier: GPL-3.0-or-later
"""Read and check ``components.toml``: the list of outside tools and models Orrun FX and InsideOut fetch."""

from __future__ import annotations

import os
import platform
import re
import sys
import tomllib
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

SOURCES = ("url", "github-release", "github-commit", "python-tool")
PRODUCTS = ("orrun-fx", "insideout")
PLATFORMS = ("windows", "linux", "macos")
_SHA = re.compile(r"^[0-9a-f]{64}$")
_ID = re.compile(r"^[a-z0-9][a-z0-9-]*$")


class ManifestError(ValueError):
    """components.toml breaks a rule (see docs/COMPONENTS.md)."""


@dataclass(frozen=True)
class FileSpec:
    url: str
    sha256: str
    size: int
    path: str = ""  # file name under dest (archives: unused, they are unpacked)
    extract: dict | None = None  # {"strip": "prefix/", "keep": ["glob", ...]} for zip and tar archives
    checksums: str = ""  # instead of sha256: the publisher's sha256sum list, read at install time
    platforms: tuple[str, ...] = PLATFORMS  # machines this file is for (one file per platform is fine)

    def supported(self, plat: str | None = None) -> bool:
        return (plat or this_platform()) in self.platforms


@dataclass(frozen=True)
class Component:
    id: str
    name: str
    purpose: str
    group: str
    product: str
    licence: str
    licence_url: str
    source: str
    dest: str
    version: str = ""
    homepage: str = ""
    required: bool = False
    redistribute: bool = False
    bundle: bool = False
    accept_licence: bool = False
    platforms: tuple[str, ...] = PLATFORMS
    files: tuple[FileSpec, ...] = ()
    repo: str = ""
    tag: str = "latest"
    commit: str = ""  # github-commit: the pinned commit whose source zip is fetched
    extract: dict | None = None  # github-release / github-commit: unpack rules for the fetched archive
    preserve: tuple[str, ...] = ()  # folders (under dest) an update keeps, such as user models
    asset: str = ""
    skip_tags: tuple[str, ...] = ()
    only_tags: tuple[str, ...] = ()  # keep only releases whose tag starts with one of these
    fallback_repo: str = ""  # releases looked up here when ``repo`` has none for this machine yet
    approx_size: int = 0
    python: str = ""  # python-tool: the Python version for its own environment
    packages: tuple[str, ...] = ()  # python-tool: pip requirement specs
    packages_no_deps: tuple[str, ...] = ()  # python-tool: installed last with --no-deps
    torch_backend: str = ""  # python-tool: PyTorch wheel flavour for uv (cu128, cpu, auto)
    tree: dict | None = None  # python-tool: {repo, commit, strip, requirements}: source unpacked to <dest>/src
    hf: tuple[dict, ...] = ()  # python-tool: [{repo, revision, allow, into, gated}] fetched ahead of time
    manual: tuple[dict, ...] = ()  # python-tool: [{name, url, into, why}] files the user downloads by hand
    drop: tuple[str, ...] = ()  # globs (under dest) deleted after unpacking; say why in the manifest
    env: dict = field(default_factory=dict)
    modules: tuple[str, ...] = ()
    pins: dict = field(default_factory=dict)
    locate: str = ""  # module:function returning the path of a copy the user installed themselves, or None

    @property
    def size(self) -> int:
        """Bytes to download: exact for url components, an estimate for GitHub releases."""
        return sum(f.size for f in self.files if f.supported()) or self.approx_size

    def supported(self, plat: str | None = None) -> bool:
        return (plat or this_platform()) in self.platforms

    @property
    def uses_comfyui(self) -> bool:
        return "{comfyui}" in self.dest


@dataclass(frozen=True)
class Manifest:
    components: tuple[Component, ...]
    network: dict

    def get(self, cid: str) -> Component:
        for c in self.components:
            if c.id == cid:
                return c
        raise KeyError(f"no component {cid!r}; known: {', '.join(c.id for c in self.components)}")

    def __iter__(self):
        return iter(self.components)

    def for_platform(self, plat: str | None = None) -> list[Component]:
        return [c for c in self.components if c.supported(plat)]


def this_platform() -> str:
    if sys.platform.startswith("win"):
        return "windows"
    if sys.platform == "darwin":
        return "macos"
    return "linux"


def platform_tokens() -> dict[str, str]:
    """Words a manifest path may use, filled in for this machine."""
    plat = this_platform()
    arm = platform.machine().lower() in ("arm64", "aarch64")
    steam = {"windows": "windows-x64", "macos": "osx", "linux": "linux-arm64" if arm else "linux-x64"}[plat]
    return {"platform": plat, "steam_platform": steam, "exe": ".exe" if plat == "windows" else ""}


def _file(c: str, d: dict) -> FileSpec:
    unknown = set(d) - {"url", "sha256", "size", "path", "extract", "checksums", "platforms"}
    if unknown:
        raise ManifestError(f"{c}: unknown file fields {sorted(unknown)}")
    listed = bool(d.get("checksums"))
    for k in ("url",) if listed else ("url", "sha256", "size"):
        if k not in d:
            raise ManifestError(f"{c}: a file needs {k}")
    if not str(d["url"]).startswith("https://"):
        raise ManifestError(f"{c}: {d['url']} is not https")
    if listed:
        if "sha256" in d:
            raise ManifestError(f"{c}: give sha256 or checksums for {d['url']}, not both")
        if not str(d["checksums"]).startswith("https://"):
            raise ManifestError(f"{c}: checksums for {d['url']} must be an https link")
    elif not _SHA.match(str(d["sha256"])):
        raise ManifestError(f"{c}: sha256 of {d['url']} must be 64 lower-case hex digits")
    size = d.get("size", 0)
    if not isinstance(size, int) or size < 0 or (size == 0 and not listed):
        raise ManifestError(f"{c}: size of {d['url']} must be a positive whole number of bytes")
    plats = tuple(d.get("platforms", PLATFORMS))
    if set(plats) - set(PLATFORMS):
        raise ManifestError(f"{c}: file platforms must be among {PLATFORMS}")
    if "extract" not in d and not d.get("path"):
        raise ManifestError(f"{c}: {d['url']} needs a path (its file name) or extract rules")
    if d.get("path") and (os.path.isabs(d["path"]) or ".." in Path(d["path"]).parts):
        raise ManifestError(f"{c}: path {d['path']!r} must stay inside dest")
    return FileSpec(url=d["url"], sha256=d.get("sha256", ""), size=size, path=d.get("path", ""),
                    extract=d.get("extract"), checksums=d.get("checksums", ""), platforms=plats)


_FIELDS = {f for f in Component.__dataclass_fields__}  # noqa: C416


def _component(d: dict) -> Component:
    cid = d.get("id", "?")
    unknown = set(d) - _FIELDS
    if unknown:
        raise ManifestError(f"{cid}: unknown fields {sorted(unknown)}")
    for k in ("id", "name", "purpose", "group", "product", "licence", "licence_url", "source", "dest"):
        if not d.get(k):
            raise ManifestError(f"{cid}: {k} is required")
    if not _ID.match(cid):
        raise ManifestError(f"{cid}: ids are lower-case words joined by '-'")
    if d["product"] not in PRODUCTS:
        raise ManifestError(f"{cid}: product must be one of {PRODUCTS}")
    if d["source"] not in SOURCES:
        raise ManifestError(f"{cid}: source must be one of {SOURCES}")
    if not d["licence_url"].startswith("https://"):
        raise ManifestError(f"{cid}: licence_url must be an https link")
    if d.get("bundle") and not d.get("redistribute"):
        raise ManifestError(f"{cid}: bundle = true needs redistribute = true (the licence must allow shipping it)")
    if not (d["dest"].startswith("{components}") or d["dest"].startswith("{comfyui}")):
        raise ManifestError(f"{cid}: dest must start with {{components}} or {{comfyui}}")
    plats = tuple(d.get("platforms", PLATFORMS))
    if set(plats) - set(PLATFORMS):
        raise ManifestError(f"{cid}: platforms must be among {PLATFORMS}")
    files = tuple(_file(cid, f) for f in d.get("files", ()))
    if d["source"] == "url" and not files:
        raise ManifestError(f"{cid}: a url component needs at least one [[component.files]]")
    if d["source"] == "python-tool":
        if files:
            raise ManifestError(f"{cid}: a python-tool component has no files list")
        t = d.get("tree")
        if t is not None and (not t.get("repo") or not re.fullmatch(r"[0-9a-f]{40}", str(t.get("commit", "")))):
            raise ManifestError(f"{cid}: tree needs repo and a 40-digit commit")
        for h in d.get("hf", ()):
            if "/" not in str(h.get("repo", "")):
                raise ManifestError(f"{cid}: each hf entry needs repo = \"org/name\"")
            if h.get("requirements") and not h.get("into"):
                raise ManifestError(f"{cid}: an hf entry with requirements needs into (a folder under dest)")
        for m in d.get("manual", ()):
            if not (m.get("name") and str(m.get("url", "")).startswith("https://") and "into" in m):
                raise ManifestError(f"{cid}: each manual file needs name, an https url and into")
        if not (d.get("packages") or d.get("packages_no_deps") or t or d.get("hf")):
            raise ManifestError(f"{cid}: a python-tool needs packages, a tree or hf models")
    if d.get("locate") and ":" not in d["locate"]:
        raise ManifestError(f"{cid}: locate must name a finder as module:function")
    if d["source"] == "github-commit":
        if files or not d.get("repo") or not re.fullmatch(r"[0-9a-f]{40}", str(d.get("commit", ""))):
            raise ManifestError(f"{cid}: a github-commit component needs repo and a 40-digit commit, no files")
    if d["source"] == "github-release":
        if files:
            raise ManifestError(f"{cid}: a github-release component picks its asset at install time; drop files")
        if not d.get("repo") or not d.get("asset"):
            raise ManifestError(f"{cid}: a github-release component needs repo and asset (module:function)")
        if ":" not in d["asset"]:
            raise ManifestError(f"{cid}: asset must name a picker as module:function")
    return Component(**{**d, "platforms": plats, "files": files, "modules": tuple(d.get("modules", ())),
                        "skip_tags": tuple(d.get("skip_tags", ())), "only_tags": tuple(d.get("only_tags", ())),
                        "drop": tuple(d.get("drop", ())), "packages": tuple(d.get("packages", ())),
                        "packages_no_deps": tuple(d.get("packages_no_deps", ())), "hf": tuple(d.get("hf", ())),
                        "manual": tuple(d.get("manual", ())),
                        "preserve": tuple(d.get("preserve", ()))})


def parse(text: str) -> Manifest:
    data = tomllib.loads(text)
    if data.get("schema") != 1:
        raise ManifestError("components.toml: schema must be 1")
    comps = tuple(_component(c) for c in data.get("component", []))
    ids = [c.id for c in comps]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        raise ManifestError(f"duplicate component ids: {sorted(dup)}")
    return Manifest(components=comps, network=dict(data.get("network", {})))


def manifest_text() -> str:
    override = os.environ.get("ORRUNFX_COMPONENTS_MANIFEST")
    if override:
        return Path(override).read_text(encoding="utf-8")
    return resources.files("orrunfx.components").joinpath("components.toml").read_text(encoding="utf-8")


def load() -> Manifest:
    """The manifest shipped with this build (``ORRUNFX_COMPONENTS_MANIFEST`` points at another, for tests)."""
    return parse(manifest_text())


__all__ = ["Component", "FileSpec", "Manifest", "ManifestError", "load", "parse", "platform_tokens", "this_platform"]

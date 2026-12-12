# SPDX-License-Identifier: GPL-3.0-or-later
"""Fetch Hugging Face model repos with our downloader, straight into the layout ``huggingface_hub`` reads.

Tools such as Qwen3-TTS and Stable Audio 3 call ``from_pretrained("org/name")``, which looks in the
Hugging Face cache (``$HF_HOME/hub``) before it downloads anything. Setup fills that cache ahead of time,
so the first run needs no network and every byte shows on the tool's progress bar:

    hub/models--org--name/snapshots/<commit>/<path>    the file itself (as huggingface_hub stores files
                                                       where symlinks are not allowed, as on most Windows PCs)
    hub/models--org--name/refs/<revision>              the commit the revision pointed at

The file list, sizes and LFS sha256s come from the Hub's API at install time, pinned to one commit, and
each file is checked against them. Gated repos (Stable Audio 3) need a token from an account that has
accepted the model's licence on its page; it is read from ``HF_TOKEN``, the setup window's settings, or
the token ``hf auth login`` saved.
"""

from __future__ import annotations

import fnmatch
import json
import os
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from . import fetch


def endpoint() -> str:
    return os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")


def token(settings: dict | None = None) -> str | None:
    t = os.environ.get("HF_TOKEN") or (settings or {}).get("hf_token")
    if t:
        return t
    # the login file, where huggingface_hub keeps it: HF_TOKEN_PATH, else $HF_HOME/token (one place only)
    home = os.environ.get("HF_HOME") or str(Path.home() / ".cache" / "huggingface")
    path = Path(os.environ.get("HF_TOKEN_PATH") or Path(home) / "token")
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return text or None


@dataclass(frozen=True)
class RepoFile:
    path: str
    size: int
    sha256: str  # LFS files; "" for small git files (checked by size only)
    blob: str  # name under blobs/: the sha256, or the git object id


class HubError(fetch.DownloadError):
    pass


def _get(url: str, tok: str | None) -> object:
    headers = {"User-Agent": fetch.USER_AGENT}
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:  # noqa: S310
            return json.load(r)
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise HubError(f"{url}: Hugging Face refused ({e.code}). This model is gated: accept its licence on "
                           "its Hugging Face page while signed in, then give setup a token (Settings, Access "
                           "Tokens, read).") from e
        raise HubError(f"{url}: HTTP {e.code}") from e


def plan(repo: str, revision: str = "main", allow: list[str] | None = None, tok: str | None = None
         ) -> tuple[str, list[RepoFile]]:
    """The commit ``revision`` points at, and the files to fetch from it."""
    q = urllib.parse.quote
    info = _get(f"{endpoint()}/api/models/{repo}/revision/{q(revision, safe='')}", tok)
    commit = info["sha"]
    tree = _get(f"{endpoint()}/api/models/{repo}/tree/{commit}?recursive=true", tok)
    files = []
    for e in tree:
        if e.get("type") != "file":
            continue
        if allow and not any(fnmatch.fnmatch(e["path"], a) for a in allow):
            continue
        lfs = e.get("lfs") or {}
        sha = lfs.get("oid", "")
        files.append(RepoFile(e["path"], int(lfs.get("size", e.get("size", 0))), sha, sha or e["oid"]))
    if not files:
        raise HubError(f"{repo}@{revision}: no files match {allow}")
    return commit, files


def repo_dir(hf_home: Path, repo: str) -> Path:
    return hf_home / "hub" / ("models--" + repo.replace("/", "--"))


def fetch_repo(repo: str, hf_home: Path, *, revision: str = "main", allow: list[str] | None = None,
               tok: str | None = None, into: Path | None = None,
               progress: Callable[[int, int], None] | None = None, cancel: threading.Event | None = None
               ) -> tuple[str, int]:
    """Fetch the files into the cache (or into a plain folder ``into``). Returns (commit, bytes)."""
    commit, files = plan(repo, revision, allow, tok)
    total = sum(f.size for f in files)
    base = 0
    headers = {"Authorization": f"Bearer {tok}"} if tok else {}
    rd = repo_dir(hf_home, repo)
    for f in files:
        url = f"{endpoint()}/{repo}/resolve/{commit}/{urllib.parse.quote(f.path)}"
        target = (into / f.path) if into is not None else (rd / "snapshots" / commit / f.path)
        fetch.download(url, target, size=f.size, sha256=f.sha256 or None, headers=headers, cancel=cancel,
                       progress=(lambda d, t, b=base: progress(b + d, total)) if progress else None)
        base += f.size
    if into is None:
        (rd / "refs").mkdir(parents=True, exist_ok=True)
        (rd / "refs" / revision).write_text(commit, encoding="utf-8")
    if progress:
        progress(total, total)
    return commit, total


__all__ = ["HubError", "RepoFile", "endpoint", "fetch_repo", "plan", "repo_dir", "token"]

# SPDX-License-Identifier: GPL-3.0-or-later
"""Download one file the careful way: resumable, retried, size- and sha256-checked, cancellable.

A download writes ``<target>.part`` and renames it only once its size and sha256 match, so a
half-written file never looks finished. Stopping (cancel, a dropped connection, closing the app)
keeps the ``.part``; the next try asks the server for the rest with an HTTP Range request.
Progress goes to a callback as (bytes done, bytes total) at most ``PROGRESS_EVERY`` seconds apart.
Plain ``urllib``, so it honours the system's HTTPS proxy settings and needs no extra package.
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

CHUNK = 1 << 20
PROGRESS_EVERY = 0.1  # seconds
RETRIES = 4
TIMEOUT = 60  # seconds without data before a try counts as failed
USER_AGENT = "orrunfx-components"

Progress = Callable[[int, int], None]


class Cancelled(Exception):
    """The user stopped the download."""


class DownloadError(Exception):
    """The file could not be fetched, or what arrived is not the file the manifest describes."""


def _sha256_of(path: Path, h=None) -> hashlib._Hash:  # type: ignore[name-defined]
    h = h or hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h


def download(url: str, target: Path, *, size: int | None = None, sha256: str | None = None,
             progress: Progress | None = None, cancel: threading.Event | None = None,
             headers: dict | None = None, retries: int = RETRIES, backoff: float = 2.0) -> Path:
    """Fetch ``url`` into ``target``. Returns ``target``. A finished, matching ``target`` is kept as it is."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and (size is None or target.stat().st_size == size) and (
            sha256 is None or _sha256_of(target).hexdigest() == sha256):
        if progress:
            n = target.stat().st_size
            progress(n, n)
        return target
    part = target.with_name(target.name + ".part")
    if size == 0:  # an empty file (an __init__.py in a model repo): nothing to fetch, but it must exist
        part.touch()
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        if cancel is not None and cancel.is_set():
            raise Cancelled(url)
        try:
            _try(url, part, size, progress, cancel, headers or {})
            break
        except Cancelled:
            raise
        except _Restart:
            part.unlink(missing_ok=True)
            last_error = DownloadError(f"{url}: the server sent more than expected; starting again")
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            if isinstance(e, urllib.error.HTTPError) and e.code == 416:  # our .part is no prefix of the file
                part.unlink(missing_ok=True)
            if isinstance(e, urllib.error.HTTPError) and e.code in (401, 403, 404, 410):
                raise DownloadError(f"{url}: HTTP {e.code} {e.reason}") from e
            last_error = e
        if attempt < retries:
            _sleep(backoff * (2**attempt), cancel)
    else:
        raise DownloadError(f"{url}: gave up after {retries + 1} tries: {last_error}") from last_error
    got = part.stat().st_size
    if size is not None and got != size:
        part.unlink(missing_ok=True)
        raise DownloadError(f"{url}: got {got} bytes, expected {size}")
    if sha256 is not None:
        digest = _sha256_of(part).hexdigest()
        if digest != sha256:
            part.unlink(missing_ok=True)
            raise DownloadError(f"{url}: sha256 is {digest}, expected {sha256}")
    os.replace(part, target)
    return target


class _Restart(Exception):
    pass


def _sleep(seconds: float, cancel: threading.Event | None) -> None:
    if cancel is None:
        time.sleep(seconds)
    elif cancel.wait(seconds):
        raise Cancelled("cancelled while waiting to retry")


def _try(url: str, part: Path, size: int | None, progress: Progress | None, cancel: threading.Event | None,
         headers: dict) -> None:
    have = part.stat().st_size if part.exists() else 0
    if size is not None and have > size:
        raise _Restart
    if size is not None and have == size:
        return
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **headers})
    if have:
        req.add_header("Range", f"bytes={have}-")
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:  # noqa: S310 (https URLs from the manifest)
        if have and r.status != 206:
            have = 0  # the server ignored the Range header: start from the beginning
        total = size
        if total is None:
            length = r.headers.get("Content-Length")
            total = have + int(length) if length and length.isdigit() else 0
        mode = "ab" if have else "wb"
        done, last = have, 0.0
        if progress:
            progress(done, total)
        with open(part, mode) as f:
            while True:
                if cancel is not None and cancel.is_set():
                    raise Cancelled(url)
                chunk = r.read(CHUNK)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if size is not None and done > size:
                    raise _Restart
                now = time.monotonic()
                if progress and now - last >= PROGRESS_EVERY:
                    progress(done, total)
                    last = now
        if progress:
            progress(done, max(total, done))
        if size is not None and done < size:
            raise ConnectionError(f"{url}: the connection closed at {done} of {size} bytes")


__all__ = ["Cancelled", "DownloadError", "download"]

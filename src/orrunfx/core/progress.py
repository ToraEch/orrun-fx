# SPDX-License-Identifier: GPL-3.0-or-later
"""Progress of long commands (stepping many frames, contact sheets), for whoever is waiting on them.

A command calls :func:`report` as it goes; the caller that wants to hear it wraps the call in
:func:`reporting`. The MCP server turns reports into MCP progress notifications, the app's worker shows
them in the Agent panel and serves them to a live agent. Reports go to the thread that set them up, so two
callers on two threads never hear each other.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager

Reporter = Callable[[int, int, str], None]
_local = threading.local()


def current() -> Reporter | None:
    return getattr(_local, "fn", None)


def report(done: int, total: int, message: str = "") -> None:
    fn = current()
    if fn is not None:
        try:
            fn(done, total, message)
        except Exception:  # noqa: BLE001 - a listener's hiccup must never fail the command
            pass


@contextmanager
def reporting(fn: Reporter | None) -> Iterator[None]:
    """Send this thread's reports to fn (None: to nobody) until the block ends."""
    prev = current()
    _local.fn = fn
    try:
        yield
    finally:
        _local.fn = prev

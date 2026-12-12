# SPDX-License-Identifier: GPL-3.0-or-later
"""The live link: agents work on the scene open in the running app, not on a copy.

The app starts a small HTTP endpoint on 127.0.0.1 (:class:`LiveServer`) and writes where it is, with a
random token, to a discovery file only the user can read. ``orrunfx-mcp`` finds that file and serves the
same MCP tools as always, but every call runs inside the app, on its engine, through its worker thread:
the artist sees each change in the viewport, the Activity log and the Agent panel, and agent edits sit on
the same undo history as their own.

Nothing here imports Qt. The app passes a ``dispatch(name, args)`` function that runs one command the
app's way and returns its result (or raises :class:`~orrunfx.core.commands.CommandError`).
"""

from __future__ import annotations

import functools
import hmac
import inspect
import json
import os
import secrets
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .. import __version__
from ..core import progress
from ..core.commands import COMMANDS, CommandError, Engine

MAX_REQUEST_BYTES = 64 * 1024 * 1024
CALL_TIMEOUT = 6 * 3600.0  # a long cook is a normal call; the agent waits for it like a human would


def discovery_path() -> Path:
    """Where the running app says how to reach it (ORRUNFX_LIVE_FILE overrides, for tests)."""
    if os.environ.get("ORRUNFX_LIVE_FILE"):
        return Path(os.environ["ORRUNFX_LIVE_FILE"])
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        base = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state")
    return base / "orrun-fx" / "live.json"


def jsonable(x: Any) -> Any:
    """Results as plain JSON (numpy arrays and scalars, paths and tuples included)."""
    return json.loads(json.dumps(x, default=_default, allow_nan=True))


def _default(o):
    if hasattr(o, "tolist"):
        return o.tolist()
    if isinstance(o, os.PathLike):
        return os.fspath(o)
    if isinstance(o, set | frozenset):
        return sorted(o)
    return str(o)


class LiveServer:
    """The app side: answers ``POST /call`` with one command at a time, run by ``dispatch``.

    Only callers that show the token from the discovery file are served; it binds to 127.0.0.1 only.
    """

    def __init__(self, dispatch: Callable[[str, dict], Any], port: int = 0, path: Path | None = None,
                 extra: dict[str, Callable[..., Any]] | None = None):
        self.dispatch = dispatch
        self.extra = dict(extra or {})  # tools only the app has (live_status, capture_*), by name
        self.token = secrets.token_urlsafe(32)
        self.path = path or discovery_path()
        self.calls = 0
        self.last_call: float | None = None
        self.last_client = ""
        self.on_call: Callable[[str, dict, bool, str], None] | None = None  # (name, args, ok, detail) for the UI
        self.progress: Callable[[], dict | None] = lambda: None  # the running agent command's progress
        server = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):  # quiet: the Agent panel shows calls instead
                pass

            def _reply(self, code: int, body: dict) -> None:
                data = json.dumps(body, default=_default).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _authorised(self) -> bool:
                got = self.headers.get("Authorization", "")
                if not hmac.compare_digest(got.encode(), f"Bearer {server.token}".encode()):
                    self._reply(401, {"ok": False, "error": "bad or missing token"})
                    return False
                return True

            def do_GET(self):
                if self.path not in ("/info", "/progress"):
                    self._reply(404, {"ok": False, "error": "not found"})
                elif self._authorised():
                    body = server.info() if self.path == "/info" else server.progress()
                    self._reply(200, {"ok": True, "result": body})

            def do_POST(self):
                if self.path != "/call":
                    self._reply(404, {"ok": False, "error": "not found"})
                    return
                if not self._authorised():
                    return
                n = int(self.headers.get("Content-Length") or 0)
                if n > MAX_REQUEST_BYTES:
                    self._reply(413, {"ok": False, "error": "request too large"})
                    return
                try:
                    req = json.loads(self.rfile.read(n) or b"{}")
                    name, args = req["name"], req.get("args") or {}
                    if not isinstance(name, str) or not isinstance(args, dict):
                        raise TypeError
                except (ValueError, KeyError, TypeError):
                    self._reply(400, {"ok": False, "error": "expected JSON {name, args}"})
                    return
                server.last_client = self.headers.get("X-Orrunfx-Client", "agent")
                self._reply(200, server.call(name, args))

        self.httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self._thread: threading.Thread | None = None

    def info(self) -> dict:
        return {"app": "orrun-fx", "version": __version__, "pid": os.getpid(), "port": self.port,
                "calls": self.calls, "tools": sorted(self.extra)}

    def call(self, name: str, args: dict) -> dict:
        self.calls += 1
        self.last_call = time.time()
        try:
            if name in self.extra:
                result = self.extra[name](**args)
            elif name in COMMANDS:
                result = self.dispatch(name, args)
            else:
                raise CommandError(f"unknown tool {name!r}")
            out = {"ok": True, "result": jsonable(result)}
        except CommandError as e:
            out = {"ok": False, "error": str(e), "kind": "refused"}
        except TypeError as e:
            out = {"ok": False, "error": f"bad arguments: {e}", "kind": "refused"}
        except Exception as e:  # noqa: BLE001 - never kill the server thread; the agent sees what went wrong
            out = {"ok": False, "error": f"internal error in {name}: {type(e).__name__}: {e}", "kind": "internal"}
        if self.on_call is not None:
            try:
                self.on_call(name, args, out["ok"], out.get("error", ""))
            except Exception:  # noqa: BLE001 - a UI hiccup must not fail the call
                pass
        return out

    def start(self) -> LiveServer:
        self._thread = threading.Thread(target=self.httpd.serve_forever, name="orrunfx-live", daemon=True)
        self._thread.start()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"port": self.port, "token": self.token, "pid": os.getpid(), "version": __version__}, f)
        os.replace(tmp, self.path)
        return self

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        try:
            if json.loads(self.path.read_text(encoding="utf-8")).get("token") == self.token:
                self.path.unlink()  # only our own file: a second app window may have written a newer one
        except (OSError, ValueError):
            pass


class LiveClient:
    """The agent side: calls one running app."""

    def __init__(self, port: int, token: str, client: str = "orrunfx-mcp"):
        self.url = f"http://127.0.0.1:{port}"
        self.token = token
        self.client = client
        # never through a proxy: this is a local socket
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _request(self, path: str, body: dict | None = None, timeout: float = CALL_TIMEOUT) -> dict:
        data = None if body is None else json.dumps(body, default=_default).encode()
        req = urllib.request.Request(self.url + path, data=data, method="GET" if body is None else "POST",
                                     headers={"Authorization": f"Bearer {self.token}", "X-Orrunfx-Client": self.client,
                                              "Content-Type": "application/json"})  # fmt: skip
        try:
            with self._opener.open(req, timeout=timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            try:
                return json.loads(e.read())
            except ValueError:
                return {"ok": False, "error": f"HTTP {e.code}"}
        except (OSError, ValueError) as e:
            raise CommandError(f"the orrun-fx app stopped answering ({e}); is it still open?") from None

    def info(self, timeout: float = 2.0) -> dict:
        out = self._request("/info", timeout=timeout)
        if not out.get("ok"):
            raise CommandError(out.get("error", "no answer"))
        return out["result"]

    def progress(self) -> dict | None:
        out = self._request("/progress", timeout=2.0)
        return out.get("result") if out.get("ok") else None

    def call(self, name: str, args: dict | None = None) -> Any:
        """Run one tool in the app. While it runs, its progress is passed on to this thread's reporter."""
        tell = progress.current()
        if tell is None:
            out = self._request("/call", {"name": name, "args": args or {}})
        else:
            box: dict = {}

            def run():
                try:
                    box["out"] = self._request("/call", {"name": name, "args": args or {}})
                except CommandError as e:
                    box["error"] = e

            t = threading.Thread(target=run, daemon=True)
            t.start()
            last = None
            while t.is_alive():
                t.join(0.3)
                if t.is_alive():
                    try:
                        p = self.progress()
                    except CommandError:
                        p = None
                    if p and p.get("command") == name and p.get("total") and p != last:
                        last = p
                        tell(int(p["done"]), int(p["total"]), str(p.get("message", "")))
            if "error" in box:
                raise box["error"]
            out = box["out"]
        if out.get("ok"):
            return out["result"]
        raise CommandError(out.get("error", "the app refused the call"))


def find_live(path: Path | None = None) -> LiveClient | None:
    """The running app, if there is one that answers with the token it wrote."""
    path = path or discovery_path()
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        client = LiveClient(int(d["port"]), str(d["token"]))
        client.info()
        return client
    except (OSError, ValueError, KeyError, TypeError, CommandError):
        return None


class RemoteEngine:
    """Looks like an :class:`Engine` to the MCP server, but every command runs in the app.

    Each command keeps the engine method's signature and help, so the tool list and schemas are identical
    to a headless server's: an agent cannot tell the difference except that the artist sees everything.
    """

    live = True

    def __init__(self, client: LiveClient):
        self.client = client

    def __getattr__(self, name: str):
        if name not in COMMANDS:
            raise AttributeError(name)
        method = getattr(Engine, name)
        sig = inspect.signature(method)
        sig = sig.replace(parameters=list(sig.parameters.values())[1:])  # drop self
        has_var_kw = any(p.kind is p.VAR_KEYWORD for p in sig.parameters.values())

        @functools.wraps(method)
        def call(*args, **kwargs):
            bound = sig.bind(*args, **kwargs)
            payload = dict(bound.arguments)
            if has_var_kw:
                payload.update(payload.pop(next(p.name for p in sig.parameters.values()
                                                if p.kind is p.VAR_KEYWORD), {}))
            return self.client.call(name, payload)

        call.__signature__ = sig
        del call.__wrapped__
        return call


class AutoEngine:
    """The engine ``orrunfx-mcp`` serves by default: the running app's when there is one, else its own.

    Every tool resolves its target at call time, so ``attach_live`` can move a session that started
    before the app was opened onto the app's scene without restarting the agent.
    """

    def __init__(self, mode: str = "auto", path: Path | None = None):
        if mode not in ("auto", "live", "headless"):
            raise ValueError(f"mode must be auto, live or headless, not {mode!r}")
        self.mode, self.path = mode, path
        self.target: Engine | RemoteEngine | None = None
        if mode != "headless":
            client = find_live(path)
            if client is not None:
                self.target = RemoteEngine(client)
            elif mode == "live":
                raise CommandError("no running orrun-fx app found (open the app, or run with --headless)")
        if self.target is None:
            self.target = Engine()

    @property
    def live(self) -> bool:
        return isinstance(self.target, RemoteEngine)

    def __getattr__(self, name: str):
        if name not in COMMANDS:
            raise AttributeError(name)
        method = getattr(Engine, name)

        @functools.wraps(method)
        def call(*args, **kwargs):
            return getattr(self.target, name)(*args, **kwargs)

        sig = inspect.signature(method)
        call.__signature__ = sig.replace(parameters=list(sig.parameters.values())[1:])
        del call.__wrapped__
        return call

    def live_status(self) -> dict:
        """Whether you are working on the scene open in the orrun-fx app (live: the artist sees every change,
        and your edits share their undo history) or on a private headless scene, and whether an app is open."""
        app = find_live(self.path) if not self.live else self.target.client
        out = {"live": self.live, "app_open": app is not None}
        if app is not None:
            try:
                out["app"] = app.info()
            except CommandError:
                out["app_open"] = False
        if not self.live:
            out["hint"] = ("call attach_live to work on the app's scene" if out["app_open"]
                           else "headless: open the orrun-fx app and call attach_live to share its scene")
        return out

    def attach_live(self, attach: bool = True) -> dict:
        """Move this session onto the scene open in the orrun-fx app (attach=true), or back to a private
        headless scene (attach=false). Work done headless is not copied: save_scene / load_scene to bring it."""
        if attach and not self.live:
            client = find_live(self.path)
            if client is None:
                raise CommandError("no running orrun-fx app found; open it first (its Agent panel shows the link)")
            self.target = RemoteEngine(client)
        elif not attach and self.live:
            self.target = Engine()
        return self.live_status()

# SPDX-License-Identifier: GPL-3.0-or-later
"""A local file server that speaks HTTP Range, and can be told to misbehave, for the downloader tests."""

from __future__ import annotations

import hashlib
import http.server
import io
import threading
import zipfile
from pathlib import Path

import pytest


class Files:
    """What the server serves, and how it behaves."""

    def __init__(self):
        self.data: dict[str, bytes] = {}
        self.ignore_range = False
        self.drop_after: int | None = None  # close the connection after this many body bytes (once per request)
        self.drops_left = 0
        self.requests: list[dict] = []
        self.status: dict[str, int] = {}
        self.slow = False  # send in small pieces with pauses, like a slow line

    def add(self, name: str, data: bytes) -> tuple[str, str, int]:
        self.data[name] = data
        return name, hashlib.sha256(data).hexdigest(), len(data)


def _handler(files: Files):
    class H(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def do_GET(self):  # noqa: N802
            name = self.path.lstrip("/")
            rng = self.headers.get("Range")
            files.requests.append({"path": name, "range": rng})
            if name in files.status:
                self.send_response(files.status[name])
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if name not in files.data:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            body = files.data[name]
            start = 0
            if rng and not files.ignore_range:
                start = int(rng.split("=")[1].split("-")[0])
                if start >= len(body):
                    self.send_response(416)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{len(body) - 1}/{len(body)}")
            else:
                self.send_response(200)
            part = body[start:]
            self.send_header("Content-Length", str(len(part)))
            self.end_headers()
            if files.drop_after is not None and files.drops_left > 0:
                files.drops_left -= 1
                self.wfile.write(part[: files.drop_after])
                self.wfile.flush()
                self.close_connection = True
                return
            if files.slow:
                import time

                for i in range(0, len(part), 16384):
                    self.wfile.write(part[i:i + 16384])
                    time.sleep(0.005)
                return
            self.wfile.write(part)

    return H


@pytest.fixture(autouse=True)
def no_real_hf_login(tmp_path_factory, monkeypatch):
    """Never let a test see the machine's own Hugging Face login: on a self-hosted runner it is real, and
    an assertion that shows it would print it into a public CI log."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("HF_TOKEN_PATH", str(tmp_path_factory.mktemp("no-hf-login") / "token"))


@pytest.fixture
def server():
    files = Files()
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _handler(files))
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    files.url = f"http://127.0.0.1:{httpd.server_address[1]}"
    yield files
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / "components"
    monkeypatch.setenv("ORRUNFX_COMPONENTS_HOME", str(h))
    monkeypatch.setenv("ORRUNFX_COMFYUI", str(tmp_path / "ComfyUI"))
    monkeypatch.delenv("ORRUNFX_BUNDLED_COMPONENTS", raising=False)
    return h


def make_zip(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for n, d in entries.items():
            z.writestr(n, d)
    return buf.getvalue()


@pytest.fixture
def zip_bytes():
    return make_zip


def write_manifest(path: Path, body: str) -> Path:
    path.write_text("schema = 1\n" + body, encoding="utf-8")
    return path

# SPDX-License-Identifier: GPL-3.0-or-later
"""The downloader: resume, retries, checks and cancel, against a local server that misbehaves on cue."""

import threading

import pytest

from orrunfx.components import fetch

BODY = bytes(range(256)) * 4096  # 1 MiB, not all one byte so offsets matter


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(fetch, "CHUNK", 64 * 1024)
    monkeypatch.setattr(fetch, "PROGRESS_EVERY", 0.0)


def test_downloads_checks_and_reports_progress(server, tmp_path):
    name, sha, size = server.add("a.bin", BODY)
    seen = []
    out = fetch.download(f"{server.url}/{name}", tmp_path / "a.bin", size=size, sha256=sha,
                         progress=lambda d, t: seen.append((d, t)), backoff=0)
    assert out.read_bytes() == BODY
    assert seen[-1] == (size, size)
    assert [d for d, _ in seen] == sorted(d for d, _ in seen)
    assert not (tmp_path / "a.bin.part").exists()


def test_resumes_from_a_partial_file(server, tmp_path):
    name, sha, size = server.add("a.bin", BODY)
    (tmp_path / "a.bin.part").write_bytes(BODY[:300_000])
    fetch.download(f"{server.url}/{name}", tmp_path / "a.bin", size=size, sha256=sha, backoff=0)
    assert (tmp_path / "a.bin").read_bytes() == BODY
    assert server.requests[-1]["range"] == "bytes=300000-"


def test_dropped_connection_is_retried_and_resumed(server, tmp_path):
    name, sha, size = server.add("a.bin", BODY)
    server.drop_after, server.drops_left = 200_000, 2
    fetch.download(f"{server.url}/{name}", tmp_path / "a.bin", size=size, sha256=sha, backoff=0)
    assert (tmp_path / "a.bin").read_bytes() == BODY
    assert len(server.requests) == 3 and server.requests[1]["range"] is not None


def test_server_that_ignores_range_starts_over(server, tmp_path):
    name, sha, size = server.add("a.bin", BODY)
    server.ignore_range = True
    (tmp_path / "a.bin.part").write_bytes(b"x" * 1000)  # junk: must not end up in the file
    fetch.download(f"{server.url}/{name}", tmp_path / "a.bin", size=size, sha256=sha, backoff=0)
    assert (tmp_path / "a.bin").read_bytes() == BODY


def test_wrong_hash_is_refused_and_not_kept(server, tmp_path):
    name, _, size = server.add("a.bin", BODY)
    with pytest.raises(fetch.DownloadError, match="sha256"):
        fetch.download(f"{server.url}/{name}", tmp_path / "a.bin", size=size, sha256="0" * 64, backoff=0)
    assert not (tmp_path / "a.bin").exists() and not (tmp_path / "a.bin.part").exists()


def test_wrong_size_is_refused(server, tmp_path):
    name, sha, size = server.add("a.bin", BODY)
    with pytest.raises(fetch.DownloadError):
        fetch.download(f"{server.url}/{name}", tmp_path / "a.bin", size=size - 10, sha256=sha, backoff=0)
    assert not (tmp_path / "a.bin").exists()


def test_missing_file_fails_at_once(server, tmp_path):
    with pytest.raises(fetch.DownloadError, match="404"):
        fetch.download(f"{server.url}/nope", tmp_path / "x", size=1, backoff=0)
    assert len(server.requests) == 1


def test_gives_up_after_the_retries(server, tmp_path):
    server.status["busy"] = 503
    with pytest.raises(fetch.DownloadError, match="gave up"):
        fetch.download(f"{server.url}/busy", tmp_path / "x", size=1, retries=2, backoff=0)
    assert len(server.requests) == 3


def test_a_finished_file_is_not_fetched_again(server, tmp_path):
    name, sha, size = server.add("a.bin", BODY)
    (tmp_path / "a.bin").write_bytes(BODY)
    fetch.download(f"{server.url}/{name}", tmp_path / "a.bin", size=size, sha256=sha)
    assert server.requests == []


def test_cancel_keeps_the_partial_file(server, tmp_path):
    name, sha, size = server.add("a.bin", BODY)
    cancel = threading.Event()

    def progress(done, total):
        if done >= 128 * 1024:
            cancel.set()

    with pytest.raises(fetch.Cancelled):
        fetch.download(f"{server.url}/{name}", tmp_path / "a.bin", size=size, sha256=sha, progress=progress,
                       cancel=cancel)
    part = tmp_path / "a.bin.part"
    assert part.exists() and 0 < part.stat().st_size < size
    fetch.download(f"{server.url}/{name}", tmp_path / "a.bin", size=size, sha256=sha)  # and it resumes
    assert (tmp_path / "a.bin").read_bytes() == BODY

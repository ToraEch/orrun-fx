# SPDX-License-Identifier: GPL-3.0-or-later
"""orrunfx-components: list, download, check and remove the outside tools and models.

  orrunfx-components list                 what there is, its licence, size and whether it is installed
  orrunfx-components install zozo ...     download and install (ids, --required or --all)
  orrunfx-components uninstall ID         remove a downloaded component
  orrunfx-components bundle --out DIR     install the installer's bundled components into DIR (CI)
  orrunfx-components updates [--install]  newer versions of what setup installed
  orrunfx-components check-links          ask every server whether each file is still there, same size
                                          and hash (CI runs it weekly and when components.toml changes)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from . import fetch
from .store import (
    Event,
    _checked,
    activate,
    check_updates,
    components_home,
    dest_of,
    install_many,
    resolve,
    status,
    uninstall,
)
from .manifest import Component, Manifest, load


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if abs(n) < 1000 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1000
    return f"{n:.1f} GB"


def _pick(m: Manifest, ids: list[str], required: bool, everything: bool) -> list[Component]:
    if everything:
        return m.for_platform()
    if required:
        return [c for c in m.for_platform() if c.required]
    return [m.get(i) for i in ids]


def cmd_list(m: Manifest, as_json: bool) -> int:
    rows = []
    for c in m:
        st = status(c)
        rows.append({"id": c.id, "name": c.name, "product": c.product, "group": c.group, "required": c.required,
                     "bundled": c.bundle, "licence": c.licence, "size": c.size, "supported": c.supported(),
                     "installed": st.installed, "where": st.where, "version": st.version or c.version})
    if as_json:
        print(json.dumps(rows, indent=2))
        return 0
    for r in rows:
        mark = "installed" if r["installed"] else ("not for this platform" if not r["supported"] else "missing")
        flag = " (required)" if r["required"] else ""
        print(f"{r['id']:<24} {mark:<10} {human(r['size']):>9}  {r['licence']:<26} {r['name']}{flag}")
    print(f"\ncomponents folder: {components_home()}")
    return 0


class _Bars:
    """One text line per component, redrawn as progress comes in."""

    def __init__(self):
        self.last: dict[str, tuple[str, int]] = {}

    def __call__(self, e: Event) -> None:
        pct = int(e.fraction * 100)
        if self.last.get(e.id) == (e.state, pct // 5) and e.state == "downloading":
            return
        self.last[e.id] = (e.state, pct // 5)
        bar = "#" * (pct // 5) + "." * (20 - pct // 5)
        speed = f" {human(e.speed)}/s" if e.speed else ""
        print(f"{e.id:<24} [{bar}] {pct:3d}% {e.state}{speed} {e.message}".rstrip(), flush=True)


def cmd_install(m: Manifest, comps: list[Component], accept: bool) -> int:
    need = [c for c in comps if c.accept_licence and not accept]
    if need:
        for c in need:
            print(f"{c.id}: read {c.licence_url}; pass --accept-licences to accept the {c.licence} licence")
        return 2
    cancel = threading.Event()
    try:
        res = install_many(comps, _Bars(), cancel)
    except KeyboardInterrupt:
        cancel.set()
        print("stopped; run it again to resume")
        return 130
    bad = {k: v for k, v in res.items() if v}
    for k, v in bad.items():
        print(f"{k}: FAILED: {v}", file=sys.stderr)
    return 1 if bad else 0


def cmd_bundle(m: Manifest, out: str) -> int:
    comps = [c for c in m.for_platform() if c.bundle]
    res = install_many(comps, _Bars(), home=Path(out))
    bad = {k: v for k, v in res.items() if v}
    for k, v in bad.items():
        print(f"{k}: FAILED: {v}", file=sys.stderr)
    return 1 if bad else 0


def _head(url: str) -> tuple[int, dict]:
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a, **k):
            return None

    opener = urllib.request.build_opener(NoRedirect)
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": fetch.USER_AGENT})
    try:
        with opener.open(req, timeout=60) as r:
            return r.status, dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers or {})


def check_file(url: str, size: int, sha256: str) -> str | None:
    """None when the server still has this exact file, else what is wrong. Follows redirects by hand so it
    can read Hugging Face's x-linked-size and x-linked-etag (the LFS sha256) on the first hop."""
    for _ in range(6):
        code, h = _head(url)
        h = {k.lower(): v for k, v in h.items()}
        if "x-linked-etag" in h:
            etag = h["x-linked-etag"].strip('"')
            got = int(h.get("x-linked-size", "0") or 0)
            if got != size:
                return f"size is now {got}, manifest says {size}"
            if etag != sha256:
                return f"sha256 is now {etag}, manifest says {sha256}"
            return None
        if code in (301, 302, 303, 307, 308) and "location" in h:
            url = urllib.parse.urljoin(url, h["location"])
            continue
        if code != 200:
            return f"HTTP {code}"
        got = int(h.get("content-length", "0") or 0)
        if got and size and got != size:
            return f"size is now {got}, manifest says {size}"
        return None
    return "too many redirects"


def cmd_check_links(m: Manifest) -> int:
    bad = 0
    for c in m:
        if c.source == "github-release":
            if not c.supported():
                continue
            try:
                files, ver = resolve(c)
                print(f"ok   {c.id}: {ver} {files[0].path} ({human(files[0].size)})")
            except Exception as e:  # noqa: BLE001
                bad += 1
                print(f"FAIL {c.id}: {e}")
            continue
        for f in c.files:
            why = check_file(f.url, f.size, f.sha256)
            if not why and f.checksums:  # the publisher's list must still name this file
                try:
                    _checked(f)
                except Exception as e:  # noqa: BLE001
                    why = str(e)
            if why:
                bad += 1
                print(f"FAIL {c.id}: {f.url}: {why}")
            else:
                print(f"ok   {c.id}: {f.url}")
    return 1 if bad else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="orrunfx-components", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("install")
    p.add_argument("ids", nargs="*")
    p.add_argument("--required", action="store_true", help="every required component")
    p.add_argument("--all", action="store_true", help="everything for this platform")
    p.add_argument("--accept-licences", action="store_true", help="accept licences that ask for it")
    p = sub.add_parser("uninstall")
    p.add_argument("id")
    p = sub.add_parser("bundle")
    p.add_argument("--out", required=True)
    sub.add_parser("check-links")
    p = sub.add_parser("updates", help="list newer versions of what setup installed")
    p.add_argument("--install", action="store_true", help="download them too")
    sub.add_parser("env", help="print the variables the app sets for installed components")
    sub.add_parser("where", help="print the components folder")
    a = ap.parse_args(argv)
    m = load()
    if a.cmd == "list":
        return cmd_list(m, a.json)
    if a.cmd == "install":
        comps = _pick(m, a.ids, a.required, a.all)
        if not comps:
            ap.error("name components, or pass --required or --all")
        return cmd_install(m, comps, a.accept_licences)
    if a.cmd == "uninstall":
        c = m.get(a.id)
        print(f"removed {dest_of(c)}" if uninstall(c) else f"{a.id} was not installed by setup")
        return 0
    if a.cmd == "bundle":
        return cmd_bundle(m, a.out)
    if a.cmd == "check-links":
        return cmd_check_links(m)
    if a.cmd == "updates":
        found = check_updates(m)
        for cid, v in found.items():
            print(f"{cid}: {status(m.get(cid)).version} -> {v}")
        if not found:
            print("everything is up to date")
        if found and a.install:
            return cmd_install(m, [m.get(cid) for cid in found], False)
        return 0
    if a.cmd == "env":
        activate(m)
        keys = sorted({k for c in m for k in c.env})
        for k in keys:
            print(f"{k}={os.environ.get(k, '')}")
        return 0
    print(components_home())
    return 0


if __name__ == "__main__":
    sys.exit(main())

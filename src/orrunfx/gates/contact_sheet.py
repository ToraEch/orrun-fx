# SPDX-License-Identifier: GPL-3.0-or-later
"""Contact sheet and small previews of a rendered gate shot.

    python -m orrunfx.gates.contact_sheet RENDERS_DIR [--cols 6] [--every 6] [--print-base64]

Writes ``contact_sheet.jpg`` (every Nth frame, small) and ``preview_fNNNN.jpg`` (four key frames at 960 px)
into RENDERS_DIR. ``--print-base64`` also prints them into the log between ``ORRUNFX-PREVIEW`` markers, so
the previews can be read back from the CI job's log where the run's artifacts cannot be downloaded.
Needs Pillow.
"""

from __future__ import annotations

import argparse
import base64
import sys
from pathlib import Path


def make(renders: Path, cols: int = 6, every: int = 6, width: int = 320) -> list[Path]:
    from PIL import Image

    frames = sorted(renders.glob("f[0-9][0-9][0-9][0-9].png"))
    if not frames:
        raise SystemExit(f"no frames fNNNN.png in {renders}")
    picked = frames[::every]
    first = Image.open(picked[0])
    h = round(width * first.height / first.width)
    rows = -(-len(picked) // cols)
    sheet = Image.new("RGB", (cols * width, rows * h), (16, 16, 16))
    for i, f in enumerate(picked):
        sheet.paste(Image.open(f).convert("RGB").resize((width, h), Image.LANCZOS), ((i % cols) * width, (i // cols) * h))
    out = [renders / "contact_sheet.jpg"]
    sheet.save(out[0], quality=85)
    n = len(frames)
    for k in sorted({0, n // 4, n // 2, (3 * n) // 4, n - 1}):
        im = Image.open(frames[k]).convert("RGB")
        im = im.resize((960, round(960 * im.height / im.width)), Image.LANCZOS)
        p = renders / f"preview_{frames[k].stem}.jpg"
        im.save(p, quality=82)
        out.append(p)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("renders")
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--every", type=int, default=6)
    ap.add_argument("--print-base64", action="store_true")
    a = ap.parse_args(argv)
    paths = make(Path(a.renders), a.cols, a.every)
    for p in paths:
        print(f"wrote {p}")
        if a.print_base64:
            data = base64.b64encode(p.read_bytes()).decode("ascii")
            print(f"ORRUNFX-PREVIEW-BEGIN {p.name}")
            for i in range(0, len(data), 4000):
                print(data[i : i + 4000])
            print(f"ORRUNFX-PREVIEW-END {p.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

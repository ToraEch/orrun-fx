# SPDX-License-Identifier: GPL-3.0-or-later
"""Draw the app icon (an orbit around a planet: orrun-fx's own mark) as a multi-size .ico and .png.

    python packaging/make_icon.py packaging/build
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QPointF, QRectF, Qt  # noqa: E402
from PySide6.QtGui import QColor, QGuiApplication, QImage, QPainter, QPen, QRadialGradient  # noqa: E402

SIZES = (16, 24, 32, 48, 64, 128, 256)


def draw(size: int) -> QImage:
    img = QImage(size, size, QImage.Format_ARGB32)
    img.fill(Qt.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    s = size / 256.0
    p.setPen(Qt.NoPen)
    p.setBrush(QColor("#1d1d1d"))
    p.drawRoundedRect(QRectF(8 * s, 8 * s, 240 * s, 240 * s), 52 * s, 52 * s)
    ring = QPen(QColor("#4772b3"), max(1.5, 14 * s), Qt.SolidLine, Qt.FlatCap)
    rect = QRectF(-104 * s, -38 * s, 208 * s, 76 * s)

    def half(start_deg: int) -> None:  # the ring passes behind the planet on top, in front below
        p.save()
        p.translate(128 * s, 128 * s)
        p.rotate(-24)
        p.setBrush(Qt.NoBrush)
        p.setPen(ring)
        p.drawArc(rect, start_deg * 16, 180 * 16)
        p.restore()

    half(0)
    g = QRadialGradient(QPointF(110 * s, 104 * s), 80 * s)
    g.setColorAt(0.0, QColor("#ffc46b"))
    g.setColorAt(1.0, QColor("#e0611a"))
    p.setPen(Qt.NoPen)
    p.setBrush(g)
    p.drawEllipse(QPointF(128 * s, 128 * s), 58 * s, 58 * s)
    half(180)
    p.end()
    return img


def main(out_dir: str) -> None:
    QGuiApplication.instance() or QGuiApplication([])
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    draw(256).save(str(out / "orrunfx.png"))
    write_ico([draw(n) for n in SIZES], out / "orrunfx.ico")


def write_ico(images, path: Path) -> None:
    """A .ico holding PNG-compressed images (Windows Vista and later read these at every size)."""
    import struct

    from PySide6.QtCore import QBuffer, QIODevice

    blobs = []
    for img in images:
        buf = QBuffer()
        buf.open(QIODevice.WriteOnly)
        img.save(buf, "PNG")
        blobs.append(bytes(buf.data()))
    head = struct.pack("<HHH", 0, 1, len(images))
    offset = 6 + 16 * len(images)
    entries = b""
    for img, blob in zip(images, blobs, strict=True):
        w = img.width() % 256  # 0 means 256
        entries += struct.pack("<BBBBHHII", w, w, 0, 0, 1, 32, len(blob), offset)
        offset += len(blob)
    path.write_bytes(head + entries + b"".join(blobs))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "packaging/build")

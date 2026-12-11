# SPDX-License-Identifier: GPL-3.0-or-later
"""Node editor: the scene drawn as a graph (see core/graph.py), styled after
Blender's node editor (GPL theme values in theme.py).

Object and collider wires follow the scene and cannot be drawn by hand;
coupling wires between solvers can be drawn and deleted, which edits the
scene's coupling rules through the command API.
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QGraphicsItem,
    QGraphicsPathItem,
    QGraphicsScene,
    QGraphicsView,
    QMenu,
)

from .theme import TOKENS

NODE_W = 170.0
HEADER_H = 24.0
ROW_H = 20.0
SOCKET_R = 5.0
# socket colours follow Blender's data-type colours
SOCKET_COLOUR = {
    "body": "#00d6a3", "fluid": "#00d6a3", "objects": "#00d6a3",
    "collider": "#a1a1a1", "colliders": "#a1a1a1",
    "state": "#6363c7", "solvers": "#6363c7",
    "coupled out": "#c7a363", "coupled in": "#c7a363",
}  # fmt: skip


class NodeItem(QGraphicsItem):
    def __init__(self, node: dict):
        super().__init__()
        self.node = node
        self.edges: list[EdgeItem] = []
        self.setFlags(QGraphicsItem.ItemIsMovable | QGraphicsItem.ItemIsSelectable
                      | QGraphicsItem.ItemSendsGeometryChanges)
        self.setPos(*node["pos"])
        rows = max(len(node["inputs"]), len(node["outputs"]), 1)
        self.h = HEADER_H + rows * ROW_H + 8
        tip = {"object": f"{node['title']}: simulated by the {node.get('solver')} solver",
               "collider": "Static collider for every solver", "solver": "Steps its objects every substep",
               "output": "Everything the solvers produce: viewport, caches and renders"}
        self.setToolTip(tip.get(node["kind"], node["title"]))

    def boundingRect(self) -> QRectF:
        return QRectF(-SOCKET_R - 2, -2, NODE_W + 2 * SOCKET_R + 4, self.h + 4)

    def socket_pos(self, name: str, is_input: bool) -> QPointF:
        names = self.node["inputs"] if is_input else self.node["outputs"]
        i = names.index(name)
        return self.pos() + QPointF(0.0 if is_input else NODE_W, HEADER_H + (i + 0.5) * ROW_H + 4)

    def socket_at(self, scene_pt: QPointF) -> tuple[str, bool] | None:
        for is_input, names in ((True, self.node["inputs"]), (False, self.node["outputs"])):
            for n in names:
                p = self.socket_pos(n, is_input)
                if (p - scene_pt).manhattanLength() <= SOCKET_R * 2.2:
                    return n, is_input
        return None

    def paint(self, p: QPainter, *_):
        t = TOKENS
        p.setRenderHint(QPainter.Antialiasing)
        body = QRectF(0, 0, NODE_W, self.h)
        path = QPainterPath()
        path.addRoundedRect(body, 5, 5)
        p.fillPath(path, QColor(t["node.body"]))
        head = QPainterPath()
        head.addRoundedRect(QRectF(0, 0, NODE_W, HEADER_H), 5, 5)
        head.addRect(QRectF(0, HEADER_H / 2, NODE_W, HEADER_H / 2))
        p.fillPath(head.simplified(), QColor(t[f"node.{self.node['class']}"]))
        outline = QColor(t["select"]) if self.isSelected() else QColor(255, 255, 255, 38)
        p.setPen(QPen(outline, 2 if self.isSelected() else 1))
        p.setBrush(Qt.NoBrush)
        p.drawPath(path)
        f = QFont(p.font())
        f.setPixelSize(t["size.sm"])
        f.setBold(True)
        p.setFont(f)
        p.setPen(QColor(t["text"]))
        p.drawText(QRectF(10, 0, NODE_W - 20, HEADER_H), Qt.AlignVCenter | Qt.AlignLeft, self.node["title"])
        f.setBold(False)
        f.setPixelSize(t["size.xs"])
        p.setFont(f)
        for is_input, names in ((True, self.node["inputs"]), (False, self.node["outputs"])):
            for i, n in enumerate(names):
                y = HEADER_H + (i + 0.5) * ROW_H + 4
                x = 0.0 if is_input else NODE_W
                p.setPen(QPen(QColor(0, 0, 0, 160), 1))
                p.setBrush(QColor(SOCKET_COLOUR.get(n, "#a1a1a1")))
                p.drawEllipse(QPointF(x, y), SOCKET_R, SOCKET_R)
                p.setPen(QColor(t["text.dim"]))
                r = QRectF(12, y - ROW_H / 2, NODE_W - 24, ROW_H)
                p.drawText(r, Qt.AlignVCenter | (Qt.AlignLeft if is_input else Qt.AlignRight), n.capitalize())

    def itemChange(self, change, value):
        if change == QGraphicsItem.ItemPositionHasChanged:
            for e in self.edges:
                e.update_path()
        return super().itemChange(change, value)


class EdgeItem(QGraphicsPathItem):
    def __init__(self, edge: dict, a: NodeItem, b: NodeItem):
        super().__init__()
        self.edge, self.a, self.b = edge, a, b
        a.edges.append(self)
        b.edges.append(self)
        self.setZValue(-1)
        self.fixed = edge["fixed"]
        self.setFlag(QGraphicsItem.ItemIsSelectable, not self.fixed)
        if not self.fixed:
            self.setToolTip(f"Coupling: {edge['from'][7:]} → {edge['to'][7:]} ({edge.get('mode', '')}). "
                            "Select and press X to remove")
        self.update_path()

    def update_path(self):
        self.setPath(wire(self.a.socket_pos(self.edge["out"], False), self.b.socket_pos(self.edge["in"], True)))

    def paint(self, p, option, widget=None):
        colour = QColor(SOCKET_COLOUR.get(self.edge["out"], "#a1a1a1"))
        if self.fixed:
            colour.setAlpha(110)
        if self.isSelected():
            colour = QColor(TOKENS["text.hi"])
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor(0, 0, 0, 140), 4))
        p.drawPath(self.path())
        p.setPen(QPen(colour, 2))
        p.drawPath(self.path())


def wire(a: QPointF, b: QPointF) -> QPainterPath:
    path = QPainterPath(a)
    dx = max(40.0, abs(b.x() - a.x()) * 0.5)
    path.cubicTo(a + QPointF(dx, 0), b - QPointF(dx, 0), b)
    return path


class NodeView(QGraphicsView):
    objectSelected = Signal(object)  # object name, or None
    nodesMoved = Signal(dict)  # node id -> [x, y]
    couplingAdded = Signal(str, str)  # source solver, target solver
    couplingRemoved = Signal(str, str)
    addRequested = Signal(str)  # "rigid_box" | "fluid_block"
    message = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setRenderHint(QPainter.Antialiasing)
        self.setDragMode(QGraphicsView.RubberBandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setFrameShape(QGraphicsView.NoFrame)
        self.setFocusPolicy(Qt.StrongFocus)
        self.items_by_id: dict[str, NodeItem] = {}
        self.edges: list[EdgeItem] = []
        self._pan = None
        self._wire = None  # (node, socket name, temp path item) while drawing a coupling
        self._press_pos: dict[str, QPointF] = {}
        self._syncing = False
        self.user_view = False  # until the user zooms or pans, the view keeps everything framed
        self.scene().selectionChanged.connect(self._on_selection)

    # -- model --------------------------------------------------------------------------------
    def set_graph(self, graph: dict) -> None:
        selected = {i.node["id"] for i in self.items_by_id.values() if i.isSelected()}
        self._syncing = True
        self.scene().clear()
        self.items_by_id, self.edges = {}, []
        for n in graph["nodes"]:
            item = NodeItem(n)
            self.scene().addItem(item)
            item.setSelected(n["id"] in selected)
            self.items_by_id[n["id"]] = item
        for e in graph["edges"]:
            a, b = self.items_by_id.get(e["from"]), self.items_by_id.get(e["to"])
            if a and b:
                edge = EdgeItem(e, a, b)
                self.scene().addItem(edge)
                self.edges.append(edge)
        self._syncing = False
        r = self.scene().itemsBoundingRect().adjusted(-400, -300, 400, 300)
        self.setSceneRect(r)
        if not self.user_view:
            self.frame_all()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if not self.user_view:
            self.frame_all()

    def select_object(self, name: str | None) -> None:
        self._syncing = True
        for item in self.items_by_id.values():
            item.setSelected(name is not None and item.node.get("object") == name)
        self._syncing = False

    def selected_coupling(self) -> tuple[str, str] | None:
        for e in self.edges:
            if e.isSelected() and not e.fixed:
                return e.edge["from"][7:], e.edge["to"][7:]
        return None

    def frame_all(self) -> None:
        r = self.scene().itemsBoundingRect().adjusted(-40, -40, 40, 40)
        if r.isValid():
            self.fitInView(r, Qt.KeepAspectRatio)
            s = self.transform().m11()
            if s > 1.2 or s < 0.75:  # stay readable: never smaller than 75 %, never bigger than 120 %
                self.resetTransform()
                k = min(max(s, 0.75), 1.2)
                self.scale(k, k)
                self.centerOn(r.center())

    def _on_selection(self) -> None:
        if self._syncing:
            return
        objs = [i.node["object"] for i in self.items_by_id.values() if i.isSelected() and "object" in i.node]
        self.objectSelected.emit(objs[0] if objs else None)

    # -- drawing ---------------------------------------------------------------------------------
    def drawBackground(self, p: QPainter, rect: QRectF) -> None:
        p.fillRect(rect, QColor(TOKENS["node.back"]))
        step = 24
        p.setPen(QPen(QColor(TOKENS["node.grid"]), 2))
        x0, y0 = int(rect.left()) - int(rect.left()) % step, int(rect.top()) - int(rect.top()) % step
        pts = [QPointF(x, y) for x in range(x0, int(rect.right()) + 1, step) for y in range(y0, int(rect.bottom()) + 1, step)]
        if len(pts) < 40000:
            p.drawPoints(pts)

    # -- interaction ------------------------------------------------------------------------------
    def mousePressEvent(self, e):
        if e.button() == Qt.MiddleButton or (e.button() == Qt.LeftButton and e.modifiers() & Qt.AltModifier):
            self._pan = e.position()
            self.user_view = True
            self.setCursor(Qt.ClosedHandCursor)
            return
        if e.button() == Qt.LeftButton:
            sp = self.mapToScene(e.position().toPoint())
            for item in self.items_by_id.values():
                hit = item.socket_at(sp)
                if hit:
                    name, is_input = hit
                    if is_input or name != "coupled out":
                        self.message.emit("Only coupling wires (Coupled out → Coupled in) are drawn by hand; "
                                          "the others follow the scene")
                        return
                    tmp = QGraphicsPathItem()
                    tmp.setPen(QPen(QColor(SOCKET_COLOUR[name]), 2, Qt.DashLine))
                    self.scene().addItem(tmp)
                    self._wire = (item, name, tmp)
                    return
            self._press_pos = {k: QPointF(i.pos()) for k, i in self.items_by_id.items()}
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if self._pan is not None:
            d = e.position() - self._pan
            self._pan = e.position()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - int(d.x()))
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - int(d.y()))
            return
        if self._wire is not None:
            item, name, tmp = self._wire
            tmp.setPath(wire(item.socket_pos(name, False), self.mapToScene(e.position().toPoint())))
            return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        if self._pan is not None:
            self._pan = None
            self.unsetCursor()
            return
        if self._wire is not None:
            item, name, tmp = self._wire
            self._wire = None
            self.scene().removeItem(tmp)
            sp = self.mapToScene(e.position().toPoint())
            for other in self.items_by_id.values():
                hit = other.socket_at(sp)
                if hit and hit == ("coupled in", True) and other is not item:
                    self.couplingAdded.emit(item.node["solver"], other.node["solver"])
                    return
            self.message.emit("Drop the wire on another solver's Coupled in socket")
            return
        super().mouseReleaseEvent(e)
        moved = {k: [i.pos().x(), i.pos().y()] for k, i in self.items_by_id.items()
                 if k in self._press_pos and (i.pos() - self._press_pos[k]).manhattanLength() > 0.5}
        self._press_pos = {}
        if moved:
            self.nodesMoved.emit(moved)

    def wheelEvent(self, e):
        f = 1.15 ** (e.angleDelta().y() / 120.0)
        s = self.transform().m11() * f
        if 0.25 <= s <= 2.5:
            self.user_view = True
            self.scale(f, f)

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Home, Qt.Key_F):
            self.user_view = False
            self.frame_all()
        elif e.key() == Qt.Key_Tab or (e.key() == Qt.Key_A and e.modifiers() & Qt.ShiftModifier):
            self.add_menu().popup(self.mapToGlobal(self.mapFromGlobal(self.cursor().pos())))
        else:
            super().keyPressEvent(e)

    def focusNextPrevChild(self, _next: bool) -> bool:
        return False  # Tab opens the add menu instead of moving focus

    def add_menu(self) -> QMenu:
        m = QMenu(self)
        m.addSection("Add")
        m.addAction("Rigid Box", lambda: self.addRequested.emit("rigid_box"))
        m.addAction("Fluid Block", lambda: self.addRequested.emit("fluid_block"))
        return m



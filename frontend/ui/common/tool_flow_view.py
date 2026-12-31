"""工具流程视图。

基于 Qt 视图系统（QGraphicsView / QGraphicsScene / QGraphicsItem）绘制
标注工具的流程关系：
    「工具」分组节点  ──►  各工具层级（纵向先后，横向并行）

交互：
    - 单击工具节点    → 发射 tool_clicked 信号（主窗口据此打开工具基类界面）
    - 左键拖拽工具节点 → 调整先后/并行关系（松手自动归层对齐；拖拽后不自动连接后续节点）
    - 右键工具节点    → 添加 / 移除 / 配置「上一个节点」「后一个节点」关系
    - 单击/框选节点   → 选中高亮
    - 滚轮缩放、中键拖拽平移、双击空白适应视图
"""
from __future__ import annotations

import heapq
import math
from typing import Dict, List, Optional

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import (
    QColor,
    QCursor,
    QFont,
    QFontMetricsF,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
)
from PyQt6.QtWidgets import (
    QGraphicsItem,
    QGraphicsObject,
    QGraphicsScene,
    QGraphicsView,
    QMenu,
    QMessageBox,
    QStyle,
)

from frontend.tools_registry import get_tool
from frontend.ui.common.fa_icons import fa_icon, icon_pixmap, tool_icon_name
from frontend.ui.common.tool_panel import ToolPanel
from frontend.ui.theme import PRIMARY, tool_color

# ---------------------------------------------------------------------- #
# 常量与配色
# ---------------------------------------------------------------------- #
NODE_W = 160.0
NODE_H = 54.0

# 流程图中唯一的工具分组节点（通用/YOLO/Paddle 仅是工具面板内的分类标签）
DEFAULT_GROUP = "工具"
DEFAULT_ACCENT = QColor("#2563EB")

# 工具节点层级布局：纵向为先后顺序，横向为并行关系
FIRST_LEVEL_Y = 130.0     # 首个工具层级的 y 坐标
LEVEL_GAP = 96.0          # 层级（上下）间距
PARALLEL_GAP = 206.0      # 并行（左右）间距

_BG_COLOR = QColor("#F8FAFC")
_EDGE_COLOR = QColor("#B6C2D2")
_STATUS_BADGE_COLORS = {
    "pending": QColor("#F59E0B"),
    "running": QColor("#2563EB"),
    "success": QColor("#16A34A"),
    "failed": QColor("#DC2626"),
    "stale": QColor("#94A3B8"),
    "cancelled": QColor("#94A3B8"),
}
_STATUS_TEXT = {
    "idle": "待执行",
    "pending": "排队中",
    "running": "运行中",
    "success": "成功",
    "failed": "失败",
    "stale": "已过期",
    "cancelled": "已取消",
}


# ---------------------------------------------------------------------- #
# 空状态提示
# ---------------------------------------------------------------------- #
class EmptyHintItem(QGraphicsItem):
    """画布为空时的引导卡片。"""

    def __init__(self) -> None:
        super().__init__()
        self.setZValue(-5)

    def boundingRect(self) -> QRectF:
        return QRectF(-138, -74, 276, 148)

    def paint(self, painter: QPainter, option, widget=None) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.boundingRect().adjusted(2, 2, -2, -2)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#FFFFFF"))
        painter.drawRoundedRect(rect, 16, 16)

        border = QPen(QColor("#DCE4EF"), 1.2)
        border.setStyle(Qt.PenStyle.DashLine)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(border)
        painter.drawRoundedRect(rect, 16, 16)

        # 图标胶囊
        chip = QRectF(-22, rect.top() + 20, 44, 44)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#EFF6FF"))
        painter.drawRoundedRect(chip, 13, 13)
        pm = icon_pixmap("workflow", PRIMARY, 22)
        if not pm.isNull():
            painter.drawPixmap(
                QRectF(chip.x() + 11, chip.y() + 11, 22, 22),
                pm,
                QRectF(pm.rect()),
            )

        title_font = QFont("Microsoft YaHei", 10)
        title_font.setBold(True)
        painter.setFont(title_font)
        painter.setPen(QColor("#475569"))
        painter.drawText(
            QRectF(rect.left() + 8, rect.top() + 76, rect.width() - 16, 22),
            Qt.AlignmentFlag.AlignCenter,
            "还没有添加工具",
        )

        sub_font = QFont("Microsoft YaHei", 8)
        painter.setFont(sub_font)
        painter.setPen(QColor("#94A3B8"))
        painter.drawText(
            QRectF(rect.left() + 8, rect.top() + 101, rect.width() - 16, 18),
            Qt.AlignmentFlag.AlignCenter,
            "点击上方「添加工具」开始搭建流程",
        )
        painter.setPen(QColor("#B0BCCB"))
        painter.drawText(
            QRectF(rect.left() + 8, rect.top() + 119, rect.width() - 16, 16),
            Qt.AlignmentFlag.AlignCenter,
            "右键空白处也可选择工具",
        )


# ---------------------------------------------------------------------- #
# 流程节点
# ---------------------------------------------------------------------- #
class FlowNodeItem(QGraphicsObject):
    """流程图中的节点：圆角卡片 + 图标 + 标题 + 副标题。

    工具节点支持左键拖拽调整流程顺序，拖动过程中实时发射
    ``moved`` 信号刷新连线，松手后发射 ``drag_finished`` 触发重新归层。
    """

    # 节点被拖动时发射（参数为节点自身）
    moved = pyqtSignal(object)
    # 节点拖拽结束（松手）时发射（参数为节点自身）
    drag_finished = pyqtSignal(object)

    def __init__(
        self,
        node_id: str,
        title: str,
        subtitle: str = "",
        node_type: str = "tool",  # base / group / tool
        tool_id: Optional[str] = None,
        accent: Optional[QColor] = None,
        icon_name: str = "",
    ) -> None:
        super().__init__()
        self.node_id = node_id
        self.title = title
        self.subtitle = subtitle
        self.node_type = node_type
        self.tool_id = tool_id
        self.accent = accent or QColor("#2563EB")
        self.icon_name = icon_name or ("workflow" if node_type == "group" else "box")
        self._hovered = False
        self._dragging = False
        self._moved_any = False
        self._press_scene_pos = QPointF()
        self.status: str = ""
        self.status_detail: str = ""
        self.setFlags(
            QGraphicsItem.GraphicsItemFlag.ItemIsSelectable
            | QGraphicsItem.GraphicsItemFlag.ItemIsFocusable
        )
        self.setAcceptHoverEvents(True)
        self.setZValue(10)

    # -- 拖拽 -- #
    def mousePressEvent(self, event) -> None:
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self.node_type == "tool"
        ):
            self._dragging = True
            self._moved_any = False
            self._press_scene_pos = event.scenePos()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._dragging:
            delta = event.scenePos() - self._press_scene_pos
            if not self._moved_any and delta.manhattanLength() >= 4:
                self._moved_any = True
            if self._moved_any:
                # 只有真正移动后才移动节点，避免单击触发归层
                self._press_scene_pos = event.scenePos()
                self.setPos(self.pos() + delta)
                self.moved.emit(self)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._dragging and event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            if self._moved_any:
                self.drag_finished.emit(self)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    # -- 几何 -- #
    def boundingRect(self) -> QRectF:
        return QRectF(-NODE_W / 2, -NODE_H / 2, NODE_W, NODE_H)

    def shape(self) -> QPainterPath:
        path = QPainterPath()
        path.addRoundedRect(self.boundingRect(), 12, 12)
        return path

    def center(self) -> QPointF:
        return self.scenePos()

    def set_status(self, status: str, detail: str = "") -> None:
        self.status = str(status or "")
        self.status_detail = str(detail or "")
        self.update()

    def bottom_anchor(self) -> QPointF:
        return QPointF(self.center().x(), self.center().y() + NODE_H / 2)

    def top_anchor(self) -> QPointF:
        return QPointF(self.center().x(), self.center().y() - NODE_H / 2)

    # -- 样式 -- #
    def _palette(self):
        if self.node_type == "base":
            return QColor("#2563EB"), QColor("#1D4ED8"), QColor("#FFFFFF")
        if self.node_type == "group":
            return QColor("#FFFFFF"), QColor("#E2E8F0"), QColor("#0F172A")
        # tool
        return QColor("#FFFFFF"), QColor("#E2E8F0"), QColor("#0F172A")

    # -- 绘制 -- #
    def paint(self, painter: QPainter, option, widget=None) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        fill, border, text_color = self._palette()
        rect = self.boundingRect().adjusted(2.0, 1.5, -2.0, -3.0)

        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        hovered = self._hovered or selected
        accent = self.accent

        # 柔和阴影
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(15, 23, 42, 16))
        painter.drawRoundedRect(rect.translated(0, 2.0), 12, 12)

        # 主体
        painter.setBrush(fill)
        painter.setPen(QPen(border, 1.2))
        painter.drawRoundedRect(rect, 12, 12)

        # 渐变顶部高光 / 选中悬停
        if hovered:
            tint = QColor(accent)
            tint.setAlphaF(0.06)
            painter.setBrush(tint)
            painter.setPen(QPen(accent, 1.8))
            painter.drawRoundedRect(rect, 12, 12)

        # 节点执行状态：边框着色/虚线 + 右上角状态圆点
        status_color = _STATUS_BADGE_COLORS.get(self.status)
        if status_color is not None and self.node_type == "tool":
            pen = QPen(status_color, 1.9)
            if self.status in ("stale", "cancelled", "pending"):
                pen.setStyle(Qt.PenStyle.DashLine)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(pen)
            painter.drawRoundedRect(rect, 12, 12)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(status_color)
            painter.drawEllipse(QPointF(rect.right() - 10.0, rect.top() + 10.0), 4.2, 4.2)

        # 左侧色条
        if self.node_type == "group":
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(accent)
            painter.drawRoundedRect(
                QRectF(rect.x() + 1, rect.y() + 12, 3.5, rect.height() - 24), 2, 2
            )

        # 图标胶囊
        chip_size = 30.0
        chip = QRectF(
            rect.x() + 11,
            rect.center().y() - chip_size / 2,
            chip_size,
            chip_size,
        )
        chip_bg = QColor(accent)
        chip_bg.setAlphaF(0.12)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(chip_bg)
        painter.drawRoundedRect(chip, 9, 9)
        pm = icon_pixmap(self.icon_name, accent.name(), 16)
        if not pm.isNull():
            painter.drawPixmap(
                QRectF(chip.x() + 7, chip.y() + 7, 16, 16),
                pm,
                QRectF(pm.rect()),
            )

        # 标题 / 副标题
        text_left = rect.x() + 50
        text_w = rect.width() - 60
        title_font = QFont("Microsoft YaHei", 9)
        title_font.setBold(True)
        painter.setFont(title_font)
        painter.setPen(text_color)
        title_metrics = QFontMetricsF(title_font)
        title_text = title_metrics.elidedText(
            self.title, Qt.TextElideMode.ElideRight, text_w
        )

        if self.subtitle and self.node_type != "group":
            painter.drawText(
                QRectF(text_left, rect.y() + 8, text_w, 20),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                title_text,
            )
            sub_font = QFont("Microsoft YaHei", 7)
            painter.setFont(sub_font)
            painter.setPen(QColor("#64748B"))
            sub_metrics = QFontMetricsF(sub_font)
            sub_text = sub_metrics.elidedText(
                self.subtitle, Qt.TextElideMode.ElideRight, text_w
            )
            painter.drawText(
                QRectF(text_left, rect.y() + 27, text_w, 16),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                sub_text,
            )
        elif self.node_type == "group" and self.subtitle:
            painter.drawText(
                QRectF(text_left, rect.y() + 8, text_w, 20),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                title_text,
            )
            sub_font = QFont("Microsoft YaHei", 7)
            painter.setFont(sub_font)
            painter.setPen(QColor("#94A3B8"))
            sub_metrics = QFontMetricsF(sub_font)
            sub_text = sub_metrics.elidedText(
                self.subtitle, Qt.TextElideMode.ElideRight, text_w
            )
            painter.drawText(
                QRectF(text_left, rect.y() + 27, text_w, 16),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                sub_text,
            )
        else:
            painter.drawText(
                QRectF(text_left, rect.y(), text_w, rect.height()),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                title_text,
            )

        # 连接锚点
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(accent)
        if self.node_type == "group":
            bottom = QPointF(0, NODE_H / 2 - 1.0)
            painter.drawEllipse(bottom, 2.2, 2.2)
        else:
            painter.setBrush(QColor("#FFFFFF"))
            painter.setPen(QPen(accent, 1.3))
            painter.drawEllipse(QPointF(0, -NODE_H / 2 + 1.5), 2.4, 2.4)
            painter.drawEllipse(QPointF(0, NODE_H / 2 - 1.5), 2.4, 2.4)

    # -- 悬停 -- #
    def hoverEnterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event) -> None:
        self._hovered = False
        self.update()
        super().hoverLeaveEvent(event)


# ---------------------------------------------------------------------- #
# 连接箭头
# ---------------------------------------------------------------------- #
class ArrowItem(QGraphicsItem):
    """带箭头的三次贝塞尔曲线连线（引用源/目标节点，可随节点移动刷新）。"""

    def __init__(
        self,
        src: "FlowNodeItem",
        dst: "FlowNodeItem",
        color: QColor = _EDGE_COLOR,
        width: float = 1.6,
    ) -> None:
        super().__init__()
        self._src = src
        self._dst = dst
        self._color = color
        self._width = width
        self.setZValue(-10)
        self._start = QPointF()
        self._end = QPointF()
        self.refresh()

    def refresh(self) -> None:
        """根据源/目标节点当前位置重新计算连线。"""
        self.prepareGeometryChange()
        self._start = self._src.bottom_anchor()
        self._end = self._dst.top_anchor()
        self.update()

    def boundingRect(self) -> QRectF:
        return QRectF(self._start, self._end).normalized().adjusted(-14, -14, 14, 14)

    def paint(self, painter: QPainter, option, widget=None) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(self._color, self._width)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.setBrush(self._color)

        path = QPainterPath(self._start)
        path.cubicTo(
            self._start.x(), self._start.y() + 16,
            self._end.x(), self._end.y() - 16,
            self._end.x(), self._end.y(),
        )
        painter.drawPath(path)

        # 箭头头部（沿终点切线方向）
        near = path.pointAtPercent(0.9)
        dx, dy = self._end.x() - near.x(), self._end.y() - near.y()
        length = math.hypot(dx, dy) or 1.0
        angle = math.atan2(dy / length, dx / length)
        spread = 0.46
        tip_len = 8.5
        arrow = QPolygonF(
            [
                self._end,
                self._end - QPointF(math.cos(angle - spread), math.sin(angle - spread)) * tip_len,
                self._end - QPointF(math.cos(angle + spread), math.sin(angle + spread)) * tip_len,
            ]
        )
        painter.drawPolygon(arrow)


# ---------------------------------------------------------------------- #
# 依赖流程图视图
# ---------------------------------------------------------------------- #
class ToolFlowView(QGraphicsView):
    """工具依赖流程图视图（节点实例化：同一工具可添加多个实例）。"""

    # 工具节点被单击时发射 (instance_id, tool_id, tool_name)
    tool_clicked = pyqtSignal(str, str, str)
    # 工具被添加到流程中时发射 (instance_id, tool_id, tool_name)
    tool_added = pyqtSignal(str, str, str)
    # 流程结构或节点参数变化时发射（用于自动同步后端）
    pipeline_changed = pyqtSignal()
    # 节点被移除时发射 instance_id
    node_removed = pyqtSignal(str)
    # 节点参数变化（用于下游节点过期提示）instance_id
    node_params_changed = pyqtSignal(str)
    # 分支内流程结构变化（新增/移除节点）branch_id
    structure_changed = pyqtSignal(str)
    # 右键菜单请求执行：mode("single"|"to_node"), instance_id
    execute_requested = pyqtSignal(str, str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._nodes: Dict[str, FlowNodeItem] = {}
        self._node_params: Dict[str, dict] = {}
        self._next_seq: int = 1
        self._group_node: Dict[str, FlowNodeItem] = {}
        # 工具节点按“层级”组织：外层为先后顺序，内层为并行工具
        self._level_nodes: List[List[FlowNodeItem]] = []
        # 当前分支显式关系连线（有向边 src→dst）；不再按层级自动全连接
        self._links: set[tuple[str, str]] = set()
        self._branch_links: Dict[str, List[tuple[str, str]]] = {"default": []}
        # 多分支：分支配置 + 各分支完整节点数据（后端 pipeline 结构）
        self._branches: List[dict] = [
            {"id": "default", "name": "默认分支", "labels": []}
        ]
        self._branch_nodes: Dict[str, List[dict]] = {"default": []}
        self._active_branch: str = "default"
        # 节点执行状态（运行时状态，不持久化）：instance_id -> {status, detail}
        self._node_status: Dict[str, Dict[str, str]] = {}
        self._hint_item: Optional[QGraphicsItem] = None
        self._picker_panel: Optional[ToolPanel] = None
        self._panning = False
        self._pan_start = QPointF()
        self._fitted = False
        # 单击 / 拖拽区分状态
        self._press_node: Optional[FlowNodeItem] = None
        self._press_pos = QPointF()
        self._press_moved = False

        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        self.setDragMode(QGraphicsView.DragMode.RubberBandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setViewportUpdateMode(
            QGraphicsView.ViewportUpdateMode.BoundingRectViewportUpdate
        )
        self.setBackgroundBrush(_BG_COLOR)
        self.setFrameShape(QGraphicsView.Shape.NoFrame)
        self.setMouseTracking(True)
        self.setStyleSheet(
            "QGraphicsView { border: 1px solid #E6EAF2; border-radius: 12px;"
            " background: #F8FAFC; }"
        )

        self._build_graph()

    def drawBackground(self, painter: QPainter, rect: QRectF) -> None:
        """浅色点阵网格背景。"""
        painter.fillRect(rect, _BG_COLOR)
        step = 20.0
        left = math.floor(rect.left() / step) * step
        top = math.floor(rect.top() / step) * step
        pen = QPen(QColor("#DCE4EF"), 1.1)
        pen.setCosmetic(True)
        painter.setPen(pen)
        y = top
        while y <= rect.bottom():
            x = left
            while x <= rect.right():
                painter.drawPoint(QPointF(x, y))
                x += step
            y += step

    # ------------------------------------------------------------------ #
    # 构建图
    # ------------------------------------------------------------------ #
    def _create_node(
        self,
        node_id: str,
        title: str,
        subtitle: str,
        node_type: str,
        accent: Optional[QColor] = None,
        tool_id: Optional[str] = None,
    ) -> FlowNodeItem:
        icon_name = "workflow" if node_type == "group" else "box"
        resolved_accent = accent
        if tool_id:
            try:
                meta = get_tool(tool_id)
                color_hex = tool_color(
                    tool_id,
                    meta.get("category", ""),
                    meta.get("kind", ""),
                    meta.get("group", ""),
                )
                resolved_accent = QColor(color_hex)
                icon_name = tool_icon_name(
                    tool_id, meta.get("category", ""), meta.get("group", "")
                )
            except KeyError:
                pass
        elif node_type == "group":
            icon_name = "layers"

        node = FlowNodeItem(
            node_id=node_id,
            title=title,
            subtitle=subtitle,
            node_type=node_type,
            tool_id=tool_id,
            accent=resolved_accent or DEFAULT_ACCENT,
            icon_name=icon_name,
        )
        # 悬停显示工具简单说明
        if tool_id:
            try:
                meta = get_tool(tool_id)
                node.setToolTip(
                    f"<b>{meta.get('name', tool_id)}</b>　{meta.get('category', '')}<br>"
                    f"{meta.get('description', '')}"
                )
            except KeyError:
                pass
        elif node_type == "group":
            node.setToolTip(f"<b>{title}</b><br>{subtitle}")
        node._base_tooltip = node.toolTip()
        if node_type == "tool" and node_id in self._node_status:
            self._apply_status_to_node(node)
        self._scene.addItem(node)
        self._nodes[node_id] = node
        if node_type == "tool":
            node.moved.connect(self._on_node_moved)
            node.drag_finished.connect(self._on_node_drag_finished)
        return node

    def _connect(self, src: FlowNodeItem, dst: FlowNodeItem) -> ArrowItem:
        arrow = ArrowItem(src, dst)
        self._scene.addItem(arrow)
        return arrow

    def _refresh_arrow(self, src: FlowNodeItem, dst: FlowNodeItem) -> None:
        """刷新某条 src→dst 连线的端点位置。"""
        for item in self._scene.items():
            if isinstance(item, ArrowItem) and item._src is src and item._dst is dst:
                item.refresh()

    def _update_scene_rect(self) -> None:
        self._update_hint()
        self._scene.setSceneRect(
            self._scene.itemsBoundingRect().adjusted(-140, -100, 140, 120)
        )

    def _update_hint(self) -> None:
        """空画布时显示引导提示，出现任何节点后自动移除。"""
        if self._nodes:
            if self._hint_item is not None:
                self._scene.removeItem(self._hint_item)
                self._hint_item = None
        elif self._hint_item is None:
            hint = EmptyHintItem()
            hint.setPos(-138, 10)
            self._scene.addItem(hint)
            self._hint_item = hint

    def _build_graph(self) -> None:
        # 初始为空画布：工具分组与工具节点均由用户添加后按需创建
        self._update_scene_rect()

    def reset_flow(self) -> None:
        self._scene.clear()
        self._nodes = {}
        self._node_params = {}
        self._next_seq = 1
        self._group_node = {}
        self._level_nodes = []
        self._links = set()
        self._branch_links = {"default": []}
        self._branches = [{"id": "default", "name": "默认分支", "labels": []}]
        self._branch_nodes = {"default": []}
        self._active_branch = "default"
        self._node_status = {}
        self._hint_item = None
        self._fitted = False
        self._build_graph()

    def _clear_scene_only(self) -> None:
        self._scene.clear()
        self._nodes = {}
        self._node_params = {}
        self._group_node = {}
        self._level_nodes = []
        self._links = set()
        self._hint_item = None

    # ------------------------------------------------------------------ #
    # 多分支：分支配置与当前分支切换
    # ------------------------------------------------------------------ #
    @staticmethod
    def _normalize_branches(branches) -> List[dict]:
        out = [{"id": "default", "name": "默认分支", "labels": []}]
        seen = {"default"}
        if isinstance(branches, list):
            for raw in branches:
                if not isinstance(raw, dict):
                    continue
                bid = str(raw.get("id") or "").strip()
                if not bid or bid in seen:
                    continue
                seen.add(bid)
                out.append({
                    "id": bid,
                    "name": str(raw.get("name") or bid),
                    "labels": [
                        str(lb).strip() for lb in (raw.get("labels") or [])
                        if str(lb).strip()
                    ],
                })
        return out

    def branches(self) -> List[dict]:
        return [dict(b, labels=list(b.get("labels") or [])) for b in self._branches]

    def active_branch(self) -> str:
        return self._active_branch

    # ------------------------------------------------------------------ #
    # 节点关系连线（上一个节点 / 后一个节点）
    # ------------------------------------------------------------------ #
    @staticmethod
    def _default_links_for_nodes(raw_nodes: List[dict]) -> List[tuple[str, str]]:
        """旧流程（无显式 links）按层级兼容生成相邻层全连接关系。"""
        by_level: Dict[int, List[tuple[int, str]]] = {}
        for raw in raw_nodes or []:
            if not isinstance(raw, dict):
                continue
            nid = str(raw.get("id") or "").strip()
            if not nid:
                continue
            lv = int(raw.get("level", 0) or 0)
            order = int(raw.get("order", 0) or 0)
            by_level.setdefault(lv, []).append((order, nid))
        levels: List[List[str]] = []
        for lv in sorted(by_level):
            ids = [nid for _order, nid in sorted(by_level[lv])]
            if ids:
                levels.append(ids)
        links = set()
        for i in range(len(levels) - 1):
            for src in levels[i]:
                for dst in levels[i + 1]:
                    if src != dst:
                        links.add((src, dst))
        return sorted(links)

    def _ordered_tool_nodes(self) -> List[FlowNodeItem]:
        out: List[FlowNodeItem] = []
        for level in self._level_nodes:
            for node in level:
                if node.node_type == "tool":
                    out.append(node)
        return out

    def _level_index_of(self, node_id: str) -> int:
        target = str(node_id or "")
        for li, level in enumerate(self._level_nodes):
            if any(n.node_id == target for n in level):
                return li
        return -1

    def links(self) -> List[tuple[str, str]]:
        """当前分支的显式有向关系边列表（src_id, dst_id）。"""
        return sorted(self._links)

    def predecessors_of(self, node_id: str) -> List[str]:
        target = str(node_id or "")
        ids = [
            src for src, dst in self._links
            if dst == target and src in self._nodes and dst in self._nodes
        ]
        order = {n.node_id: i for i, n in enumerate(self._ordered_tool_nodes())}
        return sorted(set(ids), key=lambda x: (order.get(x, 9999), x))

    def successors_of(self, node_id: str) -> List[str]:
        target = str(node_id or "")
        ids = [
            dst for src, dst in self._links
            if src == target and src in self._nodes and dst in self._nodes
        ]
        order = {n.node_id: i for i, n in enumerate(self._ordered_tool_nodes())}
        return sorted(set(ids), key=lambda x: (order.get(x, 9999), x))

    def _apply_links_change(self, changed: bool, emit: bool = True) -> None:
        if not changed:
            return
        self._relayout(emit=False)
        if emit:
            self.pipeline_changed.emit()

    def set_predecessors(
        self, node_id: str, predecessor_ids: List[str], emit: bool = True
    ) -> bool:
        """重设节点的「上一个节点」集合（清除旧入边后按给定节点建立）。"""
        target = str(node_id or "")
        if target not in self._nodes:
            return False
        new_sources = {
            str(pid or "").strip()
            for pid in (predecessor_ids or [])
            if str(pid or "").strip() in self._nodes
            and str(pid or "").strip() != target
            and self._nodes.get(str(pid or "").strip()) is not None
            and self._nodes[str(pid or "").strip()].node_type == "tool"
        }
        old = {(src, dst) for src, dst in self._links if dst == target}
        new = {(src, target) for src in new_sources}
        if old == new:
            return False
        self._links = {(src, dst) for src, dst in self._links if dst != target} | new
        self._apply_links_change(True, emit=emit)
        return True

    def set_successors(
        self, node_id: str, successor_ids: List[str], emit: bool = True
    ) -> bool:
        """重设节点的「后一个节点」集合（清除旧出边后按给定节点建立）。"""
        source = str(node_id or "")
        if source not in self._nodes:
            return False
        new_targets = {
            str(nid or "").strip()
            for nid in (successor_ids or [])
            if str(nid or "").strip() in self._nodes
            and str(nid or "").strip() != source
            and self._nodes[str(nid or "").strip()].node_type == "tool"
        }
        old = {(src, dst) for src, dst in self._links if src == source}
        new = {(source, dst) for dst in new_targets}
        if old == new:
            return False
        self._links = {(src, dst) for src, dst in self._links if src != source} | new
        self._apply_links_change(True, emit=emit)
        return True

    def _clear_relation(self, node_id: str, relation: str) -> None:
        if relation == "prev":
            self.set_predecessors(node_id, [])
        else:
            self.set_successors(node_id, [])

    def _on_relation_toggled(
        self, node_id: str, relation: str, other_id: str, checked: bool
    ) -> None:
        if relation == "prev":
            current = set(self.predecessors_of(node_id))
            if checked:
                current.add(other_id)
            else:
                current.discard(other_id)
            self.set_predecessors(node_id, sorted(current))
        else:
            current = set(self.successors_of(node_id))
            if checked:
                current.add(other_id)
            else:
                current.discard(other_id)
            self.set_successors(node_id, sorted(current))

    # ------------------------------------------------------------------ #
    # 节点执行状态（待执行/排队/运行/成功/失败/过期）
    # ------------------------------------------------------------------ #
    def _refresh_node_tooltip(self, node: FlowNodeItem) -> None:
        base = getattr(node, "_base_tooltip", "") or ""
        info = self._node_status.get(node.node_id) or {}
        status = str(info.get("status") or "")
        if status:
            line = f"<br><b>状态：</b>{_STATUS_TEXT.get(status, status)}"
            if info.get("detail"):
                line += f"<br>{info['detail']}"
            node.setToolTip(base + line)
        else:
            node.setToolTip(base)

    def _apply_status_to_node(self, node: FlowNodeItem) -> None:
        info = self._node_status.get(node.node_id) or {}
        node.set_status(str(info.get("status") or ""), str(info.get("detail") or ""))
        self._refresh_node_tooltip(node)

    def set_node_status(self, node_id: str, status: str, detail: str = "") -> None:
        """设置节点执行状态；status 为空时清除状态。"""
        node_id = str(node_id or "")
        if not node_id:
            return
        status = str(status or "")
        if status:
            self._node_status[node_id] = {
                "status": status,
                "detail": str(detail or ""),
            }
        else:
            self._node_status.pop(node_id, None)
        node = self._nodes.get(node_id)
        if node is not None:
            self._apply_status_to_node(node)

    def get_node_status(self, node_id: str) -> str:
        info = self._node_status.get(str(node_id or "")) or {}
        return str(info.get("status") or "")

    def get_node_status_detail(self, node_id: str) -> str:
        info = self._node_status.get(str(node_id or "")) or {}
        return str(info.get("detail") or "")

    def node_statuses(self) -> Dict[str, str]:
        return {
            nid: str(info.get("status") or "")
            for nid, info in self._node_status.items()
            if str(info.get("status") or "")
        }

    def clear_node_statuses(self) -> None:
        self._node_status.clear()
        for node in self._nodes.values():
            node.set_status("")
            self._refresh_node_tooltip(node)

    def branch_name(self, branch_id: Optional[str] = None) -> str:
        target = branch_id or self._active_branch
        for b in self._branches:
            if b["id"] == target:
                return str(b.get("name") or target)
        return "默认分支" if target == "default" else target

    def _serialize_active_branch(self) -> None:
        """把当前画布上的节点（含参数/层级/顺序）写回当前分支缓存。"""
        nodes: List[dict] = []
        level_index = 0
        for level in self._level_nodes:
            if not level:
                continue
            for order, node in enumerate(level):
                if node.node_type != "tool" or not node.tool_id:
                    continue
                nodes.append({
                    "id": node.node_id,
                    "tool_id": node.tool_id,
                    "params": dict(self._node_params.get(node.node_id, {})),
                    "level": level_index,
                    "order": order,
                    "branch_id": self._active_branch,
                })
            level_index += 1
        self._branch_nodes[self._active_branch] = nodes
        valid_ids = {str(n.get("id") or "") for n in nodes}
        self._branch_links[self._active_branch] = sorted({
            (str(src), str(dst))
            for src, dst in self._links
            if str(src) in valid_ids and str(dst) in valid_ids and src != dst
        })

    def _load_branch_nodes(self, branch_id: str) -> None:
        """按分支缓存重建画布（只显示当前分支节点）。"""
        self._clear_scene_only()
        self._active_branch = branch_id
        raw_nodes = list(self._branch_nodes.get(branch_id, []))
        if not raw_nodes:
            self._links = set()
            self._branch_links[branch_id] = []
            self._build_graph()
            return
        gnode = self._ensure_group_node()
        gnode.subtitle = f"分支「{self.branch_name(branch_id)}」· 从上到下串行执行"
        gnode.setToolTip(
            f"<b>{self.branch_name(branch_id)}</b><br>"
            "该分支拥有独立的预处理链、标注集与导出配置；"
            "节点按层级从上到下、同层从左到右串行执行"
        )
        gnode.update()
        sorted_nodes = sorted(
            raw_nodes,
            key=lambda n: (int(n.get("level", 0) or 0), int(n.get("order", 0) or 0)),
        )
        level_values: List[int] = []
        by_level: Dict[int, list] = {}
        for raw in sorted_nodes:
            tool_id = str(raw.get("tool_id") or "")
            try:
                meta = get_tool(tool_id)
            except KeyError:
                continue
            inst_id = str(raw.get("id") or "")
            if not inst_id or inst_id in self._nodes:
                continue
            node = self._create_node(
                inst_id, meta["name"], meta.get("category", ""),
                node_type="tool", accent=DEFAULT_ACCENT, tool_id=tool_id,
            )
            node.setToolTip(
                f"<b>{meta.get('name', tool_id)}</b>　{meta.get('category', '')}"
                f" · 分支「{self.branch_name(branch_id)}」<br>"
                f"{meta.get('description', '')}"
            )
            params = self._default_params(tool_id)
            if isinstance(raw.get("params"), dict):
                params.update(raw["params"])
            self._node_params[inst_id] = params
            lv = int(raw.get("level", 0) or 0)
            if lv not in by_level:
                level_values.append(lv)
            by_level.setdefault(lv, []).append(node)
        self._level_nodes = [by_level[lv] for lv in sorted(level_values)]
        max_seq = 0
        for bid_nodes in self._branch_nodes.values():
            for raw in bid_nodes:
                inst_id = str(raw.get("id") or "")
                suffix = "".join(ch for ch in inst_id if ch.isdigit())
                if suffix:
                    max_seq = max(max_seq, int(suffix))
        for inst_id in self._nodes:
            suffix = "".join(ch for ch in inst_id if ch.isdigit())
            if suffix:
                max_seq = max(max_seq, int(suffix))
        self._next_seq = max_seq + 1
        raw_links = self._branch_links.get(branch_id)
        if raw_links is None:
            raw_links = self._default_links_for_nodes(raw_nodes)
        valid_ids = set(self._nodes.keys())
        self._links = {
            (str(src), str(dst))
            for src, dst in raw_links
            if str(src) in valid_ids
            and str(dst) in valid_ids
            and str(src) != str(dst)
        }
        self._branch_links[branch_id] = sorted(self._links)
        self._relayout(emit=False)

    def set_active_branch(self, branch_id: str, emit: bool = True) -> bool:
        target = str(branch_id or "default").strip() or "default"
        if target not in {b["id"] for b in self._branches}:
            return False
        if target == self._active_branch and target in self._branch_nodes:
            return False
        self._serialize_active_branch()
        self._load_branch_nodes(target)
        if emit:
            self.pipeline_changed.emit()
        return True

    def add_branch(self, name: str, labels: Optional[List[str]] = None) -> dict:
        name = str(name or "").strip()
        if not name:
            return {}
        existing_ids = {b["id"] for b in self._branches}
        idx = len(self._branches)
        while f"branch_{idx}" in existing_ids:
            idx += 1
        branch = {
            "id": f"branch_{idx}",
            "name": name,
            "labels": [str(lb).strip() for lb in (labels or []) if str(lb).strip()],
        }
        self._branches.append(branch)
        self._branch_nodes[branch["id"]] = []
        self._branch_links[branch["id"]] = []
        self.pipeline_changed.emit()
        return dict(branch)

    def rename_branch(
        self, branch_id: str, name: str, labels: Optional[List[str]] = None
    ) -> bool:
        name = str(name or "").strip()
        target = next((b for b in self._branches if b["id"] == branch_id), None)
        if target is None or not name:
            return False
        target["name"] = name
        if labels is not None:
            target["labels"] = [
                str(lb).strip() for lb in labels if str(lb).strip()
            ]
        self.pipeline_changed.emit()
        return True

    def remove_branch(self, branch_id: str) -> bool:
        if branch_id == "default" or branch_id not in {b["id"] for b in self._branches}:
            return False
        self._serialize_active_branch()
        self._branches = [b for b in self._branches if b["id"] != branch_id]
        self._branch_nodes.pop(branch_id, None)
        self._branch_links.pop(branch_id, None)
        if self._active_branch == branch_id:
            self._load_branch_nodes("default")
        self.pipeline_changed.emit()
        return True

    def set_branches_state(
        self,
        branches: List[dict],
        nodes: List[dict],
        active: str = "default",
        links: Optional[List] = None,
    ) -> None:
        self.blockSignals(True)
        try:
            self.reset_flow()
            self._branches = self._normalize_branches(branches)
            ids = [b["id"] for b in self._branches]
            self._branch_nodes = {bid: [] for bid in ids}
            max_seq = 0
            for raw in nodes or []:
                if not isinstance(raw, dict):
                    continue
                tool_id = str(raw.get("tool_id", "") or "")
                try:
                    get_tool(tool_id)
                except KeyError:
                    continue
                inst_id = str(raw.get("id") or f"n{len(raw) + 1}")
                suffix = "".join(ch for ch in inst_id if ch.isdigit())
                if suffix:
                    max_seq = max(max_seq, int(suffix))
                bid = str(raw.get("branch_id") or "default")
                if bid not in self._branch_nodes:
                    self._branches.append({"id": bid, "name": bid, "labels": []})
                    self._branch_nodes[bid] = []
                params = self._default_params(tool_id)
                if isinstance(raw.get("params"), dict):
                    params.update(raw["params"])
                self._branch_nodes[bid].append({
                    "id": inst_id,
                    "tool_id": tool_id,
                    "params": params,
                    "level": int(raw.get("level", 0) or 0),
                    "order": int(raw.get("order", 0) or 0),
                    "branch_id": bid,
                })
            raw_links = links if isinstance(links, list) else None
            node_branch = {
                str(raw["id"]): bid
                for bid, raws in self._branch_nodes.items()
                for raw in raws
            }
            links_by_branch: Dict[str, set] = {
                bid: set() for bid in self._branch_nodes
            }
            if raw_links is not None:
                for item in raw_links:
                    if isinstance(item, dict):
                        src = item.get("from", item.get("src", ""))
                        dst = item.get("to", item.get("dst", ""))
                    elif isinstance(item, (list, tuple)) and len(item) >= 2:
                        src, dst = item[0], item[1]
                    else:
                        continue
                    src = str(src or "").strip()
                    dst = str(dst or "").strip()
                    if not src or not dst or src == dst:
                        continue
                    bid = node_branch.get(src)
                    if bid is None or node_branch.get(dst) != bid:
                        continue
                    links_by_branch.setdefault(bid, set()).add((src, dst))
            self._branch_links = {}
            for bid, raws in self._branch_nodes.items():
                if raw_links is None:
                    self._branch_links[bid] = self._default_links_for_nodes(raws)
                else:
                    self._branch_links[bid] = sorted(links_by_branch.get(bid, set()))
            self._active_branch = active if active in self._branch_nodes else "default"
            self._next_seq = max_seq + 1
            self._load_branch_nodes(self._active_branch)
        finally:
            self.blockSignals(False)

    # ------------------------------------------------------------------ #
    # 外部接口：项目切换时加载 / 保存流程节点（含参数）
    # ------------------------------------------------------------------ #
    @staticmethod
    def _default_params(tool_id: str) -> dict:
        try:
            meta = get_tool(tool_id)
        except KeyError:
            return {}
        return {p["key"]: p.get("default") for p in meta.get("params", [])}

    def set_pipeline(self, pipeline: dict) -> None:
        """从后端的 pipeline 结构加载分支配置与各分支节点参数。"""
        branches: List[dict] = []
        nodes: List[dict] = []
        links = None
        if isinstance(pipeline, dict):
            branches = list(pipeline.get("branches") or [])
            nodes = list(pipeline.get("nodes") or [])
            if isinstance(pipeline.get("links"), list):
                links = list(pipeline.get("links") or [])
        # 兼容旧版仅 tool_ids 或节点列表的情况
        if nodes and isinstance(nodes[0], str):
            nodes = [{"id": f"n{i + 1}", "tool_id": tid, "params": {}, "level": i, "order": 0}
                     for i, tid in enumerate(nodes)]
        active = self._active_branch or "default"
        self.set_branches_state(branches, nodes, active=active, links=links)

    def set_tool_ids(self, tool_ids: List[str]) -> None:
        """兼容旧调用：按 tool_ids 顺序建立流程。"""
        nodes = [{"id": f"n{i + 1}", "tool_id": tid, "params": {}, "level": i, "order": 0}
                 for i, tid in enumerate(tool_ids)]
        self.set_pipeline({"schema_version": 2, "nodes": nodes})

    def pipeline(self) -> dict:
        """导出当前流程为后端可保存的 pipeline 结构（含全部分支节点）。"""
        self._serialize_active_branch()
        nodes: List[dict] = []
        for branch in self._branches:
            bid = branch["id"]
            for raw in sorted(
                self._branch_nodes.get(bid, []),
                key=lambda n: (int(n.get("level", 0) or 0), int(n.get("order", 0) or 0)),
            ):
                nodes.append({
                    "id": raw["id"],
                    "tool_id": raw["tool_id"],
                    "params": dict(raw.get("params") or {}),
                    "level": int(raw.get("level", 0) or 0),
                    "order": int(raw.get("order", 0) or 0),
                    "branch_id": bid,
                })
        return {
            "schema_version": 2,
            "branches": [
                {
                    "id": b["id"],
                    "name": b["name"],
                    "labels": list(b.get("labels") or []),
                }
                for b in self._branches
            ],
            "nodes": nodes,
            "links": [
                {"from": src, "to": dst}
                for branch in self._branches
                for src, dst in sorted(self._branch_links.get(branch["id"], []))
            ],
        }

    def pipeline_nodes(self) -> List[dict]:
        return self.pipeline()["nodes"]

    def node_params(self, instance_id: str) -> dict:
        return dict(self._node_params.get(instance_id, {}))

    def node_meta(self, instance_id: str) -> Optional[dict]:
        node = self._nodes.get(instance_id)
        if node is None or not node.tool_id:
            return None
        try:
            return get_tool(node.tool_id)
        except KeyError:
            return None

    def update_node_params(self, instance_id: str, params: dict, emit: bool = True) -> None:
        if instance_id not in self._nodes:
            return
        merged = dict(self._node_params.get(instance_id, {}))
        merged.update(params or {})
        self._node_params[instance_id] = merged
        if emit:
            self.node_params_changed.emit(instance_id)
            self.pipeline_changed.emit()

    def tool_ids(self) -> List[str]:
        return [node.tool_id for level in self._level_nodes
                for node in level if node.node_type == "tool" and node.tool_id]

    def add_tool_node(self, tool_id: str) -> str:
        return self.add_tool_to_flow(tool_id)

    def _new_instance_id(self) -> str:
        while f"n{self._next_seq}" in self._nodes:
            self._next_seq += 1
        inst_id = f"n{self._next_seq}"
        self._next_seq += 1
        return inst_id

    # ------------------------------------------------------------------ #
    # 工具节点增删（右键菜单）
    # ------------------------------------------------------------------ #
    def _ensure_group_node(self) -> FlowNodeItem:
        """确保唯一的工具分组节点存在（画布初始为空，首个工具添加时自动创建）。"""
        gnode = self._group_node.get(DEFAULT_GROUP)
        if gnode is not None:
            return gnode
        gnode = self._create_node(
            f"group:{DEFAULT_GROUP}", DEFAULT_GROUP,
            "层级从上到下、同层从左到右串行执行",
            node_type="group", accent=DEFAULT_ACCENT,
        )
        gnode.setPos(0, 0)
        self._group_node[DEFAULT_GROUP] = gnode
        return gnode

    def _create_tool_node(
        self, tool_id: str, params: Optional[dict] = None
    ) -> Optional[FlowNodeItem]:
        try:
            meta = get_tool(tool_id)
        except KeyError:
            return None
        self._ensure_group_node()
        inst_id = self._new_instance_id()
        node = self._create_node(
            inst_id, meta["name"], meta.get("category", ""),
            node_type="tool", accent=DEFAULT_ACCENT, tool_id=tool_id,
        )
        merged = self._default_params(tool_id)
        if isinstance(params, dict):
            merged.update(params)
        self._node_params[inst_id] = merged
        self.structure_changed.emit(self._active_branch)
        return node

    def add_tool_to_flow(
        self, tool_id: str, params: Optional[dict] = None, emit: bool = True
    ) -> str:
        """把工具作为新层级追加到流程末尾，返回节点实例 id（失败返回空串）。"""
        compact_levels = [lv for lv in self._level_nodes if lv]
        prev_ids = (
            [n.node_id for n in compact_levels[-1]] if compact_levels else []
        )
        node = self._create_tool_node(tool_id, params)
        if node is None:
            return ""
        self._level_nodes.append([node])
        for src in prev_ids:
            self._links.add((src, node.node_id))
        self._relayout(emit=False)
        if emit:
            self.pipeline_changed.emit()
        return node.node_id

    def _add_after_tool(
        self, after: FlowNodeItem, tool_id: str, params: Optional[dict] = None
    ) -> Optional[FlowNodeItem]:
        """顺序添加：在 after 所在层级之后插入一个新层级，并保持链路衔接。"""
        node = self._create_tool_node(tool_id, params)
        if node is None:
            return None
        old_targets = [
            dst for src, dst in self._links if src == after.node_id
        ]
        self._links = {
            (src, dst) for src, dst in self._links if src != after.node_id
        }
        self._links.add((after.node_id, node.node_id))
        for dst in old_targets:
            if dst != node.node_id:
                self._links.add((node.node_id, dst))
        for li, level in enumerate(self._level_nodes):
            if after in level:
                self._level_nodes.insert(li + 1, [node])
                break
        else:
            self._level_nodes.append([node])
        self._relayout(emit=False)
        return node

    def _add_parallel_tool(
        self, anchor: FlowNodeItem, tool_id: str, params: Optional[dict] = None
    ) -> Optional[FlowNodeItem]:
        """并行添加：与 anchor 处于同一层级并排，不自动连接后续节点。"""
        pred_ids = [
            src for src, dst in self._links if dst == anchor.node_id
        ]
        node = self._create_tool_node(tool_id, params)
        if node is None:
            return None
        for level in self._level_nodes:
            if anchor in level:
                level.append(node)
                break
        else:
            self._level_nodes.append([node])
        for src in pred_ids:
            self._links.add((src, node.node_id))
        self._relayout(emit=False)
        return node

    def _remove_tool_node(self, node: FlowNodeItem) -> None:
        """删除指定工具节点及其关系连线，其余节点按层级重新布局。"""
        branch_id = self._active_branch
        for level in self._level_nodes:
            if node in level:
                level.remove(node)
                break
        self._nodes.pop(node.node_id, None)
        self._node_params.pop(node.node_id, None)
        self._node_status.pop(node.node_id, None)
        self._links = {
            (src, dst) for src, dst in self._links
            if src != node.node_id and dst != node.node_id
        }
        # 先删除与节点相关的连线，再删除节点本身
        for item in list(self._scene.items()):
            if isinstance(item, ArrowItem) and (
                item._src is node or item._dst is node
            ):
                self._scene.removeItem(item)
        self._scene.removeItem(node)
        self._relayout(emit=False)
        self.node_removed.emit(node.node_id)
        self.structure_changed.emit(branch_id)
        self.pipeline_changed.emit()

    # ------------------------------------------------------------------ #
    # 层级布局与连线
    # ------------------------------------------------------------------ #
    def _relayout(self, compact: bool = True, emit: bool = False) -> None:
        """按层级重新排列所有工具节点，并按显式关系重绘连线。

        compact=False 时保留空层级（拖拽归层使用，避免中间空档塌缩）。
        """
        if compact:
            self._level_nodes = [lv for lv in self._level_nodes if lv]
        for li, level in enumerate(self._level_nodes):
            count = max(1, len(level))
            for ji, node in enumerate(level):
                x = (ji - (count - 1) / 2.0) * PARALLEL_GAP
                node.setPos(x, FIRST_LEVEL_Y + li * LEVEL_GAP)
                node.setZValue(10)
        for item in list(self._scene.items()):
            if isinstance(item, ArrowItem):
                self._scene.removeItem(item)
        gnode = self._group_node.get(DEFAULT_GROUP)
        if gnode is None:
            self._update_scene_rect()
            if emit:
                self.pipeline_changed.emit()
            return
        levels = [lv for lv in self._level_nodes if lv]
        if levels:
            # 分组 → 第一层级每个工具
            for node in levels[0]:
                self._connect(gnode, node)
        valid_ids = set(self._nodes.keys())
        for src_id, dst_id in sorted(self._links):
            if src_id not in valid_ids or dst_id not in valid_ids or src_id == dst_id:
                continue
            src = self._nodes[src_id]
            dst = self._nodes[dst_id]
            self._connect(src, dst)
        self._update_scene_rect()
        if emit:
            self.pipeline_changed.emit()

    def _snap_node_to_level(self, node: FlowNodeItem) -> None:
        """拖拽松手后，按节点当前位置重新计算所属层级与层内顺序。"""
        # 从原层级移除，并压缩空层级
        for level in self._level_nodes:
            if node in level:
                level.remove(node)
                break
        self._level_nodes = [lv for lv in self._level_nodes if lv]
        y = node.pos().y()
        li = max(0, round((y - FIRST_LEVEL_Y) / LEVEL_GAP))
        if not self._level_nodes:
            # 场景中无其他工具：唯一合理位置即层级 0
            self._level_nodes.append([node])
            return
        li = min(li, len(self._level_nodes))  # 最多追加在末尾
        while li >= len(self._level_nodes):
            self._level_nodes.append([])
        level = self._level_nodes[li]
        x = node.pos().x()
        idx = len(level)
        for i, n in enumerate(level):
            if x < n.pos().x():
                idx = i
                break
        level.insert(idx, node)

    # -- 拖拽回调 -- #
    def _on_node_moved(self, node: FlowNodeItem) -> None:
        """拖拽过程中实时刷新与节点相连的箭头。"""
        for item in self._scene.items():
            if isinstance(item, ArrowItem) and (
                item._src is node or item._dst is node
            ):
                item.refresh()

    def _on_node_drag_finished(self, node: FlowNodeItem) -> None:
        """拖拽松手：重新归层；若层级变化则不再自动保留对后续节点的关系。"""
        if node.node_type != "tool":
            return
        self._snap_node_to_level(node)
        new_level = self._level_index_of(node.node_id)
        if new_level >= 0:
            kept = set()
            for src, dst in self._links:
                if src == node.node_id:
                    # 拖拽后默认不再自动连接后续节点，需要关系时通过右键菜单重选
                    continue
                if dst == node.node_id and self._level_index_of(src) >= new_level:
                    continue
                kept.add((src, dst))
            self._links = kept
        self._relayout(emit=True)

    # -- 添加工具：弹出展开的工具选择列表 -- #
    def _pick_and_add_tool(
        self, node: Optional[FlowNodeItem], parallel: bool = False
    ) -> None:
        """弹出工具选择列表。

        - node 为空/分组节点：追加到流程末尾
        - parallel=False：顺序添加（在 node 之后插入新层级）
        - parallel=True：并行添加（与 node 同层级并排）
        """
        panel = ToolPanel()
        panel.setWindowFlags(
            Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint
        )
        panel.tool_clicked.connect(
            lambda tid, n=node, p=panel, par=parallel: self._on_pick_add(
                n, tid, p, par
            )
        )
        self._picker_panel = panel
        panel.move(QCursor.pos())
        panel.show()
        panel.raise_()
        panel.activateWindow()

    def _on_pick_add(
        self, after, tool_id: str, panel: ToolPanel, parallel: bool = False
    ) -> None:
        panel.close()
        try:
            meta = get_tool(tool_id)
        except KeyError:
            return
        if after is None or after.node_type == "group":
            # 空白处/分组节点右键：追加到流程末尾
            new_id = self.add_tool_to_flow(tool_id)
        elif parallel:
            node = self._add_parallel_tool(after, tool_id)
            new_id = node.node_id if node else ""
            if new_id:
                self.pipeline_changed.emit()
        else:
            node = self._add_after_tool(after, tool_id)
            new_id = node.node_id if node else ""
            if new_id:
                self.pipeline_changed.emit()
        if new_id:
            self.tool_added.emit(new_id, tool_id, meta["name"])

    # ------------------------------------------------------------------ #
    # 交互
    # ------------------------------------------------------------------ #
    def _node_at(self, pos) -> Optional[FlowNodeItem]:
        item = self.itemAt(pos)
        return item if isinstance(item, FlowNodeItem) else None

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.MiddleButton:
            self._panning = True
            self._pan_start = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return

        if event.button() == Qt.MouseButton.LeftButton:
            # 记录按下信息，松手时判断是单击还是拖拽
            node = self._node_at(event.position().toPoint())
            self._press_node = node
            self._press_pos = event.position()
            self._press_moved = False

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._panning:
            delta = event.position() - self._pan_start
            self._pan_start = event.position()
            self.horizontalScrollBar().setValue(
                self.horizontalScrollBar().value() - int(delta.x())
            )
            self.verticalScrollBar().setValue(
                self.verticalScrollBar().value() - int(delta.y())
            )
            event.accept()
            return
        if self._press_node is not None and not self._press_moved:
            if (event.position() - self._press_pos).manhattanLength() > 6:
                self._press_moved = True
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.MiddleButton:
            self._panning = False
            self.setCursor(Qt.CursorShape.ArrowCursor)
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            node = self._press_node
            self._press_node = None
            if node is not None and not self._press_moved:
                # 未拖动 → 视为单击，跳转工具基类界面
                if node.node_type in ("base", "tool") and node.tool_id:
                    self.tool_clicked.emit(node.node_id, node.tool_id, node.title)
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            node = self._node_at(event.position().toPoint())
            if node is None:
                # 双击空白 → 适应视图
                self.fit_graph()
                return
        super().mouseDoubleClickEvent(event)

    def wheelEvent(self, event) -> None:
        factor = 1.15 if event.angleDelta().y() > 0 else 1.0 / 1.15
        self.scale(factor, factor)

    # ------------------------------------------------------------------ #
    # 视图辅助
    # ------------------------------------------------------------------ #
    def _layout_levels_from_links(self) -> Optional[List[List[FlowNodeItem]]]:
        """按显式连接关系计算层级：串行链纵向分层，分叉并列节点同层。

        返回按拓扑深度分组的节点层列表；存在环时返回 None（保持现有层级）。
        """
        nodes = self._ordered_tool_nodes()
        if not nodes:
            return []
        order_index = {n.node_id: i for i, n in enumerate(nodes)}
        adjacency: Dict[str, List[str]] = {n.node_id: [] for n in nodes}
        indegree: Dict[str, int] = {n.node_id: 0 for n in nodes}
        for src, dst in sorted(self._links):
            if src not in adjacency or dst not in adjacency or src == dst:
                continue
            adjacency[src].append(dst)
            indegree[dst] += 1
        for nid in adjacency:
            adjacency[nid].sort(key=lambda x: order_index.get(x, 9999))
        depth: Dict[str, int] = {n.node_id: 0 for n in nodes}
        ready = [
            (order_index[nid], nid)
            for nid, deg in indegree.items() if deg == 0
        ]
        heapq.heapify(ready)
        processed = 0
        while ready:
            _idx, src = heapq.heappop(ready)
            processed += 1
            for dst in adjacency[src]:
                depth[dst] = max(depth[dst], depth[src] + 1)
                indegree[dst] -= 1
                if indegree[dst] == 0:
                    heapq.heappush(ready, (order_index[dst], dst))
        if processed != len(nodes):
            return None
        by_depth: Dict[int, List[str]] = {}
        for nid in sorted(adjacency, key=lambda x: order_index[x]):
            by_depth.setdefault(depth[nid], []).append(nid)
        return [
            [self._nodes[nid] for nid in sorted(ids, key=lambda x: order_index[x])]
            for _d, ids in sorted(by_depth.items())
        ]

    def refresh_view(self, emit: bool = False) -> None:
        """按连接关系刷新流程画布：串行纵向、并列横向排列并重绘连线。"""
        self._scene.clearSelection()
        self._press_node = None
        self._press_moved = False
        gnode = self._group_node.get(DEFAULT_GROUP)
        if gnode is not None:
            gnode.setPos(0, 0)
        layers = self._layout_levels_from_links()
        if layers is not None:
            self._level_nodes = layers
        self._relayout(compact=True, emit=False)
        self.fit_graph()
        self.viewport().update()
        if emit:
            self.pipeline_changed.emit()

    def fit_graph(self) -> None:
        self.fitInView(
            self._scene.itemsBoundingRect().adjusted(-140, -100, 140, 120),
            Qt.AspectRatioMode.KeepAspectRatio,
        )

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._fitted:
            self._fitted = True
            self.fit_graph()

    def contextMenuEvent(self, event) -> None:
        node = self._node_at(event.pos())
        if node is not None and node.node_type == "group":
            self._show_group_menu(node, event)
            return
        if node is not None and node.node_type == "tool":
            self._show_tool_menu(node, event)
            return
        self._show_view_menu(event)

    def _show_group_menu(self, node: FlowNodeItem, event) -> None:
        """分组节点右键菜单：向该分组添加工具。"""
        menu = QMenu(self)
        act_add = menu.addAction(
            fa_icon("plus", normal="#475569", active="#2563EB", size=14),
            "添加工具…",
        )
        act_pick = menu.addAction(
            fa_icon("list", normal="#475569", active="#2563EB", size=14),
            "选择添加工具…",
        )
        chosen = menu.exec(event.globalPos())
        if chosen in (act_add, act_pick):
            self._pick_and_add_tool(node)

    def _node_menu_label(self, node: FlowNodeItem) -> str:
        same = [
            n for n in self._nodes.values()
            if n.node_type == "tool" and n.title == node.title
        ]
        if len(same) > 1:
            return f"{node.title}（{node.node_id}）"
        return node.title

    def _relation_summary(self, node_ids: List[str]) -> str:
        labels = [
            self._node_menu_label(self._nodes[nid])
            for nid in node_ids
            if nid in self._nodes
        ]
        return "、".join(labels) if labels else "无"

    def _populate_relation_menu(
        self, submenu: QMenu, node: FlowNodeItem, relation: str, current: List[str]
    ) -> None:
        current_set = set(current)
        tip = submenu.addAction("勾选节点建立关系，取消勾选删除")
        tip.setEnabled(False)
        if current:
            act_clear = submenu.addAction(
                fa_icon("eraser", normal="#64748B", active="#0F172A", size=14),
                "清除已选",
            )
            act_clear.triggered.connect(
                lambda _checked=False, nid=node.node_id, rel=relation:
                self._clear_relation(nid, rel)
            )
        submenu.addSeparator()
        others = [
            n for n in self._ordered_tool_nodes()
            if n.node_id != node.node_id
        ]
        if not others:
            empty = submenu.addAction("没有其他节点")
            empty.setEnabled(False)
            return
        for other in others:
            act = submenu.addAction(self._node_menu_label(other))
            act.setCheckable(True)
            act.setChecked(other.node_id in current_set)
            act.triggered.connect(
                lambda checked=False, nid=node.node_id, rel=relation,
                oid=other.node_id: self._on_relation_toggled(
                    nid, rel, oid, bool(checked)
                )
            )

    def _build_tool_menu(self, node: FlowNodeItem) -> QMenu:
        """构建工具节点右键菜单（执行/状态/前后关系/增删）。"""
        menu = QMenu(self)
        act_run = menu.addAction(
            fa_icon("play", normal="#059669", active="#059669", size=14),
            "执行此节点",
        )
        act_run.setData("run")
        act_run_to = menu.addAction(
            fa_icon("forward-step", normal="#2563EB", active="#2563EB", size=14),
            "执行到此节点（串行至此）",
        )
        act_run_to.setData("run_to")
        act_clear_status = menu.addAction(
            fa_icon("eraser", normal="#64748B", active="#0F172A", size=14),
            "清除节点状态",
        )
        act_clear_status.setData("clear_status")
        menu.addSeparator()

        prev_ids = self.predecessors_of(node.node_id)
        next_ids = self.successors_of(node.node_id)
        prev_menu = menu.addMenu(
            fa_icon("chevron-up", normal="#475569", active="#2563EB", size=14),
            f"上一个节点：{self._relation_summary(prev_ids)}",
        )
        self._populate_relation_menu(prev_menu, node, "prev", prev_ids)
        next_menu = menu.addMenu(
            fa_icon("chevron-down", normal="#475569", active="#2563EB", size=14),
            f"后一个节点：{self._relation_summary(next_ids)}",
        )
        self._populate_relation_menu(next_menu, node, "next", next_ids)
        menu.addSeparator()

        act_add = menu.addAction(
            fa_icon("plus", normal="#475569", active="#2563EB", size=14),
            "在其后添加工具…",
        )
        act_add.setData("add_after")
        act_parallel = menu.addAction(
            fa_icon("git-branch", normal="#475569", active="#2563EB", size=14),
            "并列添加工具（同层，仍串行执行）…",
        )
        act_parallel.setData("add_parallel")
        act_remove = menu.addAction(
            fa_icon("trash", normal="#DC2626", active="#DC2626", size=14),
            "移除此工具",
        )
        act_remove.setData("remove")
        menu.addSeparator()
        act_pick = menu.addAction(
            fa_icon("list", normal="#475569", active="#2563EB", size=14),
            "选择添加工具…",
        )
        act_pick.setData("add_after")
        return menu

    def _show_tool_menu(self, node: FlowNodeItem, event) -> None:
        """工具节点右键菜单：执行节点/执行到此、前后关系、添加、移除、清除状态。

        流程按 (level, order) 串行执行；关系连线用于配置节点间「上一个/后一个」展示关系，
        默认可删除或重选，重选后立即更新画布面板与保存结构。
        """
        menu = self._build_tool_menu(node)
        chosen = menu.exec(event.globalPos())
        if chosen is None:
            return
        action = str(chosen.data() or "")
        if action == "run":
            self.execute_requested.emit("single", node.node_id)
        elif action == "run_to":
            self.execute_requested.emit("to_node", node.node_id)
        elif action == "clear_status":
            self.set_node_status(node.node_id, "")
        elif action == "add_after":
            # 顺序添加：在该工具所在层级之后插入新层级
            self._pick_and_add_tool(node)
        elif action == "add_parallel":
            # 并列添加：与该工具同层级并排（执行仍按从左到右串行）
            self._pick_and_add_tool(node, parallel=True)
        elif action == "remove":
            self._remove_tool_node(node)

    def _build_view_menu(self) -> QMenu:
        """空白处右键菜单：添加工具 + 刷新/视图辅助操作。"""
        menu = QMenu(self)
        act_pick = menu.addAction(
            fa_icon("plus", normal="#475569", active="#2563EB", size=14),
            "选择添加工具…",
        )
        act_pick.setData("pick")
        menu.addSeparator()
        act_refresh = menu.addAction(
            fa_icon("refresh-cw", normal="#2563EB", active="#2563EB", size=14),
            "刷新界面",
        )
        act_refresh.setData("refresh")
        act_refresh.setToolTip("重新按层级对齐节点、重绘连线并适应视图")
        menu.addSeparator()
        act_clear = menu.addAction(
            fa_icon("eraser", normal="#64748B", active="#0F172A", size=14),
            "清除全部节点状态",
        )
        act_clear.setData("clear_status")
        act_fit = menu.addAction(
            fa_icon("maximize", normal="#475569", active="#2563EB", size=14),
            "适应视图",
        )
        act_fit.setData("fit")
        act_zoom_in = menu.addAction(
            fa_icon("zoom-in", normal="#475569", active="#2563EB", size=14),
            "放大",
        )
        act_zoom_in.setData("zoom_in")
        act_zoom_out = menu.addAction(
            fa_icon("zoom-out", normal="#475569", active="#2563EB", size=14),
            "缩小",
        )
        act_zoom_out.setData("zoom_out")
        return menu

    def _show_view_menu(self, event) -> None:
        """空白处右键菜单：添加工具 + 刷新/视图辅助操作。"""
        menu = self._build_view_menu()
        chosen = menu.exec(event.globalPos())
        if chosen is None:
            return
        action = str(chosen.data() or "")
        if action == "pick":
            self._pick_and_add_tool(None)
        elif action == "refresh":
            self.refresh_view(emit=True)
        elif action == "clear_status":
            self.clear_node_statuses()
        elif action == "fit":
            self.fit_graph()
        elif action == "zoom_in":
            self.scale(1.2, 1.2)
        elif action == "zoom_out":
            self.scale(1.0 / 1.2, 1.0 / 1.2)
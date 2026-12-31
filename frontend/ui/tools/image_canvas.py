"""图像标注画布（自绘 QWidget）。

能力：
    - 显示原图并支持滚轮缩放、中键平移、适应窗口（F）
    - 左键拖拽在图像坐标系内绘制矩形框（通过 sig_new_box 上报）
    - 叠加显示已有标注 / AI 候选框（Overlay 由外部传入，颜色区分来源）
    - 单击选中、双击或 Del 删除可编辑框（locked 框不可删，AI 框在人工页解锁后可编辑）

坐标约定：一切几何量（绘制、上报）均为**原图像素坐标**，由视图变换
（scale/offset）与控件坐标互转，保证数据层只存原图坐标。
"""
from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, List, Optional

from PyQt6.QtCore import QEvent, QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen, QPixmap, QPolygonF
from PyQt6.QtWidgets import QLineEdit, QWidget

from frontend.ui.common.fa_icons import icon_pixmap

_BG = QColor("#F1F5F9")
_MIN_SCALE = 0.02
_MAX_SCALE = 64.0
_PIXMAP_CACHE_MAX = 4


def _convex_hull(points: List[QPointF]) -> List[QPointF]:
    pts = sorted(points, key=lambda p: (p.x(), p.y()))
    unique: List[QPointF] = []
    for p in pts:
        if not unique or abs(p.x() - unique[-1].x()) > 1e-9 or abs(p.y() - unique[-1].y()) > 1e-9:
            unique.append(p)
    if len(unique) <= 2:
        return unique

    def cross(o: QPointF, a: QPointF, b: QPointF) -> float:
        return (a.x() - o.x()) * (b.y() - o.y()) - (a.y() - o.y()) * (b.x() - o.x())

    lower: List[QPointF] = []
    for p in unique:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 1e-9:
            lower.pop()
        lower.append(p)
    upper: List[QPointF] = []
    for p in reversed(unique):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 1e-9:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def min_area_rect_points(points) -> List[List[float]]:
    """四点/多边形最小面积外接旋转矩形；返回 4 个角点（从左上起顺时针）。"""
    pts: List[QPointF] = []
    for p in points or []:
        if isinstance(p, QPointF):
            pts.append(QPointF(p))
        else:
            try:
                pts.append(QPointF(float(p[0]), float(p[1])))
            except (TypeError, ValueError, IndexError):
                continue
    hull = _convex_hull(pts)
    if len(hull) < 3:
        return []
    best_area = float("inf")
    best_corners: List[QPointF] = []
    n = len(hull)
    for i in range(n):
        p1, p2 = hull[i], hull[(i + 1) % n]
        dx, dy = p2.x() - p1.x(), p2.y() - p1.y()
        length = math.hypot(dx, dy)
        if length <= 1e-9:
            continue
        ux, uy = dx / length, dy / length
        vx, vy = -uy, ux
        us = [p.x() * ux + p.y() * uy for p in hull]
        vs = [p.x() * vx + p.y() * vy for p in hull]
        u_min, u_max = min(us), max(us)
        v_min, v_max = min(vs), max(vs)
        area = (u_max - u_min) * (v_max - v_min)
        if area < best_area - 1e-9:
            best_area = area
            best_corners = [
                QPointF(u * ux + v * vx, u * uy + v * vy)
                for u, v in ((u_min, v_min), (u_max, v_min), (u_max, v_max), (u_min, v_max))
            ]
    if len(best_corners) != 4:
        return []
    cx = sum(p.x() for p in best_corners) / 4.0
    cy = sum(p.y() for p in best_corners) / 4.0
    ordered = sorted(
        best_corners, key=lambda p: math.atan2(p.y() - cy, p.x() - cx)
    )
    start = min(range(4), key=lambda i: ordered[i].x() + ordered[i].y())
    ordered = ordered[start:] + ordered[:start]
    return [[round(p.x(), 1), round(p.y(), 1)] for p in ordered]


@dataclass
class Overlay:
    """画布上叠加显示的一个标注（图像像素坐标系）。"""

    rect: QRectF
    color: QColor
    label: str
    locked: bool = False
    annotation: Any = None  # 关联的 Annotation（供删除/编辑回写）
    points: List[QPointF] = field(default_factory=list)
    text: str = ""


class ImageCanvas(QWidget):
    """可缩放平移的标注画布。"""

    sig_new_box = pyqtSignal(str, object)  # label(页面后填), QRectF
    sig_new_quad = pyqtSignal(str, object)  # label, [[x,y],...] (4 点)
    sig_new_obb = pyqtSignal(str, object)  # label, [[x,y],...] (旋转框 4 点)
    sig_new_keypoint = pyqtSignal(str, object)  # label, [[x,y],...] (关键点)
    sig_new_cls = pyqtSignal(str)  # label（整图分类）
    sig_new_poly = pyqtSignal(str, object)  # label, [[x,y],...] (画笔/多边形)
    sig_delete_annotation = pyqtSignal(object)  # Annotation
    sig_update_annotation = pyqtSignal(object, object)  # Annotation, 新坐标
    sig_update_annotation_text = pyqtSignal(object, str)  # Annotation, 新文本（OCR 标签内联编辑）
    sig_copy_annotation = pyqtSignal(object)  # Annotation
    sig_zoom_changed = pyqtSignal(float)  # 缩放倍率变化（用于工具条显示 %）
    sig_prev_sample = pyqtSignal()
    sig_next_sample = pyqtSignal()
    sig_tool_hotkey = pyqtSignal(str)  # 工具快捷键
    sig_sam_prompt_changed = pyqtSignal()  # SAM 提示点/框变化
    sig_undo = pyqtSignal()
    sig_redo = pyqtSignal()

    # 工具模式："select" / "rect" / "quad"（四点 OCR 框） / "obb"（旋转框）
    #          / "keypoint" / "cls" / "polygon" / "brush" / "eraser" / "sam"
    TOOL_SELECT = "select"
    TOOL_RECT = "rect"
    TOOL_QUAD = "quad"
    TOOL_OBB = "obb"
    TOOL_KEYPOINT = "keypoint"
    TOOL_CLS = "cls"
    TOOL_POLYGON = "polygon"
    TOOL_BRUSH = "brush"
    TOOL_ERASER = "eraser"
    TOOL_SAM = "sam"

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._pixmap: Optional[QPixmap] = None
        self._current_path = ""
        self._pixmap_cache: "OrderedDict[str, QPixmap]" = OrderedDict()
        self._overlays: List[Overlay] = []
        self._selected: Optional[Overlay] = None
        self._tool = self.TOOL_RECT

        # 视图参数：图像 (0,0) 在控件中的位置 offset，放大倍数 scale
        self._scale = 1.0
        self._offset = QPointF(0, 0)
        self._auto_fit = True

        # 拖拽画框 / 平移状态
        self._pressed = False
        self._panning = False
        self._press_pos = QPointF()
        self._last_pos = QPointF()
        self._draw_start: Optional[QPointF] = None  # 图像坐标
        self._draw_rect: Optional[QRectF] = None
        self._quad_points: List[QPointF] = []
        self._kp_points: List[QPointF] = []
        self._poly_points: List[QPointF] = []
        self._poly_hover: Optional[QPointF] = None
        self._brush_points: List[QPointF] = []
        self._brushing = False
        self._last_brush_pos = QPointF()

        # SAM 交互式辅助：提示点（图像坐标, 1 正 / 0 负）与框提示
        self._sam_points: List[tuple] = []
        self._sam_box: Optional[QRectF] = None
        self._sam_drag_start: Optional[QPointF] = None
        self._sam_drag_rect: Optional[QRectF] = None

        # 已选中标注的编辑状态（移动 / 矩形控制点缩放 / 多边形顶点）
        self._editing_overlay: Optional[Overlay] = None
        self._edit_kind = ""
        self._edit_handle = -1
        self._edit_start_img = QPointF()
        self._edit_origin_rect: Optional[QRectF] = None
        self._edit_origin_points: List[QPointF] = []
        self._edit_preview_rect: Optional[QRectF] = None
        self._edit_preview_points: List[QPointF] = []

        self._label_provider = lambda: ""  # 供页面注入，决定新框的默认标签
        self._readonly = False
        self._label_editor: Optional[QLineEdit] = None
        self._label_edit_overlay: Optional[Overlay] = None
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setMinimumSize(320, 240)

    def set_label_provider(self, provider) -> None:
        """注入新建矩形时的标签获取回调。"""
        self._label_provider = provider

    def set_readonly(self, readonly: bool) -> None:
        """只读预览模式（如预处理图预览）：禁止绘制与编辑叠加层。"""
        readonly = bool(readonly)
        if readonly == self._readonly:
            return
        if readonly:
            self._close_label_editor(commit=False)
            self._reset_edit()
            self._draw_start = None
            self._draw_rect = None
            self._quad_points = []
            self._kp_points = []
            self._poly_points = []
            self._poly_hover = None
            self._brush_points = []
            self._brushing = False
            self._sam_points = []
            self._sam_box = None
            self._sam_drag_start = None
            self._sam_drag_rect = None
            self._selected = None
            self.sig_sam_prompt_changed.emit()
        self._readonly = readonly
        self._update_cursor()
        self.update()

    def is_readonly(self) -> bool:
        return self._readonly

    def clear_sam_prompts(self) -> None:
        """清除 SAM 提示点/框。"""
        self._sam_points = []
        self._sam_box = None
        self._sam_drag_start = None
        self._sam_drag_rect = None
        self.update()
        self.sig_sam_prompt_changed.emit()

    def sam_prompts(self) -> dict:
        """返回当前 SAM 提示：点 [[x, y, label], ...] 与框 [x1, y1, x2, y2]。"""
        points = [
            [round(p.x(), 1), round(p.y(), 1), int(label)]
            for p, label in self._sam_points
        ]
        box = None
        if self._sam_box is not None:
            r = self._sam_box
            box = [round(r.left(), 1), round(r.top(), 1),
                   round(r.right(), 1), round(r.bottom(), 1)]
        return {"points": points, "box": box}

    def selected_annotation(self):
        """当前选中叠加层对应的 Annotation（无选中返回 None）。"""
        if self._selected is None:
            return None
        return getattr(self._selected, "annotation", None)

    def set_tool(self, tool: str) -> None:
        """设置交互工具模式。"""
        if tool not in (
            self.TOOL_SELECT, self.TOOL_RECT, self.TOOL_QUAD, self.TOOL_OBB,
            self.TOOL_KEYPOINT, self.TOOL_CLS, self.TOOL_POLYGON,
            self.TOOL_BRUSH, self.TOOL_ERASER, self.TOOL_SAM,
        ):
            return
        self._close_label_editor(commit=True)
        self._tool = tool
        self._draw_start = None
        self._draw_rect = None
        self._quad_points = []
        self._kp_points = []
        self._poly_points = []
        self._poly_hover = None
        self._brush_points = []
        self._brushing = False
        self._sam_points = []
        self._sam_box = None
        self._sam_drag_start = None
        self._sam_drag_rect = None
        self.sig_sam_prompt_changed.emit()
        self._reset_edit()
        self._update_cursor()
        self.update()

    def _update_cursor(self) -> None:
        if self._panning:
            shape = Qt.CursorShape.ClosedHandCursor
        elif self._readonly:
            shape = Qt.CursorShape.ArrowCursor
        elif self._tool == self.TOOL_SELECT:
            shape = Qt.CursorShape.ArrowCursor
        elif self._tool == self.TOOL_ERASER:
            shape = Qt.CursorShape.PointingHandCursor
        elif self._tool == self.TOOL_CLS:
            shape = Qt.CursorShape.PointingHandCursor
        else:
            shape = Qt.CursorShape.CrossCursor
        self.setCursor(shape)

    # ------------------------------------------------------------------ #
    # 图像与叠加层
    # ------------------------------------------------------------------ #
    def set_image_path(self, path: str) -> bool:
        """加载图像；失败返回 False（保留原图）。"""
        if not path:
            self._close_label_editor(commit=False)
            self._pixmap = None
            self._current_path = ""
            self._overlays = []
            self._selected = None
            self._quad_points = []
            self._poly_points = []
            self._poly_hover = None
            self._brush_points = []
            self._brushing = False
            self._sam_points = []
            self._sam_box = None
            self._sam_drag_start = None
            self._sam_drag_rect = None
            self._reset_edit()
            self._auto_fit = True
            self.update()
            return False
        if path == self._current_path and self._pixmap is not None:
            return True
        self._close_label_editor(commit=True)
        pm = self._pixmap_cache.pop(path, None)
        if pm is None or pm.isNull():
            pm = QPixmap(path)
            if pm.isNull():
                return False
            self._pixmap_cache[path] = pm
            while len(self._pixmap_cache) > _PIXMAP_CACHE_MAX:
                self._pixmap_cache.popitem(last=False)
        else:
            self._pixmap_cache[path] = pm
        self._current_path = path
        self._pixmap = pm
        self._selected = None
        self._sam_points = []
        self._sam_box = None
        self._sam_drag_start = None
        self._sam_drag_rect = None
        self._reset_edit()
        self.fit_image()  # 每次切换图像都重新适应窗口
        self.update()
        return True

    def set_image_data(self, data: bytes, cache_key: str = "") -> bool:
        """从内存字节加载图像（如未落盘的预处理预览）；失败保留原图。"""
        if not data:
            return False
        key = cache_key or f"bytes:{len(data)}"
        if key == self._current_path and self._pixmap is not None:
            return True
        self._close_label_editor(commit=True)
        pm = self._pixmap_cache.pop(key, None)
        if pm is None or pm.isNull():
            pm = QPixmap()
            if not pm.loadFromData(data):
                return False
            self._pixmap_cache[key] = pm
            while len(self._pixmap_cache) > _PIXMAP_CACHE_MAX:
                self._pixmap_cache.popitem(last=False)
        else:
            self._pixmap_cache[key] = pm
        self._current_path = key
        self._pixmap = pm
        self._selected = None
        self._sam_points = []
        self._sam_box = None
        self._sam_drag_start = None
        self._sam_drag_rect = None
        self._reset_edit()
        self.fit_image()
        self.update()
        return True

    def _reset_edit(self) -> None:
        self._editing_overlay = None
        self._edit_kind = ""
        self._edit_handle = -1
        self._edit_origin_rect = None
        self._edit_origin_points = []
        self._edit_preview_rect = None
        self._edit_preview_points = []

    def image_size(self) -> tuple:
        if self._pixmap is not None:
            return self._pixmap.width(), self._pixmap.height()
        return (0, 0)

    def set_overlays(self, overlays: List[Overlay]) -> None:
        """设置叠加框列表（含人工 + AI）。自动清理失效选择。"""
        self._overlays = list(overlays)
        if self._editing_overlay is not None and self._editing_overlay not in self._overlays:
            self._reset_edit()
        if self._selected is not None and self._selected not in self._overlays:
            self._selected = None
        if self._label_editor is not None:
            ann = getattr(self._label_edit_overlay, "annotation", None)
            ann_id = getattr(ann, "ann_id", "")
            fresh = next(
                (ov for ov in self._overlays
                 if getattr(ov.annotation, "ann_id", "") == ann_id),
                None,
            ) if ann_id else None
            if fresh is None:
                self._close_label_editor(commit=False)
            else:
                self._label_edit_overlay = fresh
                self._position_label_editor()
        self.update()

    # ------------------------------------------------------------------ #
    # OCR 标签内联编辑
    # ------------------------------------------------------------------ #
    def _overlay_label_rect(self, ov: Overlay) -> QRectF:
        font = QFont("Microsoft YaHei", 11)
        fm = QFontMetrics(font)
        text = ov.label or "?"
        if ov.text:
            text = f"{text}: {ov.text}"
        tw = fm.horizontalAdvance(text) + 16.0 / self._scale
        th = fm.height()
        label_rect = QRectF(
            ov.rect.x(), ov.rect.y() - th + 4.0 / self._scale,
            max(tw, ov.rect.width()), th,
        )
        if label_rect.y() < 0:
            label_rect.moveTop(ov.rect.y() + 4.0 / self._scale)
        return label_rect

    def _label_rect_widget(self, ov: Overlay) -> QRectF:
        rect = self._overlay_label_rect(ov)
        top_left = self._i2w(rect.topLeft())
        bottom_right = self._i2w(rect.bottomRight())
        return QRectF(top_left, bottom_right).normalized()

    def _label_overlay_at(self, pos: QPointF) -> Optional[Overlay]:
        if self._pixmap is None:
            return None
        for ov in reversed(self._overlays):
            ann = ov.annotation
            if ann is None or getattr(ann, "type", "") != "ocr_quad":
                continue
            if self._label_rect_widget(ov).adjusted(-2, -2, 2, 2).contains(pos):
                return ov
        return None

    def start_label_edit(self, annotation) -> bool:
        """打开指定 OCR 标注的标签内联文本编辑框。"""
        ann_id = getattr(annotation, "ann_id", "")
        if not ann_id:
            return False
        ov = next(
            (o for o in self._overlays
             if getattr(o.annotation, "ann_id", "") == ann_id),
            None,
        )
        if ov is None:
            return False
        self._selected = ov
        self._open_label_editor(ov)
        return self._label_editor is not None

    def _open_label_editor(self, ov: Overlay) -> None:
        ann = ov.annotation
        if ann is None or getattr(ann, "type", "") != "ocr_quad":
            return
        if not self._editable(ov):
            return
        if self._label_editor is not None:
            self._close_label_editor(commit=True)
            ann_id = getattr(ann, "ann_id", "")
            ov = next(
                (o for o in self._overlays
                 if getattr(o.annotation, "ann_id", "") == ann_id),
                None,
            )
            if ov is None:
                return
            ann = ov.annotation
        self._label_edit_overlay = ov
        ed = QLineEdit(self)
        ed.setText(str(getattr(ann, "text", "") or ""))
        ed.setPlaceholderText("输入文本，Enter 完成")
        ed.setStyleSheet(
            "QLineEdit { background: #FFFFFF; border: 2px solid #2563EB;"
            " border-radius: 6px; padding: 0 6px; font-size: 12px;"
            " color: #0F172A; }"
        )
        ed.installEventFilter(self)
        ed.returnPressed.connect(lambda: self._close_label_editor(commit=True))
        ed.editingFinished.connect(lambda: self._close_label_editor(commit=True))
        self._label_editor = ed
        self._position_label_editor()
        ed.show()
        ed.raise_()
        ed.setFocus(Qt.FocusReason.OtherFocusReason)
        ed.selectAll()
        self.update()

    def _position_label_editor(self) -> None:
        ed = self._label_editor
        ov = self._label_edit_overlay
        if ed is None or ov is None:
            return
        rect = self._label_rect_widget(ov)
        max_w = max(100.0, float(self.width()) - 8.0)
        width = min(max(160.0, rect.width()), max_w)
        height = max(24.0, min(max(rect.height(), 24.0), 32.0))
        x = max(4.0, min(rect.x(), max(4.0, self.width() - width - 4.0)))
        y = max(4.0, min(rect.y(), max(4.0, self.height() - height - 4.0)))
        ed.setGeometry(int(x), int(y), int(width), int(height))

    def _close_label_editor(self, commit: bool) -> None:
        ed = self._label_editor
        if ed is None:
            return
        ov = self._label_edit_overlay
        ann = getattr(ov, "annotation", None)
        new_text = ed.text().strip()
        self._label_editor = None
        self._label_edit_overlay = None
        ed.removeEventFilter(self)
        ed.hide()
        ed.deleteLater()
        self.update()
        if not commit or ann is None:
            return
        old_text = str(getattr(ann, "text", "") or "")
        if new_text != old_text:
            self.sig_update_annotation_text.emit(ann, new_text)

    def eventFilter(self, obj, event) -> bool:
        if obj is self._label_editor and event.type() == QEvent.Type.KeyPress:
            if event.key() == Qt.Key.Key_Escape:
                self._close_label_editor(commit=False)
                return True
        return super().eventFilter(obj, event)

    # ------------------------------------------------------------------ #
    # 视图变换
    # ------------------------------------------------------------------ #
    def fit_image(self) -> None:
        """整体适应控件可视区域（留边距）。"""
        if self._pixmap is None or self.width() < 8 or self.height() < 8:
            return
        pw, ph = self._pixmap.width(), self._pixmap.height()
        margin = 24.0
        scale = min(
            (self.width() - margin) / pw,
            (self.height() - margin) / ph,
        )
        scale = max(0.05, min(scale, 8.0))
        self._scale = scale
        self._offset = QPointF(
            (self.width() - pw * scale) / 2.0,
            (self.height() - ph * scale) / 2.0,
        )
        self._auto_fit = True
        self.update()
        self.sig_zoom_changed.emit(self._scale)

    def _zoom_at(self, factor: float, anchor: QPointF) -> None:
        old = self._scale
        new = max(_MIN_SCALE, min(old * factor, _MAX_SCALE))
        if abs(new - old) < 1e-6:
            return
        img_x = (anchor.x() - self._offset.x()) / old
        img_y = (anchor.y() - self._offset.y()) / old
        self._scale = new
        self._offset = QPointF(
            anchor.x() - img_x * new, anchor.y() - img_y * new
        )
        self._auto_fit = False
        self.update()
        self.sig_zoom_changed.emit(self._scale)

    def zoom_in(self) -> None:
        """以控件中心放大一拍。"""
        if self._pixmap is None:
            return
        self._zoom_at(
            1.18, QPointF(self.width() / 2.0, self.height() / 2.0)
        )

    def zoom_out(self) -> None:
        """以控件中心缩小一拍。"""
        if self._pixmap is None:
            return
        self._zoom_at(
            1.0 / 1.18, QPointF(self.width() / 2.0, self.height() / 2.0)
        )

    def _w2i(self, pos: QPointF) -> QPointF:
        return QPointF(
            (pos.x() - self._offset.x()) / self._scale,
            (pos.y() - self._offset.y()) / self._scale,
        )

    def _image_rect(self) -> Optional[QRectF]:
        if self._pixmap is None:
            return None
        return QRectF(0, 0, self._pixmap.width(), self._pixmap.height())

    def _clamp_to_image(self, pt: QPointF) -> QPointF:
        rect = self._image_rect()
        if rect is None:
            return pt
        return QPointF(
            max(rect.left(), min(pt.x(), rect.right())),
            max(rect.top(), min(pt.y(), rect.bottom())),
        )

    def _i2w(self, pt: QPointF) -> QPointF:
        return QPointF(
            pt.x() * self._scale + self._offset.x(),
            pt.y() * self._scale + self._offset.y(),
        )

    def _near_first_vertex(self, pos: QPointF) -> bool:
        if not self._poly_points:
            return False
        first = self._i2w(self._poly_points[0])
        return (pos - first).manhattanLength() <= 10.0

    def _finish_polygon(self) -> None:
        pts = self._poly_points
        self._poly_points = []
        self._poly_hover = None
        self.update()
        if len(pts) >= 3:
            coords = [[round(p.x(), 1), round(p.y(), 1)] for p in pts]
            self.sig_new_poly.emit(self._label_provider() or "", coords)

    def _finish_keypoints(self) -> None:
        pts = self._kp_points
        self._kp_points = []
        self.update()
        if pts:
            coords = [[round(p.x(), 1), round(p.y(), 1)] for p in pts]
            self.sig_new_keypoint.emit(self._label_provider() or "", coords)

    def _snap_point(self, pt: QPointF, exclude_ann_id: str = "") -> QPointF:
        """拖拽/落点吸附：附近已有标注顶点与图像四角。"""
        rect = self._image_rect()
        if rect is None:
            return pt
        threshold = 10.0 / self._scale
        candidates: List[QPointF] = [
            QPointF(rect.left(), rect.top()),
            QPointF(rect.right(), rect.top()),
            QPointF(rect.right(), rect.bottom()),
            QPointF(rect.left(), rect.bottom()),
        ]
        for ov in self._overlays:
            ann = ov.annotation
            if exclude_ann_id and getattr(ann, "ann_id", "") == exclude_ann_id:
                continue
            if getattr(ann, "type", "") == "cls":
                continue
            if ov.points:
                candidates.extend(ov.points)
            else:
                candidates.extend([
                    ov.rect.topLeft(), ov.rect.topRight(),
                    ov.rect.bottomRight(), ov.rect.bottomLeft(),
                ])
        best: Optional[QPointF] = None
        best_d = threshold
        for cand in candidates:
            d = math.hypot(cand.x() - pt.x(), cand.y() - pt.y())
            if d <= best_d:
                best_d = d
                best = cand
        return QPointF(best) if best is not None else pt

    def _copy_source_annotation(self):
        if self._selected is not None and self._editable(self._selected):
            return self._selected.annotation
        for ov in reversed(self._overlays):
            ann = ov.annotation
            if (
                ann is not None
                and not ov.locked
                and getattr(ann, "type", "") != "cls"
            ):
                return ann
        return None

    def _delete_vertex_at(self, pos: QPointF) -> bool:
        candidates: List[Overlay] = []
        if self._selected is not None:
            candidates.append(self._selected)
        candidates.extend(reversed(self._overlays))
        for ov in candidates:
            if not self._editable(ov) or not ov.points:
                continue
            ann_type = getattr(ov.annotation, "type", "")
            if ann_type not in ("poly", "keypoint"):
                continue
            idx = self._hit_handle(ov, pos)
            if idx < 0:
                continue
            min_keep = 3 if ann_type == "poly" else 1
            if len(ov.points) <= min_keep:
                return False
            coords = [
                [round(p.x(), 1), round(p.y(), 1)]
                for i, p in enumerate(ov.points) if i != idx
            ]
            self._selected = None
            self._reset_edit()
            self.update()
            self.sig_update_annotation.emit(ov.annotation, coords)
            return True
        return False

    def _insert_vertex_at(self, pos: QPointF) -> bool:
        img = self._w2i(pos)
        candidates: List[Overlay] = []
        if self._selected is not None:
            candidates.append(self._selected)
        ov = self._overlay_at(pos)
        if ov is not None:
            candidates.append(ov)
        threshold = 12.0 / self._scale
        for cand in candidates:
            if not self._editable(cand) or not cand.points:
                continue
            ann_type = getattr(cand.annotation, "type", "")
            if ann_type != "poly" or len(cand.points) < 3:
                continue
            if self._hit_handle(cand, pos) >= 0:
                continue
            pts = cand.points
            best_i = -1
            best_point: Optional[QPointF] = None
            best_d = threshold
            n = len(pts)
            for i in range(n):
                a, b = pts[i], pts[(i + 1) % n]
                dx, dy = b.x() - a.x(), b.y() - a.y()
                len2 = dx * dx + dy * dy
                if len2 <= 1e-9:
                    continue
                t = ((img.x() - a.x()) * dx + (img.y() - a.y()) * dy) / len2
                t = max(0.0, min(1.0, t))
                px, py = a.x() + t * dx, a.y() + t * dy
                d = math.hypot(img.x() - px, img.y() - py)
                if d <= best_d:
                    best_d = d
                    best_i = i
                    best_point = QPointF(px, py)
            if best_i < 0 or best_point is None:
                continue
            coords = [[round(p.x(), 1), round(p.y(), 1)] for p in pts]
            coords.insert(
                best_i + 1,
                [round(best_point.x(), 1), round(best_point.y(), 1)],
            )
            self._reset_edit()
            self.update()
            self.sig_update_annotation.emit(cand.annotation, coords)
            return True
        return False

    # ------------------------------------------------------------------ #
    # 选中标注编辑（移动 / 缩放 / 顶点拖动）
    # ------------------------------------------------------------------ #
    @staticmethod
    def _rect_handles(rect: QRectF) -> List[QPointF]:
        x1, y1, x2, y2 = rect.left(), rect.top(), rect.right(), rect.bottom()
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        return [
            QPointF(x1, y1), QPointF(cx, y1), QPointF(x2, y1),
            QPointF(x2, cy), QPointF(x2, y2), QPointF(cx, y2),
            QPointF(x1, y2), QPointF(x1, cy),
        ]

    def _editable(self, ov: Optional[Overlay]) -> bool:
        return bool(
            not self._readonly
            and ov is not None
            and not ov.locked
            and ov.annotation is not None
            and getattr(ov.annotation, "type", "") != "cls"
        )

    def _hit_handle(self, ov: Overlay, pos: QPointF) -> int:
        if ov.points:
            for idx, pt in enumerate(ov.points):
                if (pos - self._i2w(pt)).manhattanLength() <= 10.0:
                    return idx
            return -1
        for idx, pt in enumerate(self._rect_handles(ov.rect)):
            if (pos - self._i2w(pt)).manhattanLength() <= 10.0:
                return idx
        return -1

    def _begin_edit(self, pos: QPointF) -> bool:
        if self._selected is not None and self._editable(self._selected):
            handle = self._hit_handle(self._selected, pos)
            if handle >= 0:
                self._editing_overlay = self._selected
                self._edit_kind = "vertex" if self._selected.points else "resize"
                self._edit_handle = handle
                self._start_edit_origin(self._selected, pos)
                return True
        ov = self._overlay_at(pos)
        if self._editable(ov):
            self._selected = ov
            self._editing_overlay = ov
            self._edit_kind = "move"
            self._edit_handle = -1
            self._start_edit_origin(ov, pos)
            self.update()
            return True
        return False

    def _start_edit_origin(self, ov: Overlay, pos: QPointF) -> None:
        self._edit_start_img = self._clamp_to_image(self._w2i(pos))
        self._edit_origin_rect = QRectF(ov.rect)
        self._edit_origin_points = [QPointF(p) for p in ov.points]
        self._edit_preview_rect = QRectF(ov.rect)
        self._edit_preview_points = [QPointF(p) for p in ov.points]
        self.update()

    def _update_edit(self, pos: QPointF) -> None:
        ov = self._editing_overlay
        if ov is None or self._edit_origin_rect is None:
            return
        img = self._image_rect()
        if img is None:
            return
        cur = self._clamp_to_image(self._w2i(pos))
        if self._edit_kind == "move":
            delta = cur - self._edit_start_img
            if ov.points:
                base_rect = ov.rect
                dx = max(-base_rect.left(), min(delta.x(), img.right() - base_rect.right()))
                dy = max(-base_rect.top(), min(delta.y(), img.bottom() - base_rect.bottom()))
                self._edit_preview_points = [
                    QPointF(p.x() + dx, p.y() + dy) for p in self._edit_origin_points
                ]
                xs = [p.x() for p in self._edit_preview_points]
                ys = [p.y() for p in self._edit_preview_points]
                self._edit_preview_rect = QRectF(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))
            else:
                r = self._edit_origin_rect
                dx = max(-r.left(), min(delta.x(), img.right() - r.right()))
                dy = max(-r.top(), min(delta.y(), img.bottom() - r.bottom()))
                self._edit_preview_rect = r.translated(dx, dy)
        elif self._edit_kind == "resize" and self._edit_origin_rect is not None:
            r = self._edit_origin_rect
            x1, y1, x2, y2 = r.left(), r.top(), r.right(), r.bottom()
            h = self._edit_handle
            if h in (0, 1, 2):
                y1 = cur.y()
            if h in (4, 5, 6):
                y2 = cur.y()
            if h in (0, 6, 7):
                x1 = cur.x()
            if h in (2, 3, 4):
                x2 = cur.x()
            nr = QRectF(QPointF(min(x1, x2), min(y1, y2)),
                        QPointF(max(x1, x2), max(y1, y2))).intersected(img)
            if nr.width() >= 2.0 and nr.height() >= 2.0:
                self._edit_preview_rect = nr
        elif self._edit_kind == "vertex" and self._edit_origin_points:
            pts = [QPointF(p) for p in self._edit_origin_points]
            if 0 <= self._edit_handle < len(pts):
                ann_id = getattr(getattr(ov, "annotation", None), "ann_id", "")
                pts[self._edit_handle] = self._snap_point(cur, exclude_ann_id=ann_id)
                self._edit_preview_points = pts
                xs = [p.x() for p in pts]
                ys = [p.y() for p in pts]
                self._edit_preview_rect = QRectF(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))
        self.update()

    def _finish_edit(self):
        ov = self._editing_overlay
        if ov is None:
            return None
        pts = self._edit_preview_points
        rect = self._edit_preview_rect
        origin_rect = self._edit_origin_rect
        origin_points = self._edit_origin_points
        changed = False
        if ov.points:
            n = min(len(pts), len(origin_points))
            changed = (
                len(pts) != len(origin_points)
                or any(
                    abs(pts[i].x() - origin_points[i].x()) > 1e-4
                    or abs(pts[i].y() - origin_points[i].y()) > 1e-4
                    for i in range(n)
                )
            )
            coords = [[round(p.x(), 1), round(p.y(), 1)] for p in pts]
        else:
            changed = bool(rect is not None and origin_rect is not None and rect != origin_rect)
            coords = (
                [round(rect.x(), 1), round(rect.y(), 1),
                 round(rect.right(), 1), round(rect.bottom(), 1)]
                if rect is not None else []
            )
        ann = ov.annotation
        self._reset_edit()
        self.update()
        if changed and coords:
            return ann, coords
        return None

    def _update_hover_cursor(self, pos: QPointF) -> None:
        if self._panning:
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if self._tool != self.TOOL_SELECT:
            self._update_cursor()
            return
        shape = Qt.CursorShape.ArrowCursor
        handle = self._hit_handle(self._selected, pos) if (
            self._selected is not None and self._editable(self._selected)
        ) else -1
        if handle >= 0:
            if self._selected.points:
                shape = Qt.CursorShape.SizeAllCursor
            else:
                shapes = (
                    Qt.CursorShape.SizeFDiagCursor, Qt.CursorShape.SizeVerCursor,
                    Qt.CursorShape.SizeBDiagCursor, Qt.CursorShape.SizeHorCursor,
                    Qt.CursorShape.SizeFDiagCursor, Qt.CursorShape.SizeVerCursor,
                    Qt.CursorShape.SizeBDiagCursor, Qt.CursorShape.SizeHorCursor,
                )
                shape = shapes[handle % len(shapes)]
        elif self._overlay_at(pos) is not None:
            shape = Qt.CursorShape.SizeAllCursor if self._editable(self._overlay_at(pos)) else Qt.CursorShape.PointingHandCursor
        self.setCursor(shape)

    # ------------------------------------------------------------------ #
    # 命中检测
    # ------------------------------------------------------------------ #
    def _overlay_at(self, pos: QPointF) -> Optional[Overlay]:
        if self._pixmap is None:
            return None
        img = self._w2i(pos)
        for ov in reversed(self._overlays):
            if ov.points:
                path_inside = False
                # 简单用外接矩形命中
                if ov.rect.contains(img):
                    path_inside = True
                if path_inside:
                    return ov
            elif ov.rect.contains(img):
                return ov
        return None

    # ------------------------------------------------------------------ #
    # 鼠标 / 键盘事件
    # ------------------------------------------------------------------ #
    def mousePressEvent(self, event) -> None:
        self.setFocus()
        if self._readonly:
            event.accept()
            return
        if event.button() == Qt.MouseButton.MiddleButton:
            self._close_label_editor(commit=True)
            self._panning = True
            self._last_pos = event.position()
            self._update_cursor()
            event.accept()
            return
        if event.button() == Qt.MouseButton.RightButton and self._tool == self.TOOL_SAM:
            self.clear_sam_prompts()
            event.accept()
            return
        if event.button() == Qt.MouseButton.RightButton and self._tool in (
            self.TOOL_QUAD, self.TOOL_OBB, self.TOOL_KEYPOINT,
            self.TOOL_POLYGON, self.TOOL_BRUSH,
        ):
            self._quad_points = []
            self._kp_points = []
            self._poly_points = []
            self._poly_hover = None
            self._brush_points = []
            self._brushing = False
            self.update()
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._tool == self.TOOL_ERASER:
            ov = self._overlay_at(event.position())
            if ov is not None and not ov.locked and ov.annotation is not None:
                self.sig_delete_annotation.emit(ov.annotation)
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._tool == self.TOOL_POLYGON:
            if self._pixmap is None:
                event.accept()
                return
            if (
                len(self._poly_points) >= 3
                and self._near_first_vertex(event.position())
            ):
                self._finish_polygon()
                event.accept()
                return
            img = self._snap_point(self._clamp_to_image(self._w2i(event.position())))
            self._poly_points.append(img)
            self._poly_hover = img
            self.update()
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._tool == self.TOOL_BRUSH:
            if self._pixmap is None:
                event.accept()
                return
            self._brush_points = [self._clamp_to_image(self._w2i(event.position()))]
            self._last_brush_pos = event.position()
            self._brushing = True
            self.update()
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._tool == self.TOOL_SAM:
            if self._pixmap is None:
                event.accept()
                return
            self._pressed = True
            self._press_pos = event.position()
            self._sam_drag_start = event.position()
            self._sam_drag_rect = None
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._tool == self.TOOL_SELECT:
            if event.modifiers() & Qt.KeyboardModifier.AltModifier:
                if self._delete_vertex_at(event.position()):
                    event.accept()
                    return
            label_ov = self._label_overlay_at(event.position())
            if label_ov is not None and self._editable(label_ov):
                self._selected = label_ov
                self._open_label_editor(label_ov)
                event.accept()
                return
            if self._pixmap is not None and self._begin_edit(event.position()):
                event.accept()
                return
        if event.button() == Qt.MouseButton.LeftButton and self._tool == self.TOOL_QUAD:
            label_ov = self._label_overlay_at(event.position())
            if label_ov is not None and self._editable(label_ov):
                self._selected = label_ov
                self._open_label_editor(label_ov)
                event.accept()
                return
            img = self._w2i(event.position())
            self._quad_points.append(img)
            self.update()
            if len(self._quad_points) >= 4:
                raw_pts = self._quad_points[:4]
                self._quad_points = []
                rect_pts = min_area_rect_points(raw_pts)
                src_pts = rect_pts or raw_pts
                pts = [
                    [round(max(0.0, float(p[0])), 1), round(max(0.0, float(p[1])), 1)]
                    for p in src_pts
                ]
                self.sig_new_quad.emit(self._label_provider() or "", pts)
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._tool == self.TOOL_OBB:
            if self._pixmap is None:
                event.accept()
                return
            img = self._snap_point(self._clamp_to_image(self._w2i(event.position())))
            self._quad_points.append(img)
            self.update()
            if len(self._quad_points) >= 4:
                raw_pts = self._quad_points[:4]
                self._quad_points = []
                rect_pts = min_area_rect_points(raw_pts)
                src_pts = rect_pts or raw_pts
                pts = [
                    [round(max(0.0, float(p[0])), 1), round(max(0.0, float(p[1])), 1)]
                    for p in src_pts
                ]
                self.sig_new_obb.emit(self._label_provider() or "", pts)
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._tool == self.TOOL_KEYPOINT:
            if self._pixmap is None:
                event.accept()
                return
            img = self._snap_point(self._clamp_to_image(self._w2i(event.position())))
            self._kp_points.append(img)
            self.update()
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._tool == self.TOOL_CLS:
            if self._pixmap is None:
                event.accept()
                return
            self.sig_new_cls.emit(self._label_provider() or "")
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._pressed = True
            self._press_pos = event.position()
            self._draw_rect = None
            self._draw_start = None
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._panning:
            delta = event.position() - self._last_pos
            self._last_pos = event.position()
            self._offset += delta
            self._auto_fit = False
            self.update()
            event.accept()
            return
        if self._editing_overlay is not None:
            self._update_edit(event.position())
            event.accept()
            return
        if self._brushing and self._tool == self.TOOL_BRUSH:
            pos = event.position()
            if (pos - self._last_brush_pos).manhattanLength() >= 2.0:
                self._last_brush_pos = pos
                self._brush_points.append(self._clamp_to_image(self._w2i(pos)))
                self.update()
            event.accept()
            return
        if self._tool == self.TOOL_SAM and self._pressed and self._sam_drag_start is not None:
            if (event.position() - self._sam_drag_start).manhattanLength() >= 6:
                self._sam_drag_rect = QRectF(
                    self._w2i(self._sam_drag_start), self._w2i(event.position())
                ).normalized()
                self.update()
            event.accept()
            return
        if self._tool == self.TOOL_POLYGON and self._poly_points:
            self._poly_hover = self._snap_point(
                self._clamp_to_image(self._w2i(event.position()))
            )
            self.update()
            event.accept()
            return
        if self._pressed and self._tool == self.TOOL_RECT:
            if self._draw_start is None:
                if (event.position() - self._press_pos).manhattanLength() >= 6:
                    self._draw_start = self._w2i(self._press_pos)
            if self._draw_start is not None:
                cur = self._w2i(event.position())
                self._draw_rect = QRectF(self._draw_start, cur).normalized()
                self.update()
            event.accept()
            return
        if self._pixmap is not None:
            self._update_hover_cursor(event.position())
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.MiddleButton:
            self._panning = False
            self._update_cursor()
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._editing_overlay is not None:
            result = self._finish_edit()
            event.accept()
            if result is not None:
                ann, coords = result
                self.sig_update_annotation.emit(ann, coords)
            return
        if event.button() == Qt.MouseButton.LeftButton and self._tool == self.TOOL_SAM:
            if self._pressed:
                self._pressed = False
                img = self._image_rect()
                drag_rect = self._sam_drag_rect
                start_pos = self._sam_drag_start
                self._sam_drag_start = None
                self._sam_drag_rect = None
                if drag_rect is not None and img is not None:
                    box = drag_rect.intersected(img)
                    if box.width() >= 4.0 and box.height() >= 4.0:
                        self._sam_box = box
                        self._sam_points = []
                        self.sig_sam_prompt_changed.emit()
                    self.update()
                    event.accept()
                    return
                if start_pos is not None and img is not None:
                    pt = self._clamp_to_image(self._w2i(event.position()))
                    if img.contains(pt):
                        neg = bool(
                            event.modifiers()
                            & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier)
                        )
                        self._sam_points.append((pt, 0 if neg else 1))
                        self._sam_box = None
                        self.sig_sam_prompt_changed.emit()
                        self.update()
                event.accept()
                return
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._brushing:
            self._brushing = False
            pts = self._brush_points
            self._brush_points = []
            self.update()
            if len(pts) >= 3:
                coords = [[round(p.x(), 1), round(p.y(), 1)] for p in pts]
                self.sig_new_poly.emit(self._label_provider() or "", coords)
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._pressed:
            self._pressed = False
            if self._draw_rect is not None and self._draw_start is not None:
                rect = self._draw_rect
                self._draw_rect = None
                self._draw_start = None
                self._commit_rect(rect)
                event.accept()
                return
            self._draw_start = None
            self._select_overlay(event.position())
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._tool == self.TOOL_KEYPOINT:
            if self._pixmap is not None:
                pt = self._snap_point(
                    self._clamp_to_image(self._w2i(event.position()))
                )
                if not self._kp_points or (pt - self._kp_points[-1]).manhattanLength() > 1e-3:
                    self._kp_points.append(pt)
            self._finish_keypoints()
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._tool == self.TOOL_POLYGON:
            if self._pixmap is not None and self._poly_points:
                pt = self._snap_point(
                    self._clamp_to_image(self._w2i(event.position()))
                )
                if (pt - self._poly_points[-1]).manhattanLength() > 1e-3:
                    self._poly_points.append(pt)
                self._poly_hover = None
            if len(self._poly_points) >= 3:
                self._finish_polygon()
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._tool == self.TOOL_SELECT:
            if self._insert_vertex_at(event.position()):
                event.accept()
                return
        if event.button() == Qt.MouseButton.LeftButton and self._tool in (
            self.TOOL_SELECT, self.TOOL_RECT,
        ):
            ov = self._overlay_at(event.position())
            if ov is not None and not ov.locked:
                self.sig_delete_annotation.emit(ov.annotation)
                event.accept()
                return
        super().mouseDoubleClickEvent(event)

    def wheelEvent(self, event) -> None:
        self._close_label_editor(commit=True)
        if self._pixmap is None:
            event.accept()
            return
        step = event.angleDelta().y()
        if step == 0:
            return
        factor = 1.18 if step > 0 else 1.0 / 1.18
        self._zoom_at(factor, event.position())
        event.accept()

    def keyPressEvent(self, event) -> None:
        if self._readonly:
            event.accept()
            return
        mods = event.modifiers()
        key = event.key()
        if mods & Qt.KeyboardModifier.ControlModifier:
            shift = bool(mods & Qt.KeyboardModifier.ShiftModifier)
            if key == Qt.Key.Key_Z and not shift:
                self.sig_undo.emit()
                event.accept()
                return
            if key == Qt.Key.Key_Y or (key == Qt.Key.Key_Z and shift):
                self.sig_redo.emit()
                event.accept()
                return
            if key in (Qt.Key.Key_D, Qt.Key.Key_R):
                ann = self._copy_source_annotation()
                if ann is not None:
                    self.sig_copy_annotation.emit(ann)
                event.accept()
                return
        if not (mods & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier)):
            hotkeys = {
                Qt.Key.Key_V: self.TOOL_SELECT,
                Qt.Key.Key_R: self.TOOL_RECT,
                Qt.Key.Key_Q: self.TOOL_QUAD,
                Qt.Key.Key_O: self.TOOL_OBB,
                Qt.Key.Key_K: self.TOOL_KEYPOINT,
                Qt.Key.Key_C: self.TOOL_CLS,
                Qt.Key.Key_P: self.TOOL_POLYGON,
                Qt.Key.Key_B: self.TOOL_BRUSH,
                Qt.Key.Key_E: self.TOOL_ERASER,
                Qt.Key.Key_S: self.TOOL_SAM,
            }
            if key in hotkeys:
                self.sig_tool_hotkey.emit(hotkeys[key])
                event.accept()
                return
            if key in (Qt.Key.Key_A, Qt.Key.Key_Left):
                self.sig_prev_sample.emit()
                event.accept()
                return
            if key in (Qt.Key.Key_D, Qt.Key.Key_Right):
                self.sig_next_sample.emit()
                event.accept()
                return
        if (
            event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace)
            and self._selected is not None
            and not self._selected.locked
        ):
            ann = self._selected.annotation
            self._selected = None
            self._reset_edit()
            self.update()
            self.sig_delete_annotation.emit(ann)
            event.accept()
            return
        if event.key() == Qt.Key.Key_Escape:
            self._quad_points = []
            self._kp_points = []
            self._poly_points = []
            self._poly_hover = None
            self._brush_points = []
            self._brushing = False
            self._draw_rect = None
            self._draw_start = None
            self._sam_points = []
            self._sam_box = None
            self._sam_drag_start = None
            self._sam_drag_rect = None
            self.sig_sam_prompt_changed.emit()
            self._reset_edit()
            self.update()
            event.accept()
            return
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if self._tool == self.TOOL_POLYGON and len(self._poly_points) >= 3:
                self._finish_polygon()
            elif self._tool == self.TOOL_KEYPOINT and self._kp_points:
                self._finish_keypoints()
            event.accept()
            return
        if event.key() == Qt.Key.Key_F:
            self.fit_image()
            event.accept()
            return
        super().keyPressEvent(event)

    def _center_image(self) -> None:
        if self._pixmap is None or self.width() < 8 or self.height() < 8:
            return
        pw, ph = self._pixmap.width(), self._pixmap.height()
        self._offset = QPointF(
            (self.width() - pw * self._scale) / 2.0,
            (self.height() - ph * self._scale) / 2.0,
        )
        self.update()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._pixmap is None:
            return
        if self._auto_fit:
            self.fit_image()
        else:
            self._center_image()
        if self._label_editor is not None:
            self._position_label_editor()

    # ------------------------------------------------------------------ #
    # 内部
    # ------------------------------------------------------------------ #
    def _commit_rect(self, rect: QRectF) -> None:
        img = self._image_rect()
        if img is None or rect.width() < 6 or rect.height() < 6:
            return
        rect = rect.intersected(img)
        if rect.width() < 6 or rect.height() < 6:
            return
        self.sig_new_box.emit(self._label_provider() or "", rect)

    def _select_overlay(self, pos: QPointF) -> None:
        self._selected = self._overlay_at(pos)
        self.update()

    # ------------------------------------------------------------------ #
    # 绘制
    # ------------------------------------------------------------------ #
    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), _BG)

        if self._pixmap is None:
            painter.setPen(QColor("#94A3B8"))
            font = QFont("Microsoft YaHei", 11)
            painter.setFont(font)
            painter.drawText(
                self.rect(), Qt.AlignmentFlag.AlignCenter,
                "暂无图像\n在底部样本条中点击一张图片开始标注\n"
                "拖拽画框 · 双击删除 · 滚轮缩放 · 中键平移 · F 适应窗口",
            )
            return

        # 图像
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.save()
        painter.translate(self._offset)
        painter.scale(self._scale, self._scale)
        painter.drawPixmap(0, 0, self._pixmap)
        painter.restore()

        # 叠加层（含进行中矩形）
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        painter.save()
        painter.translate(self._offset)
        painter.scale(self._scale, self._scale)
        for ov in self._overlays:
            if ov is self._editing_overlay and self._edit_preview_rect is not None:
                preview = Overlay(
                    rect=QRectF(self._edit_preview_rect),
                    color=ov.color,
                    label=ov.label,
                    locked=ov.locked,
                    annotation=ov.annotation,
                    points=[QPointF(p) for p in self._edit_preview_points],
                    text=ov.text,
                )
                self._paint_overlay(painter, preview, selected_override=True)
            else:
                self._paint_overlay(painter, ov)
        if self._draw_rect is not None:
            pen = QPen(QColor("#2563EB"), 2.0 / self._scale, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.setBrush(QColor(37, 99, 235, 46))
            painter.drawRect(self._draw_rect)
        if self._quad_points:
            pen = QPen(QColor("#2563EB"), 2.0 / self._scale, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            pts = self._quad_points
            for i in range(len(pts) - 1):
                painter.drawLine(pts[i], pts[i + 1])
            for p in pts:
                painter.setBrush(QColor("#2563EB"))
                r = 4.0 / self._scale
                painter.drawEllipse(p, r, r)
            painter.setBrush(Qt.BrushStyle.NoBrush)
        if self._poly_points:
            pts = self._poly_points
            pen = QPen(QColor("#8B5CF6"), 2.0 / self._scale)
            painter.setPen(pen)
            painter.setBrush(
                QColor(139, 92, 246, 52) if len(pts) >= 3 else Qt.BrushStyle.NoBrush
            )
            if len(pts) >= 3:
                painter.drawPolygon(QPolygonF(pts))
            for i in range(len(pts) - 1):
                painter.drawLine(pts[i], pts[i + 1])
            painter.setBrush(Qt.BrushStyle.NoBrush)
            if self._poly_hover is not None:
                painter.setPen(QPen(
                    QColor("#8B5CF6"), 1.6 / self._scale, Qt.PenStyle.DashLine
                ))
                painter.drawLine(pts[-1], self._poly_hover)
                if len(pts) >= 2:
                    painter.drawLine(self._poly_hover, pts[0])
            for idx, p in enumerate(pts):
                r = (5.0 if idx == 0 and len(pts) >= 3 else 3.5) / self._scale
                painter.setBrush(
                    QColor("#F59E0B") if idx == 0 and len(pts) >= 3 else QColor("#8B5CF6")
                )
                painter.setPen(QPen(QColor("#FFFFFF"), 1.2 / self._scale))
                painter.drawEllipse(p, r, r)
        if self._kp_points:
            painter.setPen(QPen(QColor("#FFFFFF"), 1.2 / self._scale))
            painter.setBrush(QColor("#F59E0B"))
            r = 4.5 / self._scale
            for p in self._kp_points:
                painter.drawEllipse(p, r, r)
        if self._brush_points:
            poly = QPolygonF(self._brush_points)
            pen = QPen(QColor("#2563EB"), 2.0 / self._scale)
            painter.setPen(pen)
            painter.setBrush(QColor(37, 99, 235, 52))
            if len(self._brush_points) >= 3:
                painter.drawPolygon(poly)
            else:
                painter.drawPolyline(poly)
            painter.setBrush(Qt.BrushStyle.NoBrush)
        if self._tool == self.TOOL_SAM:
            if self._sam_drag_rect is not None:
                painter.setPen(QPen(QColor("#2563EB"), 2.0 / self._scale, Qt.PenStyle.DashLine))
                painter.setBrush(QColor(37, 99, 235, 40))
                painter.drawRect(self._sam_drag_rect)
                painter.setBrush(Qt.BrushStyle.NoBrush)
            if self._sam_box is not None:
                painter.setPen(QPen(QColor("#16A34A"), 2.2 / self._scale, Qt.PenStyle.DashLine))
                painter.setBrush(QColor(22, 163, 74, 34))
                painter.drawRect(self._sam_box)
                painter.setBrush(Qt.BrushStyle.NoBrush)
            r = 5.0 / self._scale
            for pt, label in self._sam_points:
                color = QColor("#16A34A") if label else QColor("#DC2626")
                painter.setPen(QPen(QColor("#FFFFFF"), 1.4 / self._scale))
                painter.setBrush(color)
                painter.drawEllipse(pt, r, r)
                painter.setPen(QPen(color, 1.4 / self._scale))
                painter.drawLine(QPointF(pt.x() - r * 1.6, pt.y()), QPointF(pt.x() + r * 1.6, pt.y()))
                if label:
                    painter.drawLine(QPointF(pt.x(), pt.y() - r * 1.6), QPointF(pt.x(), pt.y() + r * 1.6))
            painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.restore()

        # 提示栏（悬浮胶囊）
        hints = {
            self.TOOL_QUAD:
                "四点框：依次点击 4 个点 · 右键/Esc 取消 · 滚轮缩放 · 中键平移",
            self.TOOL_OBB:
                "旋转框：依次点击 4 个点（自动取最小外接旋转矩形）· 右键/Esc 取消",
            self.TOOL_KEYPOINT:
                "关键点：依次点击点位 · 双击/Enter 完成 · 右键/Esc 取消",
            self.TOOL_CLS:
                "分类：点击图像标注当前类别",
            self.TOOL_POLYGON:
                "多边形：依次点击顶点 · 双击/点击起点/Enter 完成 · 右键/Esc 取消",
            self.TOOL_BRUSH:
                "画笔：按住左键拖拽手绘区域 · 松开完成 · 右键/Esc 取消",
            self.TOOL_ERASER:
                "橡皮擦：点击人工标注删除 · 滚轮缩放 · 中键平移",
            self.TOOL_SAM:
                "智能分割（SAM）：左键点选/拖框提示 · Ctrl/Shift+点为负样本 · 右键/Esc 清除 · 右侧点「生成多边形」",
            self.TOOL_SELECT:
                "选择：拖动移动 · 拖控制点/顶点 · 双击边插点 · Alt+点删点 · Ctrl+D 复制 · Del 删除",
        }
        hint = hints.get(
            self._tool,
            "拖拽画框 · 双击/Del 删除 · 滚轮缩放 · 中键平移 · F 适应",
        )
        hint_font = QFont("Microsoft YaHei", 8)
        painter.setFont(hint_font)
        fm = QFontMetrics(hint_font)
        pill_w = min(float(self.width()) - 20.0, float(fm.horizontalAdvance(hint)) + 24.0)
        pill = QRectF(10.0, self.height() - 32.0, pill_w, 24.0)
        painter.setPen(QPen(QColor("#E2E8F0"), 1))
        painter.setBrush(QColor(255, 255, 255, 232))
        painter.drawRoundedRect(pill, 8, 8)
        painter.setPen(QColor("#64748B"))
        painter.drawText(pill.adjusted(12, 0, -8, 0),
                          Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, hint)

    def _i2w_rect(self) -> Optional[QRectF]:
        if self._pixmap is None:
            return None
        tl = self._i2w(QPointF(0, 0))
        br = self._i2w(QPointF(self._pixmap.width(), self._pixmap.height()))
        return QRectF(tl, br).normalized()

    def _paint_empty_state(self, painter: QPainter) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = min(480.0, max(220.0, float(self.width()) - 40.0))
        h = 196.0
        card = QRectF((self.width() - w) / 2.0, (self.height() - h) / 2.0 - 10.0, w, h)
        painter.setPen(QPen(QColor("#E2E8F0"), 1))
        painter.setBrush(QColor("#FFFFFF"))
        painter.drawRoundedRect(card, 16, 16)

        icon = icon_pixmap("images", color="#94A3B8", size=38)
        if not icon.isNull():
            painter.drawPixmap(int(card.center().x() - 19), int(card.top() + 26), icon)

        title_font = QFont("Microsoft YaHei", 11)
        title_font.setBold(True)
        painter.setFont(title_font)
        painter.setPen(QColor("#334155"))
        painter.drawText(
            QRectF(card.left(), card.top() + 76, card.width(), 24),
            Qt.AlignmentFlag.AlignCenter, "暂无图像",
        )
        desc_font = QFont("Microsoft YaHei", 8)
        painter.setFont(desc_font)
        painter.setPen(QColor("#94A3B8"))
        painter.drawText(
            QRectF(card.left() + 16, card.top() + 104, card.width() - 32, 22),
            Qt.AlignmentFlag.AlignCenter,
            "在底部样本条中点击一张图片开始标注",
        )
        painter.setPen(QColor("#B0BCCB"))
        painter.drawText(
            QRectF(card.left() + 16, card.top() + 132, card.width() - 32, 40),
            int(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop),
            "拖拽画框 · 双击删除 · 滚轮缩放\n中键平移 · F 适应窗口",
        )

    def _paint_overlay(self, painter: QPainter, ov: Overlay,
                       selected_override: Optional[bool] = None) -> None:
        selected = (ov is self._selected) if selected_override is None else selected_override
        color = ov.color
        if selected:
            pen = QPen(QColor("#1D4ED8"), 2.8 / self._scale)
        else:
            pen = QPen(color, 2.0 / self._scale)
        ann_type = getattr(ov.annotation, "type", "")
        if ann_type == "keypoint":
            painter.setPen(QPen(color, 2.0 / self._scale, Qt.PenStyle.DashLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(ov.rect)
            painter.setPen(QPen(QColor("#FFFFFF"), 1.2 / self._scale))
            painter.setBrush(color)
            r = 4.0 / self._scale
            for pt in ov.points:
                painter.drawEllipse(pt, r, r)
        elif ann_type == "cls":
            painter.setPen(pen)
            painter.setBrush(QColor(color.red(), color.green(), color.blue(), 46))
            painter.drawRoundedRect(ov.rect, 4.0 / self._scale, 4.0 / self._scale)
        else:
            painter.setPen(pen)
            painter.setBrush(QColor(color.red(), color.green(), color.blue(), 34))
            if ov.points:
                painter.drawPolygon(ov.points)
            else:
                painter.drawRect(ov.rect)

        # 选中可编辑标注时绘制控制点
        if selected and self._editable(ov) and self._tool == self.TOOL_SELECT:
            painter.setPen(QPen(QColor("#2563EB"), 1.4 / self._scale))
            painter.setBrush(QColor("#FFFFFF"))
            if ov.points:
                r = 4.5 / self._scale
                for pt in ov.points:
                    painter.drawEllipse(pt, r, r)
            else:
                half = 4.0 / self._scale
                for pt in self._rect_handles(ov.rect):
                    painter.drawRect(QRectF(pt.x() - half, pt.y() - half, half * 2, half * 2))

        # 标签角标
        font = QFont("Microsoft YaHei", 11)
        painter.setFont(font)
        text = ov.label or "?"
        if ov.text:
            text = f"{text}: {ov.text}"
        label_rect = self._overlay_label_rect(ov)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        painter.drawRoundedRect(label_rect, 5.0 / self._scale, 5.0 / self._scale)
        painter.setPen(QColor("#FFFFFF"))
        painter.drawText(label_rect, Qt.AlignmentFlag.AlignCenter, text)

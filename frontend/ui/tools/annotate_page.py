"""矩形框人工标注页（rect_label），基于工作台基类。

在本页对一个样本：
    - 拖拽绘制人工框（蓝色，producer=manual）
    - 叠加显示 AI 预标注框（红色，可开关，不能在此删除）
    - 双击 / Del 删除人工框
    - 上/下一张切换样本

布局沿用参考工作台：最左竖排工具条、中央画布、右侧「图片信息」
面板（标签管理）、底部横向样本条。
"""
from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from frontend.schema import PRODUCER_MANUAL, Sample
from frontend.ui.common.fa_icons import fa_icon, icon_pixmap
from frontend.ui.tools.image_canvas import ImageCanvas
from frontend.ui.tools.view_common import build_overlays, label_color, sample_summary
from frontend.ui.tools.workbench import AnnotationWorkbench, ToggleListWidget

_BTN = """
QPushButton { background: #FFFFFF; border: 1px solid #D5DDE9; border-radius: 8px;
  padding: 5px 12px; font-size: 12px; color: #334155; }
QPushButton:hover { background: #F8FAFC; border-color: #C3CEDF; color: #0F172A; }
QPushButton:pressed { background: #F1F5F9; }
QPushButton:disabled { color: #B6C2D2; background: #F8FAFC; border-color: #E9EEF5; }
"""

_LIST_STYLE = """
QListWidget { border: 1px solid #E6EAF2; border-radius: 10px;
  background: #FFFFFF; outline: none; padding: 3px; }
QListWidget::item { padding: 6px 8px; font-size: 12px; color: #334155;
  border-radius: 7px; margin: 1px 0; }
QListWidget::item:hover { background: #F8FAFC; }
QListWidget::item:selected { background: #EFF6FF; color: #1D4ED8; }
"""


class AnnotatePage(AnnotationWorkbench):
    """人工矩形框标注页。"""

    enabled_tool_ids = frozenset({
        "select", "rect", "obb", "keypoint", "cls", "polygon", "brush", "eraser",
    })
    default_active_tool = "rect"

    def __init__(self, ws, parent=None) -> None:
        super().__init__(ws, parent)
        self._tool_name = "矩形框标注"
        self._node_id = ""
        self._tool_id = "rect_label"
        self._labels_synced = 0
        self._selected_label: Optional[str] = None
        # 先建面板页（含 label_combo），供 _build_content 填充类别建议使用
        self.populate_param_panel(self.param_body)
        self._build_content()
        self.refresh()

    def set_node(self, node_id: str, tool_id: str, meta: dict, params: dict) -> None:
        self._node_id = node_id
        self._tool_id = tool_id
        self._tool_name = meta.get("name", self._tool_name)
        self.title.setText(self._tool_name)
        label = str(params.get("label") or "").strip()
        if label:
            if self.label_combo.findText(label) < 0:
                self.label_combo.addItem(label)
            self.label_combo.setCurrentText(label)

    # ------------------------------------------------------------------ #
    # 中央内容（工具条 + 画布）
    # ------------------------------------------------------------------ #
    def _build_content(self) -> None:
        lay = self.content_lay

        self.title = QLabel("矩形框标注")
        self.title.setStyleSheet(
            "font-size: 14px; font-weight: 700; color: #0F172A;"
        )
        self.title.setToolTip("人工标注：拖拽画蓝框；AI 预标注为红框叠加参考")

        bar = QHBoxLayout()
        bar.setSpacing(8)
        bar.addWidget(self.title)
        bar.addStretch()

        self.btn_prev = QPushButton("上一张")
        self.btn_next = QPushButton("下一张")
        self.btn_prev.setIcon(fa_icon("chevron-left", size=15))
        self.btn_next.setIcon(fa_icon("chevron-right", size=15))
        for b in (self.btn_prev, self.btn_next):
            b.setStyleSheet(_BTN)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            bar.addWidget(b)

        self.show_auto = QCheckBox("显示 AI 预标注")
        self.show_auto.setChecked(True)
        self.show_auto.setStyleSheet("font-size: 12px; color: #475569; padding: 2px;")
        bar.addWidget(self.show_auto)
        lay.addLayout(bar)

        # 画布
        self.canvas = ImageCanvas()
        self.set_canvas(self.canvas)
        lay.addWidget(self.canvas, 1)

        # 接线
        self.canvas.set_label_provider(self._current_label)
        self.canvas.sig_new_box.connect(self._on_new_box)
        self.canvas.sig_new_poly.connect(self._on_new_poly)
        self.canvas.sig_new_obb.connect(self._on_new_obb)
        self.canvas.sig_new_keypoint.connect(self._on_new_keypoint)
        self.canvas.sig_new_cls.connect(self._on_new_cls)
        self.canvas.sig_delete_annotation.connect(self._on_delete)
        self.btn_prev.clicked.connect(lambda: self._step(-1))
        self.btn_next.clicked.connect(lambda: self._step(1))
        self.show_auto.toggled.connect(self.refresh)

        self._fill_label_suggestions()

    # ------------------------------------------------------------------ #
    # 右侧「图片信息」面板：标签管理（共享 Tab，见 workbench）+ 标注页
    # ------------------------------------------------------------------ #
    def populate_param_panel(self, tabs) -> None:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(12, 10, 12, 12)
        lay.setSpacing(8)

        # 样本信息
        self.sample_info = QLabel("尚无样本")
        self.sample_info.setWordWrap(True)
        self.sample_info.setStyleSheet(
            "font-size: 12px; color: #475569; background: #F8FAFC;"
            " border: 1px solid #E6EAF2; border-radius: 10px; padding: 9px;"
        )
        lay.addWidget(self.sample_info)

        # 标注子头
        sub = QHBoxLayout()
        sub.setSpacing(6)
        sub_icon = QLabel()
        sub_icon.setPixmap(icon_pixmap("tags", color="#64748B", size=14))
        sub.addWidget(sub_icon)
        sub_title = QLabel("标注")
        sub_title.setStyleSheet("font-size: 12px; font-weight: 700; color: #334155;")
        sub.addWidget(sub_title)
        sub.addStretch()
        lay.addLayout(sub)

        # 当前激活类别（新框默认标签）
        lb_row = QHBoxLayout()
        lb_row.setSpacing(6)
        lb_row.addWidget(QLabel("类别："))
        self.label_combo = QComboBox()
        self.label_combo.setEditable(True)
        self.label_combo.setMinimumWidth(120)
        self.label_combo.setToolTip("所选类别作为新绘制框的默认标签")
        lb_row.addWidget(self.label_combo, 1)
        lay.addLayout(lb_row)

        self.label_list = ToggleListWidget()
        self.label_list.setStyleSheet(_LIST_STYLE)
        self.label_list.setToolTip(
            "当前样本各类别的框数量（点击设为激活类别）；"
            "再次点击已选类别取消，「选择」模式下只显示选中类别的标注"
        )
        self.label_list.itemClicked.connect(self._on_label_row)
        self.label_list.itemSelectionChanged.connect(
            self._on_label_selection_changed
        )
        lay.addWidget(self.label_list, 1)

        tabs.addTab(page, "标注")

    def _on_label_row(self, item: QListWidgetItem) -> None:
        """点击类别行 → 设为当前激活类别。"""
        text = item.data(Qt.ItemDataRole.UserRole)
        if text:
            self.label_combo.setCurrentText(text)

    def _on_label_selection_changed(self) -> None:
        item = self.label_list.currentItem()
        if item is not None and item.isSelected():
            self._selected_label = item.data(Qt.ItemDataRole.UserRole)
        else:
            self._selected_label = None
        self._update_overlays()

    def on_tool_changed(self, tool_id: str) -> None:
        self._update_overlays()

    def _overlay_label_filter(self) -> Optional[str]:
        if self.active_tool == "select":
            return self._selected_label
        return None

    def _update_overlays(self) -> None:
        sample = self._current()
        if sample is None:
            return
        self.canvas.set_overlays(build_overlays(
            sample,
            show_manual=True,
            show_auto=self.show_auto.isChecked(),
            only_label=self._overlay_label_filter(),
        ))

    # ------------------------------------------------------------------ #
    # 数据访问
    # ------------------------------------------------------------------ #
    def _current(self) -> Optional[Sample]:
        return self.session.current()

    def _fill_label_suggestions(self) -> None:
        """用会话收集到的类别填充下拉建议（保留当前选择）。"""
        current = self.label_combo.currentText() if self.label_combo.count() else ""
        self.label_combo.clear()
        self.session.collect_labels()
        for lb in self.session.labels:
            self.label_combo.addItem(lb)
        if current:
            self.label_combo.setCurrentText(current)
        elif self.session.labels:
            self.label_combo.setCurrentText(self.session.labels[0])

    def _current_label(self) -> str:
        text = self.label_combo.currentText().strip()
        return text or "object"

    def _sync_label_combo(self) -> None:
        """类别集合变化时才刷新下拉（避免打断输入、避免每次切图扫描全量样本）。"""
        if len(self.session.labels) == self._labels_synced:
            return
        self._labels_synced = len(self.session.labels)
        self._fill_label_suggestions()

    def _populate_label_list(self) -> None:
        """按当前样本重建右侧类别列表（色块 + 类名 + 数量），保留选中态。"""
        sample = self._current()
        self.label_list.blockSignals(True)
        try:
            self.label_list.clear()
            if sample is None:
                self._selected_label = None
                return
            counts: dict = {}
            for ann in sample.annotations:
                counts[ann.label] = counts.get(ann.label, 0) + 1
            selected_row = -1
            for lb in self.session.labels:
                if lb not in counts:
                    continue
                cnt = counts[lb]
                item = QListWidgetItem(f"{lb}　·　{cnt}")
                color = label_color(lb)
                item.setForeground(color)
                item.setData(Qt.ItemDataRole.UserRole, lb)
                self.label_list.addItem(item)
                if lb == self._selected_label:
                    selected_row = self.label_list.count() - 1
            if selected_row >= 0:
                self.label_list.setCurrentRow(selected_row)
                item = self.label_list.item(selected_row)
                if item is not None:
                    item.setSelected(True)
            elif self._selected_label not in counts:
                self._selected_label = None
        finally:
            self.label_list.blockSignals(False)

    # ------------------------------------------------------------------ #
    # 标注操作
    # ------------------------------------------------------------------ #
    def _on_new_box(self, label: str, rect) -> None:
        sample = self._current()
        if sample is None:
            return
        x1, y1 = rect.x(), rect.y()
        x2, y2 = x1 + rect.width(), y1 + rect.height()
        self.session.add_manual(
            sample, label=label, rect=(round(x1), round(y1), round(x2), round(y2))
        )
        self.session.observe_labels([label])
        self.ws.update_active_node_params({"label": label})
        self.ws.refresh_all()

    def _on_new_poly(self, label: str, pts: list) -> None:
        sample = self._current()
        if sample is None or len(pts) < 3:
            return
        self.session.add_manual_annotation(
            sample, label=label, coords=pts, ann_type="poly"
        )
        self.session.observe_labels([label])
        self.ws.update_active_node_params({"label": label})
        self.ws.refresh_all()

    def _on_new_obb(self, label: str, pts: list) -> None:
        sample = self._current()
        if sample is None or len(pts) < 3:
            return
        self.session.add_manual_annotation(
            sample, label=label, coords=pts, ann_type="obb"
        )
        self.session.observe_labels([label])
        self.ws.update_active_node_params({"label": label})
        self.ws.refresh_all()

    def _on_new_keypoint(self, label: str, pts: list) -> None:
        sample = self._current()
        if sample is None or not pts:
            return
        self.session.add_manual_annotation(
            sample, label=label, coords=pts, ann_type="keypoint"
        )
        self.session.observe_labels([label])
        self.ws.update_active_node_params({"label": label})
        self.ws.refresh_all()

    def _on_new_cls(self, label: str) -> None:
        sample = self._current()
        if sample is None:
            return
        for ann in list(sample.annotations):
            if ann.producer == PRODUCER_MANUAL and ann.type == "cls":
                self.session.delete_annotation(sample, ann)
        self.session.add_manual_annotation(
            sample, label=label, coords=[], ann_type="cls"
        )
        self.session.observe_labels([label])
        self.ws.update_active_node_params({"label": label})
        self.ws.refresh_all()
        self.ws.message(f"已标注图像分类：{label}", 2000)

    def _on_delete(self, annotation) -> None:
        sample = self._current()
        if sample is None or annotation is None:
            return
        if annotation.producer != PRODUCER_MANUAL:
            return
        self.session.delete_annotation(sample, annotation)
        self.ws.refresh_all()

    # ------------------------------------------------------------------ #
    # 导航与刷新
    # ------------------------------------------------------------------ #
    def _step(self, delta: int) -> None:
        if self.session.step(delta):
            self.ws.set_current_sample_index(self.session.current_index)

    def set_tool_info(self, name: str) -> None:
        self._tool_name = name
        self.title.setText(f"{name}")
        self.title.setToolTip("人工标注：拖拽画蓝框；AI 预标注为红框叠加参考")

    def refresh(self) -> None:
        super().refresh()  # 底部样本条
        sample = self._current()
        if sample is None:
            self.canvas.set_image_path("")
            self.sample_info.setText("尚无样本\n请先加载图片文件夹并选择一个样本")
            self._populate_label_list()
            return
        ok = self.canvas.set_image_path(sample.path)
        if not ok:
            self.sample_info.setText(f"无法加载图像：{sample.path}")
            return
        self._sync_label_combo()
        self._populate_label_list()
        self._update_overlays()
        self.sample_info.setText(
            f"{sample.name}（{sample.width}×{sample.height}）\n{sample_summary(sample)}"
        )
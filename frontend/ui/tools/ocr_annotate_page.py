"""OCR 文本标注页（ocr_label）—— 四点框 + 文本录入，用于 PaddleOCR 标注。"""
from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from frontend.schema import PRODUCER_MANUAL, Sample
from frontend.ui.tools.image_canvas import ImageCanvas
from frontend.ui.tools.view_common import build_overlays, label_color, sample_summary
from frontend.ui.tools.workbench import AnnotationWorkbench

_BTN = """
QPushButton { background: #FFFFFF; border: 1px solid #CBD5E1; border-radius: 6px;
  padding: 3px 10px; font-size: 12px; color: #334155; }
QPushButton:hover { background: #F1F5F9; }
QPushButton:disabled { color: #CBD5E1; }
"""
_PRIMARY = """
QPushButton { background: #14B8A6; color: #FFFFFF; border: none; border-radius: 6px;
  padding: 4px 12px; font-size: 12px; font-weight: 600; }
QPushButton:hover { background: #0D9488; }
QPushButton:disabled { background: #CBD5E1; }
"""


class OcrAnnotatePage(AnnotationWorkbench):
    """OCR 四点框文本标注页。"""

    default_active_tool = "quad"

    def __init__(self, ws, parent=None) -> None:
        super().__init__(ws, parent)
        self._node_id = ""
        self._tool_id = "ocr_label"
        self._loading_node = False
        self._build_content()
        self.populate_param_panel(self.param_body)
        self.refresh()

    def tool_specs(self):
        specs = super().tool_specs()
        for s in specs:
            if s["id"] == "quad":
                s["enabled"] = True
            elif s["id"] == "rect":
                s["enabled"] = False
            elif s["id"] == "eraser":
                s["enabled"] = True
            else:
                s["enabled"] = s["id"] == "select"
        return specs

    def _build_content(self) -> None:
        lay = self.content_lay
        self.title = QLabel("OCR文本标注")
        self.title.setStyleSheet("font-size: 13px; font-weight: 700; color: #1E293B;")

        bar = QHBoxLayout()
        bar.setSpacing(8)
        bar.addWidget(self.title)
        bar.addStretch()
        self.btn_prev = QPushButton("◀ 上一张")
        self.btn_next = QPushButton("下一张 ▶")
        for b in (self.btn_prev, self.btn_next):
            b.setStyleSheet(_BTN)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            bar.addWidget(b)
        self.show_auto = QCheckBox("显示 AI 预标注")
        self.show_auto.setChecked(True)
        self.show_auto.setStyleSheet("font-size: 12px; color: #475569;")
        bar.addWidget(self.show_auto)
        lay.addLayout(bar)

        self.canvas = ImageCanvas()
        self.set_canvas(self.canvas)
        lay.addWidget(self.canvas, 1)

        self.canvas.set_label_provider(self._current_label)
        self.canvas.sig_new_quad.connect(self._on_new_quad)
        self.canvas.sig_delete_annotation.connect(self._on_delete)
        self.btn_prev.clicked.connect(lambda: self._step(-1))
        self.btn_next.clicked.connect(lambda: self._step(1))
        self.show_auto.toggled.connect(self.refresh)

    def populate_param_panel(self, tabs) -> None:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(12, 10, 12, 12)
        lay.setSpacing(8)

        self.sample_info = QLabel("尚无样本")
        self.sample_info.setWordWrap(True)
        self.sample_info.setStyleSheet(
            "font-size: 12px; color: #475569; background: #F8FAFC;"
            " border: 1px solid #E2E8F0; border-radius: 6px; padding: 6px;"
        )
        lay.addWidget(self.sample_info)

        lb_row = QHBoxLayout()
        lb_row.setSpacing(6)
        lb_row.addWidget(QLabel("标签："))
        self.label_combo = QComboBox()
        self.label_combo.setEditable(True)
        self.label_combo.setStyleSheet(
            "QComboBox { border: 1px solid #CBD5E1; border-radius: 6px;"
            " padding: 3px 8px; font-size: 12px; background: #FFFFFF; }"
        )
        lb_row.addWidget(self.label_combo, 1)
        lay.addLayout(lb_row)

        txt_row = QHBoxLayout()
        txt_row.setSpacing(6)
        txt_row.addWidget(QLabel("文本："))
        self.text_edit = QLineEdit()
        self.text_edit.setPlaceholderText("输入识别文本内容")
        self.text_edit.setStyleSheet(
            "QLineEdit { border: 1px solid #CBD5E1; border-radius: 6px;"
            " padding: 3px 8px; font-size: 12px; background: #FFFFFF; }"
        )
        txt_row.addWidget(self.text_edit, 1)
        lay.addLayout(txt_row)

        hint = QLabel(
            "操作：选择顶部工具行「四」四点框，依次点击 4 个点圈出文本区域，"
            "框选完成后自动保存当前文本；「擦」可点击删除人工框。"
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("font-size: 11px; color: #94A3B8;")
        lay.addWidget(hint)

        self.ocr_list = QListWidget()
        self.ocr_list.setStyleSheet(
            "QListWidget { border: 1px solid #E2E8F0; border-radius: 6px;"
            " background: #FFFFFF; outline: none; }"
            "QListWidget::item { padding: 4px 6px; font-size: 12px; color: #1E293B;"
            " border-bottom: 1px solid #F1F5F9; }"
        )
        lay.addWidget(self.ocr_list, 1)

        self.btn_delete_sel = QPushButton("删除选中标注")
        self.btn_delete_sel.setStyleSheet(_BTN)
        self.btn_delete_sel.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_delete_sel.clicked.connect(self._delete_selected)
        lay.addWidget(self.btn_delete_sel)

        tabs.addTab(page, "OCR标注")

    # ------------------------------------------------------------------ #
    def set_node(self, node_id: str, tool_id: str, meta: dict, params: dict) -> None:
        self._node_id = node_id
        self._tool_id = tool_id
        if meta.get("name"):
            self.title.setText(meta["name"])
        self._loading_node = True
        try:
            if token := (params.get("label") or ""):
                if self.label_combo.findText(token) < 0:
                    self.label_combo.addItem(token)
                self.label_combo.setCurrentText(token)
            if "text" in params:
                self.text_edit.setText(str(params.get("text") or ""))
        finally:
            self._loading_node = False

    def _current(self) -> Optional[Sample]:
        return self.session.current()

    def _current_label(self) -> str:
        text = self.label_combo.currentText().strip()
        return text or "text"

    def _sync_label_combo(self) -> None:
        self.session.collect_labels()
        current = self.label_combo.currentText()
        self.label_combo.blockSignals(True)
        self.label_combo.clear()
        for lb in self.session.labels:
            self.label_combo.addItem(lb)
        if not self.label_combo.count():
            self.label_combo.addItem("text")
        self.label_combo.setCurrentText(current or self.session.labels[0] if self.session.labels else "text")
        self.label_combo.blockSignals(False)

    # ------------------------------------------------------------------ #
    def _on_new_quad(self, label: str, pts: list) -> None:
        sample = self._current()
        if sample is None or len(pts) < 4:
            return
        text = self.text_edit.text().strip()
        self.session.add_manual_annotation(
            sample, label=label or "text", coords=pts,
            ann_type="ocr_quad", text=text,
        )
        self.session.observe_labels([label or "text"])
        self.refresh()
        self.ws.refresh_all()

    def _on_delete(self, annotation) -> None:
        sample = self._current()
        if sample is None or annotation is None:
            return
        if annotation.producer != PRODUCER_MANUAL:
            return
        self.session.delete_annotation(sample, annotation)
        self.refresh()
        self.ws.refresh_all()

    def _delete_selected(self) -> None:
        item = self.ocr_list.currentItem()
        if item is None:
            self.ws.message("请先在列表中选择要删除的标注", 2000)
            return
        ann = item.data(Qt.ItemDataRole.UserRole)
        if ann is not None:
            self._on_delete(ann)

    def _populate_ocr_list(self) -> None:
        sample = self._current()
        self.ocr_list.clear()
        if sample is None:
            return
        for ann in sample.annotations:
            if ann.type not in ("ocr_quad", "poly"):
                continue
            prefix = "AI" if ann.is_auto else "人工"
            text = ann.text or "（无文本）"
            item = QListWidgetItem(f"● [{prefix}] {ann.label}：{text}")
            item.setForeground(label_color(ann.label))
            item.setData(Qt.ItemDataRole.UserRole, ann)
            self.ocr_list.addItem(item)

    def _step(self, delta: int) -> None:
        if self.session.step(delta):
            self.ws.set_current_sample_index(self.session.current_index)

    def refresh(self) -> None:
        super().refresh()
        self._sync_label_combo()
        sample = self._current()
        if sample is None:
            self.canvas.set_image_path("")
            self.sample_info.setText("尚无样本\n请先加载图片文件夹并选择一个样本")
            self._populate_ocr_list()
            return
        ok = self.canvas.set_image_path(sample.path)
        if not ok:
            self.sample_info.setText(f"无法加载图像：{sample.path}")
            return
        self.canvas.set_overlays(
            build_overlays(sample, show_manual=True, show_auto=self.show_auto.isChecked())
        )
        self._populate_ocr_list()
        self.sample_info.setText(
            f"{sample.name}（{sample.width}×{sample.height}）\n{sample_summary(sample)}"
        )

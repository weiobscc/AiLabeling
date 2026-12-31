"""OCR 文本标注页（ocr_label）—— 四点框 + 文本录入，用于 PaddleOCR 标注。"""
from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QCheckBox,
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
_PRIMARY = """
QPushButton { background: #2563EB; color: #FFFFFF; border: none; border-radius: 8px;
  padding: 5px 14px; font-size: 12px; font-weight: 600; }
QPushButton:hover { background: #1D4ED8; }
QPushButton:pressed { background: #1E40AF; }
QPushButton:disabled { background: #BFDBFE; color: #FFFFFF; }
"""
_DANGER = """
QPushButton { background: #FFFFFF; color: #B91C1C; border: 1px solid #FECACA;
  border-radius: 8px; padding: 5px 12px; font-size: 12px; }
QPushButton:hover { background: #FEF2F2; border-color: #FCA5A5; }
"""


class OcrAnnotatePage(AnnotationWorkbench):
    """OCR 四点框文本标注页（文本即标注内容，不维护类别标签）。"""

    enabled_tool_ids = frozenset({"select", "quad", "eraser"})
    default_active_tool = "quad"
    show_label_tab = False

    def __init__(self, ws, parent=None) -> None:
        super().__init__(ws, parent)
        self._node_id = ""
        self._tool_id = "ocr_label"
        self._loading_node = False
        self._selected_text = None
        self._preview_cache: dict = {}
        self._preview_affine = None
        self._preview_active = False
        self._build_content()
        self.populate_param_panel(self.param_body)
        self.refresh()

    def _build_content(self) -> None:
        lay = self.content_lay
        self.title = QLabel("OCR文本标注")
        self.title.setStyleSheet("font-size: 14px; font-weight: 700; color: #0F172A;")

        bar = QHBoxLayout()
        bar.setSpacing(8)
        bar.addWidget(self.title)
        self.branch_label = QLabel("分支：默认分支")
        self.branch_label.setStyleSheet(
            "font-size: 11px; color: #1D4ED8; background: #EFF6FF;"
            " border: 1px solid #BFDBFE; border-radius: 8px; padding: 2px 8px;"
        )
        self.branch_label.setToolTip("OCR 标注按分支隔离：当前只显示并保存该分支的标注集")
        bar.addWidget(self.branch_label)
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
        self.show_auto.setStyleSheet("font-size: 12px; color: #475569;")
        bar.addWidget(self.show_auto)
        self.preview_pre = QCheckBox("预处理图预览")
        self.preview_pre.setStyleSheet("font-size: 12px; color: #475569;")
        self.preview_pre.setToolTip(
            "按当前分支预处理链生成派生图并叠加映射后的 OCR 框（只读预览，"
            "标注坐标真值仍为原图坐标）"
        )
        bar.addWidget(self.preview_pre)
        lay.addLayout(bar)

        self.canvas = ImageCanvas()
        self.set_canvas(self.canvas)
        lay.addWidget(self.canvas, 1)

        self.canvas.set_label_provider(self._current_label)
        self.canvas.sig_new_quad.connect(self._on_new_quad)
        self.canvas.sig_delete_annotation.connect(self._on_delete)
        self.canvas.sig_update_annotation_text.connect(self._on_update_text)
        self.btn_prev.clicked.connect(lambda: self._step(-1))
        self.btn_next.clicked.connect(lambda: self._step(1))
        self.show_auto.toggled.connect(self.refresh)
        self.preview_pre.toggled.connect(self._on_preview_toggled)

    def populate_param_panel(self, tabs) -> None:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(12, 10, 12, 12)
        lay.setSpacing(8)

        self.sample_info = QLabel("尚无样本")
        self.sample_info.setWordWrap(True)
        self.sample_info.setStyleSheet(
            "font-size: 12px; color: #475569; background: #F8FAFC;"
            " border: 1px solid #E6EAF2; border-radius: 10px; padding: 9px;"
        )
        lay.addWidget(self.sample_info)

        tip_row = QHBoxLayout()
        tip_row.setSpacing(6)
        tip_icon = QLabel()
        tip_icon.setPixmap(icon_pixmap("info", color="#3B82F6", size=14))
        tip_icon.setAlignment(Qt.AlignmentFlag.AlignTop)
        tip_row.addWidget(tip_icon)
        hint = QLabel(
            "四点框依次点击 4 个点圈出文本区域，在框标签上输入文本，Enter"
            " / 失焦提交；右侧列表选中文本可作为新框默认文本，「选择」模式下"
            "只显示选中文本的标注。"
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("font-size: 11px; color: #475569;")
        tip_row.addWidget(hint, 1)
        tip_box = QWidget()
        tip_box.setObjectName("ocrTip")
        tip_box.setLayout(tip_row)
        tip_box.setStyleSheet(
            "QWidget#ocrTip { background: #EFF6FF; border: 1px solid #BFDBFE;"
            " border-radius: 10px; }"
        )
        tip_row.setContentsMargins(8, 8, 8, 8)
        lay.addWidget(tip_box)

        self.ocr_list = ToggleListWidget()
        self.ocr_list.setStyleSheet(
            "QListWidget { border: 1px solid #E6EAF2; border-radius: 10px;"
            " background: #FFFFFF; outline: none; padding: 3px; }"
            "QListWidget::item { padding: 6px 8px; font-size: 12px; color: #334155;"
            " border-radius: 7px; margin: 1px 0; }"
            "QListWidget::item:hover { background: #F8FAFC; }"
            "QListWidget::item:selected { background: #EFF6FF; color: #1D4ED8; }"
        )
        self.ocr_list.itemSelectionChanged.connect(self._on_ocr_selection_changed)
        lay.addWidget(self.ocr_list, 1)

        self.btn_delete_sel = QPushButton("删除选中标注")
        self.btn_delete_sel.setIcon(fa_icon("trash", normal="#DC2626", active="#B91C1C", size=14))
        self.btn_delete_sel.setStyleSheet(_DANGER)
        self.btn_delete_sel.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_delete_sel.clicked.connect(self._delete_selected)
        lay.addWidget(self.btn_delete_sel)

        adopt_row = QHBoxLayout()
        adopt_row.setSpacing(6)
        self.btn_adopt = QPushButton("采纳本张 AI")
        self.btn_adopt_all = QPushButton("采纳全部 AI")
        for b in (self.btn_adopt, self.btn_adopt_all):
            b.setStyleSheet(_BTN)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            adopt_row.addWidget(b)
        self.btn_adopt.setToolTip("把当前样本的 AI 预标注转为人工标注（也可直接点击修改 AI 文本/框自动转为人工）")
        self.btn_adopt_all.setToolTip("把项目中所有 AI 预标注转为人工标注")
        self.btn_adopt.clicked.connect(self._on_adopt_current)
        self.btn_adopt_all.clicked.connect(self._on_adopt_all)
        lay.addLayout(adopt_row)

        tabs.addTab(page, "OCR标注")

    # ------------------------------------------------------------------ #
    def set_node(self, node_id: str, tool_id: str, meta: dict, params: dict) -> None:
        self._node_id = node_id
        self._tool_id = tool_id
        if meta.get("name"):
            self.title.setText(meta["name"])

    def _current(self) -> Optional[Sample]:
        return self.session.current()

    def _current_label(self) -> str:
        return "text"

    # ------------------------------------------------------------------ #
    def _on_new_quad(self, label: str, pts: list) -> None:
        sample = self._current()
        if sample is None or len(pts) < 4:
            return
        text = self._selected_text or ""
        ann = self.session.add_manual_annotation(
            sample, label="text", coords=pts, ann_type="ocr_quad", text=text,
        )
        self.ws.refresh_all()
        self.canvas.start_label_edit(ann)

    def _on_update_text(self, annotation, text: str) -> None:
        sample = self._current()
        if sample is None:
            return
        was_auto = getattr(annotation, "producer", "") != PRODUCER_MANUAL
        if self.session.update_annotation_text(sample, annotation, text):
            self.ws.refresh_all()
            if was_auto:
                self.ws.message("已微调 AI 文本并转为人工标注", 1800)

    def _on_delete(self, annotation) -> None:
        sample = self._current()
        if sample is None or annotation is None:
            return
        self.session.delete_annotation(sample, annotation)
        self.ws.refresh_all()

    def _on_adopt_current(self) -> None:
        sample = self._current()
        if sample is None:
            self.ws.message("尚无样本", 2000)
            return
        count = self.session.adopt_auto(sample)
        self.ws.refresh_all()
        if count:
            self.ws.message(f"已采纳当前样本 AI 标注 {count} 条为人工标注", 2500)
        else:
            self.ws.message("当前样本没有 AI 预标注", 2000)

    def _on_adopt_all(self) -> None:
        count = self.session.adopt_auto_all()
        self.ws.refresh_all()
        if count:
            self.ws.message(f"已采纳 AI 标注 {count} 条为人工标注", 3000)
        else:
            self.ws.message("没有可采纳的 AI 预标注", 2000)

    def _delete_selected(self) -> None:
        item = self.ocr_list.currentItem()
        if item is None:
            self.ws.message("请先在列表中选择要删除的标注", 2000)
            return
        ann = item.data(Qt.ItemDataRole.UserRole)
        if ann is not None:
            self._on_delete(ann)

    @staticmethod
    def _item_text(item: Optional[QListWidgetItem]) -> str:
        if item is None:
            return ""
        ann = item.data(Qt.ItemDataRole.UserRole)
        return str(getattr(ann, "text", "") or "")

    def _on_ocr_selection_changed(self) -> None:
        item = self.ocr_list.currentItem()
        if item is not None and item.isSelected():
            self._selected_text = self._item_text(item)
        else:
            self._selected_text = None
        self._update_overlays()

    def on_tool_changed(self, tool_id: str) -> None:
        self._update_overlays()

    def _overlay_text_filter(self) -> Optional[str]:
        if self.active_tool == "select":
            return self._selected_text
        return None

    def _update_overlays(self) -> None:
        sample = self._current()
        if sample is None:
            return
        if self._preview_active and self._preview_affine is not None:
            self.canvas.set_overlays(build_overlays(
                sample,
                show_manual=True,
                show_auto=self.show_auto.isChecked(),
                only_text=self._overlay_text_filter(),
                editable_auto=False,
                affine=self._preview_affine,
                editable=False,
            ))
            return
        self.canvas.set_overlays(build_overlays(
            sample,
            show_manual=True,
            show_auto=self.show_auto.isChecked(),
            only_text=self._overlay_text_filter(),
            editable_auto=True,
        ))

    # ------------------------------------------------------------------ #
    # 分支与预处理图预览
    # ------------------------------------------------------------------ #
    def _branch_id(self) -> str:
        return str(getattr(self.session, "active_branch", "default") or "default")

    def _branch_name(self) -> str:
        fn = getattr(self.session, "branch_name", None)
        if callable(fn):
            try:
                return str(fn())
            except Exception:  # noqa: BLE001
                pass
        return "默认分支" if self._branch_id() == "default" else self._branch_id()

    def _preview_info_for(self, sample, force: bool = False) -> Optional[dict]:
        if sample is None or not getattr(sample, "db_id", 0):
            return None
        project_id = getattr(self.session, "project_id", None)
        if not project_id:
            return None
        key = (int(sample.db_id), self._branch_id())
        if not force and key in self._preview_cache:
            return self._preview_cache[key]
        try:
            from frontend.api_client import get_api_client
            report = get_api_client().preprocess_branch(
                project_id, branch_id=self._branch_id(),
                sample_ids=[sample.db_id], use_cache=True,
            )
        except Exception:  # noqa: BLE001
            return None
        if not report or not report.get("ops"):
            return None
        results = report.get("results") or []
        if not results or not results[0].get("derived_path"):
            return None
        self._preview_cache[key] = results[0]
        return results[0]

    def _on_preview_toggled(self, checked: bool) -> None:
        self._preview_active = bool(checked)
        self._preview_affine = None
        if checked:
            sample = self._current()
            if sample is not None and self._preview_info_for(sample, force=True) is None:
                self.ws.message("当前分支未配置预处理节点或预览生成失败，已保持原图显示", 3000)
                self._preview_active = False
                self.preview_pre.blockSignals(True)
                self.preview_pre.setChecked(False)
                self.preview_pre.blockSignals(False)
        if self.canvas is not None:
            self.canvas.set_readonly(False)
        self.refresh()

    def _populate_ocr_list(self) -> None:
        sample = self._current()
        selected_text = self._selected_text
        self.ocr_list.blockSignals(True)
        try:
            self.ocr_list.clear()
            if sample is None:
                self._selected_text = None
                return
            selected_row = -1
            for ann in sample.annotations:
                if ann.type not in ("ocr_quad", "poly"):
                    continue
                prefix = "AI" if ann.is_auto else "人工"
                label_text = ann.text or "（无文本）"
                item = QListWidgetItem(f"[{prefix}] {label_text}")
                item.setForeground(label_color("text"))
                item.setData(Qt.ItemDataRole.UserRole, ann)
                self.ocr_list.addItem(item)
                if selected_text is not None and (ann.text or "") == selected_text:
                    if selected_row < 0:
                        selected_row = self.ocr_list.count() - 1
            if selected_row >= 0:
                self.ocr_list.setCurrentRow(selected_row)
                item = self.ocr_list.item(selected_row)
                if item is not None:
                    item.setSelected(True)
            else:
                self._selected_text = None
        finally:
            self.ocr_list.blockSignals(False)

    def _step(self, delta: int) -> None:
        if self.session.step(delta):
            self.ws.set_current_sample_index(self.session.current_index)

    def refresh(self) -> None:
        super().refresh()
        self.branch_label.setText(f"分支：{self._branch_name()}")
        sample = self._current()
        if sample is None:
            self.canvas.set_readonly(False)
            self.canvas.set_image_path("")
            self.sample_info.setText("尚无样本\n请先加载图片文件夹并选择一个样本")
            self._populate_ocr_list()
            return
        self._preview_affine = None
        display_path = sample.path
        preview_note = ""
        if self.preview_pre.isChecked():
            info = self._preview_info_for(sample)
            if info is not None:
                self._preview_active = True
                display_path = str(info.get("derived_path") or sample.path)
                affine = info.get("affine") or []
                self._preview_affine = (
                    [float(v) for v in affine] if len(affine) == 6 else None
                )
                preview_note = (
                    "\n当前显示：预处理图预览（只读，标注坐标仍为原图坐标）"
                )
            else:
                self._preview_active = False
        else:
            self._preview_active = False
        ok = self.canvas.set_image_path(display_path)
        if not ok:
            self.sample_info.setText(f"无法加载图像：{display_path}")
            return
        self.canvas.set_readonly(self._preview_active and self._preview_affine is not None)
        self._populate_ocr_list()
        self._update_overlays()
        self.sample_info.setText(
            f"{sample.name}（{sample.width}×{sample.height}）\n"
            f"{sample_summary(sample)}{preview_note}"
        )

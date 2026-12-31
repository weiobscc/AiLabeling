"""统一人工标注页（manual_label），基于工作台基类。

在本页对一个样本：
    - 通过画布工具条切换矩形 / 多边形 / 画笔 / 橡皮擦 / OBB / 关键点 / 分类标注
    - 拖拽绘制人工标注（蓝色，producer=manual）
    - 叠加显示 AI 预标注（红色，可开关）；可直接拖动/缩放/改文本/删除微调，
      首次修改自动转为人工标注，也可用「采纳本张 / 采纳全部 AI」批量转为人工
    - 选择模式编辑/移动/缩放/拖点，Delete / Del 删除
    - 上/下一张切换样本
"""
from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import QSize, Qt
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

from frontend.api_client import get_api_client
from frontend.schema import Sample
from frontend.ui.common.fa_icons import fa_icon, icon_pixmap
from frontend.ui.tools.image_canvas import ImageCanvas
from frontend.ui.tools.preview_async import AsyncPreviewRequester
from frontend.ui.tools.view_common import build_overlays, label_color, sample_summary
from frontend.ui.tools.workbench import AnnotationWorkbench, ToggleListWidget

_SAM_MODELS = [
    ("sam2_tiny", "SAM 2.1 Tiny（默认）"),
    ("sam2_small", "SAM 2.1 Small"),
    ("sam2_base_plus", "SAM 2.1 Base+"),
    ("sam2_large", "SAM 2.1 Large"),
]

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
    """统一人工标注页。"""

    enabled_tool_ids = frozenset({
        "select", "rect", "obb", "keypoint", "cls", "polygon", "brush", "eraser", "sam",
    })
    default_active_tool = "rect"

    def __init__(self, ws, parent=None) -> None:
        super().__init__(ws, parent)
        self._tool_name = "人工标注"
        self._node_id = ""
        self._tool_id = "manual_label"
        self._labels_signature: tuple = ()
        self._selected_label: Optional[str] = None
        self._preview_cache: dict = {}
        self._preview_affine = None
        self._preview_active = False
        self._preview_token = -1
        self._preview_req = AsyncPreviewRequester(self, delay_ms=140)
        self._preview_req.ready.connect(self._on_preview_ready)
        self._preview_req.failed.connect(self._on_preview_failed)
        # 先建面板页（含 label_combo），供 _build_content 填充类别建议使用
        self.populate_param_panel(self.param_body)
        self._build_content()
        self.refresh()

    def set_node(self, node_id: str, tool_id: str, meta: dict, params: dict) -> None:
        self._node_id = node_id
        self._tool_id = tool_id
        self._preview_req.cancel()
        self._preview_token = -1
        self._preview_cache.clear()
        self._tool_name = meta.get("name", self._tool_name)
        self.title.setText(self._tool_name)
        label = str(params.get("label") or "").strip()
        if label:
            if self.label_combo.findText(label) < 0:
                self.label_combo.addItem(label)
            self.label_combo.setCurrentText(label)
        self.update_preview_availability()

    # ------------------------------------------------------------------ #
    # 中央内容（工具条 + 画布）
    # ------------------------------------------------------------------ #
    def _build_content(self) -> None:
        lay = self.content_lay

        self.title = QLabel("人工标注")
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

        self.btn_adopt = QPushButton("采纳本张 AI")
        self.btn_adopt_all = QPushButton("采纳全部 AI")
        self.btn_adopt.setIcon(fa_icon("check", size=14))
        self.btn_adopt_all.setIcon(fa_icon("list-checks", size=14))
        self.btn_adopt.setToolTip("把当前样本的 AI 预标注转为人工标注（也可直接拖动/编辑 AI 标注自动转为人工）")
        self.btn_adopt_all.setToolTip("把项目中所有 AI 预标注转为人工标注")
        for b in (self.btn_adopt, self.btn_adopt_all):
            b.setStyleSheet(_BTN)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            bar.addWidget(b)

        self.show_auto = QCheckBox("显示 AI 预标注")
        self.show_auto.setChecked(True)
        self.show_auto.setStyleSheet("font-size: 12px; color: #475569; padding: 2px;")
        bar.addWidget(self.show_auto)

        self.preview_pre = QCheckBox("预处理图预览")
        self.preview_pre.setStyleSheet("font-size: 12px; color: #475569; padding: 2px;")
        self.preview_pre.setToolTip(
            "按当前节点上游预处理链生成派生图并叠加映射后的标注（只读预览，"
            "标注坐标真值仍为原图坐标）"
        )
        bar.addWidget(self.preview_pre)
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
        self.btn_adopt.clicked.connect(self._on_adopt_current)
        self.btn_adopt_all.clicked.connect(self._on_adopt_all)
        self.show_auto.toggled.connect(self.refresh)
        self.preview_pre.toggled.connect(self._on_preview_toggled)
        self.canvas.sig_sam_prompt_changed.connect(self._update_sam_prompt_label)

        self._sync_label_combo()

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
        self.label_combo.currentTextChanged.connect(
            lambda text: self._sync_manage_label_selection(str(text).strip())
        )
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
        self._build_sam_tab(tabs)

    def _build_sam_tab(self, tabs) -> None:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(12, 10, 12, 12)
        lay.setSpacing(8)

        head = QHBoxLayout()
        head.setSpacing(6)
        icon = QLabel()
        icon.setPixmap(icon_pixmap("wand-sparkles", color="#8B5CF6", size=14))
        head.addWidget(icon)
        title = QLabel("SAM 交互式辅助")
        title.setStyleSheet("font-size: 12px; font-weight: 700; color: #334155;")
        head.addWidget(title)
        head.addStretch()
        lay.addLayout(head)

        tip = QLabel(
            "切换到工具条「智能分割」工具（S）：左键点选目标或拖框提示，"
            "Ctrl/Shift+点选为负样本；点「生成多边形」写入人工标注。"
        )
        tip.setWordWrap(True)
        tip.setStyleSheet(
            "font-size: 11px; color: #475569; background: #F5F3FF;"
            " border: 1px solid #DDD6FE; border-radius: 10px; padding: 8px;"
        )
        lay.addWidget(tip)

        model_row = QHBoxLayout()
        model_row.setSpacing(6)
        model_row.addWidget(QLabel("模型："))
        self.sam_model_combo = QComboBox()
        for mid, label in _SAM_MODELS:
            self.sam_model_combo.addItem(label, mid)
        model_row.addWidget(self.sam_model_combo, 1)
        lay.addLayout(model_row)

        tip_model_dir = QLabel(
            "权重目录：backend/model_zoo/sam/（未安装权重时使用 Mock 演示）"
        )
        tip_model_dir.setWordWrap(True)
        tip_model_dir.setStyleSheet("font-size: 10px; color: #94A3B8;")
        lay.addWidget(tip_model_dir)
        self.btn_sam_download = QPushButton("下载模型…")
        self.btn_sam_download.setIcon(fa_icon("download", size=14))
        self.btn_sam_download.setStyleSheet(_BTN)
        self.btn_sam_download.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_sam_download.setToolTip(
            "打开模型下载中心（魔搭 ModelScope / HuggingFace 一键下载到 backend/model_zoo/）"
        )
        self.btn_sam_download.clicked.connect(self._open_sam_model_download)
        lay.addWidget(self.btn_sam_download)

        self.sam_prompt_label = QLabel(
            "提示：尚未提供（左键点选或拖框，Ctrl/Shift 点为负样本）"
        )
        self.sam_prompt_label.setWordWrap(True)
        self.sam_prompt_label.setStyleSheet(
            "font-size: 11px; color: #475569; background: #F8FAFC;"
            " border: 1px solid #E6EAF2; border-radius: 8px; padding: 7px;"
        )
        lay.addWidget(self.sam_prompt_label)

        self.btn_sam_generate = QPushButton("生成多边形")
        self.btn_sam_generate.setIcon(
            fa_icon("wand-sparkles", normal="#FFFFFF", active="#FFFFFF", on="#FFFFFF", size=14)
        )
        self.btn_sam_generate.setStyleSheet(
            "QPushButton { background: #7C3AED; color: #FFFFFF; border: none;"
            " border-radius: 8px; padding: 6px 12px; font-size: 12px; font-weight: 600; }"
            "QPushButton:hover { background: #6D28D9; }"
            "QPushButton:pressed { background: #5B21B6; }"
        )
        self.btn_sam_generate.setIconSize(QSize(14, 14))
        self.btn_sam_generate.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_sam_generate.clicked.connect(self._on_sam_generate)
        lay.addWidget(self.btn_sam_generate)

        row = QHBoxLayout()
        row.setSpacing(6)
        self.btn_sam_clear = QPushButton("清除提示")
        self.btn_sam_refine = QPushButton("用 SAM 精修选中")
        for b in (self.btn_sam_clear, self.btn_sam_refine):
            b.setStyleSheet(_BTN)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            row.addWidget(b)
        self.btn_sam_clear.clicked.connect(self._on_sam_clear)
        self.btn_sam_refine.clicked.connect(self._on_sam_refine_selected)
        self.btn_sam_refine.setToolTip("用选择工具选中矩形/多边形等标注后，按 SAM 结果替换为贴合轮廓的多边形")
        lay.addLayout(row)
        lay.addStretch()

        tabs.addTab(page, "AI 辅助")

    def _on_label_row(self, item: QListWidgetItem) -> None:
        """点击类别行 → 设为当前激活类别。"""
        text = item.data(Qt.ItemDataRole.UserRole)
        if text:
            self.set_active_label(str(text))

    def _on_label_selection_changed(self) -> None:
        item = self.label_list.currentItem()
        if item is not None and item.isSelected():
            self._selected_label = item.data(Qt.ItemDataRole.UserRole)
        else:
            self._selected_label = None
        self._update_overlays()

    def on_tool_changed(self, tool_id: str) -> None:
        self._update_overlays()
        if hasattr(self, "sam_prompt_label"):
            self._update_sam_prompt_label()

    def _overlay_label_filter(self) -> Optional[str]:
        if self.active_tool == "select":
            return self._selected_label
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
                only_label=self._overlay_label_filter(),
                editable_auto=False,
                affine=self._preview_affine,
                editable=False,
            ))
            return
        self.canvas.set_overlays(build_overlays(
            sample,
            show_manual=True,
            show_auto=self.show_auto.isChecked(),
            only_label=self._overlay_label_filter(),
            editable_auto=True,
        ))

    # ------------------------------------------------------------------ #
    # 预处理图预览
    # ------------------------------------------------------------------ #
    def _current_node_id(self) -> str:
        return str(getattr(self, "_node_id", "") or "")

    def _preview_available(self) -> bool:
        checker = getattr(self.ws, "has_upstream_preprocess", None)
        if callable(checker):
            try:
                return bool(checker(self._current_node_id()))
            except Exception:  # noqa: BLE001
                return False
        return True

    def update_preview_availability(self) -> None:
        """按当前标注节点上游是否有预处理节点，启用/禁用预处理图预览勾选。"""
        if not hasattr(self, "preview_pre"):
            return
        available = self._preview_available()
        self.preview_pre.setEnabled(available)
        self._preview_req.cancel()
        self._preview_token = -1
        self._preview_cache.clear()
        if available:
            self.preview_pre.setToolTip(
                "按当前节点上游预处理链生成内存预览图并叠加映射后的标注（只读预览，"
                "不落盘；标注坐标真值仍为原图坐标）"
            )
            if self.preview_pre.isChecked() and self.isVisible():
                self.refresh()
        else:
            self.preview_pre.setToolTip(
                "当前标注节点上游没有预处理节点（预处理工具需放在标注节点上游并建立连线），"
                "无法开启预处理图预览"
            )
            was_checked = self.preview_pre.isChecked()
            if was_checked:
                self.preview_pre.blockSignals(True)
                self.preview_pre.setChecked(False)
                self.preview_pre.blockSignals(False)
                self._preview_active = False
                self._preview_affine = None
            if was_checked and self.isVisible():
                self.refresh()

    def _preview_cache_key(self, sample) -> tuple:
        return (int(getattr(sample, "db_id", 0) or 0), self._current_node_id())

    def _schedule_preview(self, sample) -> None:
        if sample is None or not getattr(sample, "db_id", 0):
            return
        if not self.preview_pre.isChecked():
            return
        project_id = getattr(self.session, "project_id", None)
        if not project_id:
            return
        key = self._preview_cache_key(sample)
        if key in self._preview_cache:
            return
        flush = getattr(self.ws, "flush_pipeline", None)
        if callable(flush):
            flush()
        pid = int(project_id)
        node_id = self._current_node_id()
        sample_id = int(sample.db_id)

        def fetch():
            return get_api_client().preview_preprocess_node(
                pid,
                node_id=node_id,
                sample_id=sample_id,
                include_self=False,
            )

        self._preview_token = self._preview_req.request(fetch)

    def _on_preview_ready(self, token: int, report: object) -> None:
        if int(token) != int(self._preview_token) or not self.preview_pre.isChecked():
            return
        sample = self._current()
        if sample is None or not isinstance(report, dict):
            return
        if not report.get("ops") or not report.get("image_base64"):
            self._fail_preview("上游未产生预处理结果")
            return
        self._preview_cache[self._preview_cache_key(sample)] = report
        self.refresh()

    def _on_preview_failed(self, token: int, err: str) -> None:
        if int(token) != int(self._preview_token):
            return
        self._fail_preview(str(err))

    def _fail_preview(self, err: str) -> None:
        self._preview_req.cancel()
        self._preview_token = -1
        self._preview_active = False
        self._preview_affine = None
        if self.preview_pre.isChecked():
            self.preview_pre.blockSignals(True)
            self.preview_pre.setChecked(False)
            self.preview_pre.blockSignals(False)
        self.ws.message(
            f"预处理图预览失败：{err}（请确认预处理节点位于当前标注节点上游并已连线）",
            4500,
        )
        self.refresh()

    def _on_preview_toggled(self, checked: bool) -> None:
        if checked:
            sample = self._current()
            if sample is None or not self._preview_available():
                self.preview_pre.blockSignals(True)
                self.preview_pre.setChecked(False)
                self.preview_pre.blockSignals(False)
                return
            self._preview_active = False
            self._preview_affine = None
            self.refresh()
        else:
            self._preview_req.cancel()
            self._preview_token = -1
            self._preview_active = False
            self._preview_affine = None
            if self.canvas is not None:
                self.canvas.set_readonly(False)
            self.refresh()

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

    def active_label(self) -> str:
        return self._current_label()

    def set_active_label(self, name: str) -> None:
        name = str(name or "").strip()
        if not name:
            return
        if self.label_combo.findText(name) < 0:
            self.label_combo.addItem(name)
        self.label_combo.setCurrentText(name)
        self._sync_manage_label_selection(name)
        self.ws.update_active_node_params({"label": name})
        self.ws.message(f"当前标注标签：{name}", 1500)

    def _sync_label_combo(self) -> None:
        """类别集合变化时才刷新下拉（避免打断输入、避免每次切图扫描全量样本）。"""
        signature = tuple(self.session.labels)
        if signature == self._labels_signature:
            return
        self._fill_label_suggestions()
        self._labels_signature = tuple(self.session.labels)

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
            labels = list(self.session.labels)
            for lb in counts:
                if lb not in labels:
                    labels.append(lb)
            selected_row = -1
            for lb in labels:
                cnt = counts.get(lb, 0)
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
            if ann.type == "cls":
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

    # ------------------------------------------------------------------ #
    # SAM 交互式辅助分割
    # ------------------------------------------------------------------ #
    def _sam_model(self) -> str:
        data = self.sam_model_combo.currentData()
        return str(data) if data else "sam2_tiny"

    def _open_sam_model_download(self) -> None:
        from frontend.ui.common.model_download_dialog import ModelDownloadDialog

        dlg = ModelDownloadDialog(self, preselect_model=self._sam_model())
        dlg.model_downloaded.connect(
            lambda _mid, path: self.ws.message(f"模型已下载：{path}", 3000)
        )
        dlg.exec()

    def _update_sam_prompt_label(self) -> None:
        if not hasattr(self, "sam_prompt_label") or self.canvas is None:
            return
        prompt = self.canvas.sam_prompts()
        points = prompt.get("points") or []
        box = prompt.get("box")
        if box:
            self.sam_prompt_label.setText(
                f"提示框：({box[0]:.0f}, {box[1]:.0f}) - ({box[2]:.0f}, {box[3]:.0f})"
            )
        elif points:
            pos = sum(1 for p in points if (p[2] if len(p) > 2 else 1))
            neg = len(points) - pos
            self.sam_prompt_label.setText(
                f"提示点：{len(points)} 个（正样本 {pos} / 负样本 {neg}）"
            )
        else:
            self.sam_prompt_label.setText(
                "提示：尚未提供（左键点选或拖框，Ctrl/Shift 点为负样本）"
            )

    @staticmethod
    def _annotation_bbox(ann) -> Optional[list]:
        coords = getattr(ann, "coords", None) or []
        if not coords:
            return None
        if isinstance(coords[0], (list, tuple)):
            pts = [
                (float(p[0]), float(p[1]))
                for p in coords
                if isinstance(p, (list, tuple)) and len(p) >= 2
            ]
            if not pts:
                return None
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            return [min(xs), min(ys), max(xs), max(ys)]
        if len(coords) >= 4:
            x1, y1, x2, y2 = [float(v) for v in coords[:4]]
            return [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
        return None

    def _on_sam_clear(self) -> None:
        if self.canvas is not None:
            self.canvas.clear_sam_prompts()
            self.ws.message("已清除 SAM 提示", 1500)

    def _on_sam_generate(self) -> None:
        sample = self._current()
        if sample is None:
            self.ws.message("尚无样本", 2000)
            return
        if not sample.db_id:
            self.ws.message("当前样本尚未入库，请重新扫描文件夹", 2500)
            return
        if self.canvas is None:
            return
        prompt = self.canvas.sam_prompts()
        if not prompt.get("points") and not prompt.get("box"):
            self.ws.message("请先在画布上点选目标或拖框给出提示", 2500)
            return
        try:
            api = get_api_client()
            resp = api.sam_segment(
                sample.db_id,
                model=self._sam_model(),
                points=prompt.get("points") or [],
                box=prompt.get("box"),
            )
            polygon = resp.get("polygon") or []
            if len(polygon) < 3:
                self.ws.message("SAM 未返回有效多边形", 2500)
                return
            label = self._current_label()
            self.session.add_manual_annotation(
                sample, label=label, coords=polygon, ann_type="poly"
            )
            self.session.observe_labels([label])
            self.canvas.clear_sam_prompts()
            self.ws.update_active_node_params({"label": label})
            self.ws.refresh_all()
            engine = str(resp.get("engine") or "mock")
            fallback = str(resp.get("fallback_reason") or "")
            if engine == "mock":
                if fallback:
                    engine_note = f"Mock 回退：{fallback}"
                else:
                    engine_note = "Mock 演示"
            else:
                engine_note = f"真实引擎 · {engine}"
            self.ws.message(
                f"SAM 已生成多边形（{self._sam_model()}，{len(polygon)} 个顶点，{engine_note}）",
                3000,
            )
        except Exception as exc:  # noqa: BLE001
            self.ws.message(f"SAM 分割失败：{exc}", 4000)

    def _on_sam_refine_selected(self) -> None:
        sample = self._current()
        if sample is None:
            self.ws.message("尚无样本", 2000)
            return
        if not sample.db_id:
            self.ws.message("当前样本尚未入库，请重新扫描文件夹", 2500)
            return
        ann = self.canvas.selected_annotation() if self.canvas is not None else None
        if ann is None:
            self.ws.message("请先用「选择」工具点击选中要精修的标注", 3000)
            return
        if getattr(ann, "type", "") == "cls":
            self.ws.message("分类标注没有轮廓，无法使用 SAM 精修", 2500)
            return
        box = self._annotation_bbox(ann)
        if box is None:
            self.ws.message("选中标注缺少坐标，无法使用 SAM 精修", 2500)
            return
        try:
            api = get_api_client()
            resp = api.sam_segment(
                sample.db_id, model=self._sam_model(), points=[], box=box
            )
            polygon = resp.get("polygon") or []
            if len(polygon) < 3:
                self.ws.message("SAM 未返回有效多边形", 2500)
                return
            if self.session.replace_annotation_geometry(sample, ann, polygon, "poly"):
                self.ws.refresh_all()
                self.ws.message(
                    f"已用 SAM 精修「{ann.label}」为多边形（{len(polygon)} 个顶点）", 2500
                )
            else:
                self.ws.message("精修替换失败", 2500)
        except Exception as exc:  # noqa: BLE001
            self.ws.message(f"SAM 精修失败：{exc}", 4000)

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
        self._sync_label_combo()
        super().refresh()  # 底部样本条与标签管理
        sample = self._current()
        if sample is None:
            self._preview_req.cancel()
            self._preview_token = -1
            self.canvas.set_readonly(False)
            self.canvas.set_image_path("")
            self.sample_info.setText("尚无样本\n请先加载图片文件夹并选择一个样本")
            self._populate_label_list()
            return
        self._preview_affine = None
        display_path = sample.path
        preview_note = ""
        available = self._preview_available()
        self.preview_pre.setEnabled(available)
        if not available and self.preview_pre.isChecked():
            self.preview_pre.blockSignals(True)
            self.preview_pre.setChecked(False)
            self.preview_pre.blockSignals(False)
        info = None
        if self.preview_pre.isChecked():
            info = self._preview_cache.get(self._preview_cache_key(sample))
            if info is not None:
                self._preview_active = True
                affine = info.get("affine") or []
                self._preview_affine = (
                    [float(v) for v in affine] if len(affine) == 6 else None
                )
                preview_note = (
                    "\n当前显示：预处理图预览（只读，内存预览未落盘，标注坐标仍为原图坐标）"
                )
            else:
                self._preview_active = False
                preview_note = "\n当前显示：原图（正在生成预处理预览…）"
                self._schedule_preview(sample)
        else:
            self._preview_active = False
            self._preview_req.cancel()
            self._preview_token = -1
        if self._preview_active and info is not None:
            import base64 as _base64
            try:
                data = _base64.b64decode(str(info.get("image_base64") or ""))
            except Exception:  # noqa: BLE001
                data = b""
            key = (
                f"preview:{sample.db_id}:{self._current_node_id()}:"
                f"{info.get('chain_hash', '')}"
            )
            ok = self.canvas.set_image_data(data, cache_key=key) if data else False
        else:
            ok = self.canvas.set_image_path(display_path)
        if not ok:
            self.sample_info.setText(f"无法加载图像：{display_path}")
            return
        self.canvas.set_readonly(self._preview_active and self._preview_affine is not None)
        self._populate_label_list()
        self._update_overlays()
        self._update_sam_prompt_label()
        self.sample_info.setText(
            f"{sample.name}（{sample.width}×{sample.height}）\n"
            f"{sample_summary(sample)}{preview_note}"
        )

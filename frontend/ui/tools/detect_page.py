"""目标检测推理页（yolo_detect，当前 Mock 引擎），基于工作台基类。

    - 对单张 / 全部样本运行检测，结果写入对应样本的
      ``auto:yolo_detect:mock`` 标注（红色叠加显示）
    - 只覆盖本工具自己的 auto 结果，不动人工标注
    - 参数（模型 / 置信度）与注册表 yolo_detect 保持一致

Mock 结果基于图像路径 + 模型名做确定性生成：重跑同一张图结果一致，
便于演示「人工标注与 AI 预标注并存」而不会因重跑漂移。
"""
from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from frontend.api_client import get_api_client
from frontend.tools_registry import get_tool
from frontend.schema import PRODUCER_MANUAL, Sample
from frontend.ui.common.fa_icons import fa_icon
from frontend.ui.tools.image_canvas import ImageCanvas
from frontend.ui.tools.view_common import build_overlays, sample_summary
from frontend.ui.tools.workbench import AnnotationWorkbench

_BTN = """
QPushButton { background: #FFFFFF; border: 1px solid #D5DDE9; border-radius: 8px;
  padding: 5px 12px; font-size: 12px; color: #334155; }
QPushButton:hover { background: #F8FAFC; border-color: #C3CEDF; color: #0F172A; }
QPushButton:pressed { background: #F1F5F9; }
QPushButton:disabled { color: #B6C2D2; background: #F8FAFC; border-color: #E9EEF5; }
"""

_RUN_BTN = """
QPushButton { background: #2563EB; color: #FFFFFF; border: none; border-radius: 8px;
  padding: 5px 14px; font-size: 12px; font-weight: 600; }
QPushButton:hover { background: #1D4ED8; }
QPushButton:pressed { background: #1E40AF; }
QPushButton:disabled { background: #BFDBFE; color: #FFFFFF; }
"""

_SOFT_BTN = """
QPushButton { background: #EFF6FF; color: #1D4ED8; border: 1px solid #BFDBFE;
  border-radius: 8px; padding: 5px 14px; font-size: 12px; font-weight: 600; }
QPushButton:hover { background: #DBEAFE; border-color: #93C5FD; }
QPushButton:pressed { background: #BFDBFE; }
QPushButton:disabled { background: #F1F5F9; color: #94A3B8; border-color: #E2E8F0; }
"""

# 本工具写入样本的 auto 前缀（清除/刷新时使用，人工标注不受影响）
AUTO_PREFIX = "auto:yolo_detect"


class DetectPage(AnnotationWorkbench):
    """目标检测推理页。"""

    enabled_tool_ids = frozenset({
        "select", "rect", "obb", "keypoint", "cls", "polygon", "brush", "eraser",
    })
    default_active_tool = "select"

    def __init__(self, ws, parent=None) -> None:
        super().__init__(ws, parent)
        self._node_id = ""
        self._tool_id = "yolo_detect"
        self._auto_prefix = "auto:yolo_detect"
        self._loading_node = False
        self._labels_sig = None
        self._build_content()
        self.populate_param_panel(self.param_body)
        self.refresh()

    # ------------------------------------------------------------------ #
    # 中央内容
    # ------------------------------------------------------------------ #
    def _build_content(self) -> None:
        meta = get_tool(self._tool_id)
        params = meta.get("params", [])
        models = []
        conf_default = 0.45
        for p in params:
            if p["key"] == "model":
                models = list(p.get("options") or [p.get("default")])
            if p["key"] == "conf":
                conf_default = p.get("default", 0.45)
        models = models or ["yolov8n"]

        lay = self.content_lay

        self.title = QLabel("目标检测（Mock 引擎 · 数据流演示）")
        self.title.setStyleSheet(
            "font-size: 14px; font-weight: 700; color: #0F172A;"
        )
        self.title.setToolTip("AI 推理预标注（当前 Mock）：生成候选框供人工参考/修改")

        bar = QHBoxLayout()
        bar.setSpacing(8)
        bar.addWidget(self.title)
        bar.addStretch()
        _lbl = "font-size: 12px; color: #475569;"
        lbl_model = QLabel("模型：")
        lbl_model.setStyleSheet(_lbl)
        bar.addWidget(lbl_model)
        self.model_combo = QComboBox()
        for m in models:
            self.model_combo.addItem(f"{m}（模拟）")
        bar.addWidget(self.model_combo)
        lbl_conf = QLabel("置信度：")
        lbl_conf.setStyleSheet(_lbl)
        bar.addWidget(lbl_conf)
        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setRange(0.0, 0.99)
        self.conf_spin.setSingleStep(0.05)
        self.conf_spin.setValue(float(conf_default))
        bar.addWidget(self.conf_spin)
        lay.addLayout(bar)

        # 动作条
        actions = QHBoxLayout()
        actions.setSpacing(8)
        self.btn_one = QPushButton("检测当前图")
        self.btn_all = QPushButton("检测全部图片")
        self.btn_clear = QPushButton("清除本工具结果")
        self.btn_one.setStyleSheet(_RUN_BTN)
        self.btn_one.setIcon(fa_icon("scan-search", normal="#FFFFFF", active="#FFFFFF", on="#FFFFFF", size=14))
        self.btn_all.setStyleSheet(_SOFT_BTN)
        self.btn_all.setIcon(fa_icon("play", normal="#1D4ED8", active="#1E40AF", on="#1D4ED8", size=14))
        self.btn_clear.setStyleSheet(_BTN)
        self.btn_clear.setIcon(fa_icon("trash", size=14))
        for b in (self.btn_one, self.btn_all, self.btn_clear):
            b.setCursor(Qt.CursorShape.PointingHandCursor)
        actions.addWidget(self.btn_one)
        actions.addWidget(self.btn_all)
        actions.addWidget(self.btn_clear)

        self.show_manual = QCheckBox("显示人工标注")
        self.show_manual.setChecked(True)
        self.show_manual.setStyleSheet("font-size: 12px; color: #475569; padding: 2px;")
        actions.addWidget(self.show_manual)
        actions.addStretch()
        lay.addLayout(actions)

        # 画布（预览检测结果）
        self.canvas = ImageCanvas()
        self.set_canvas(self.canvas)
        lay.addWidget(self.canvas, 1)

        self.model_combo.currentIndexChanged.connect(self._on_param_changed)
        self.conf_spin.valueChanged.connect(self._on_param_changed)

        # 接线
        self.canvas.set_label_provider(self._current_label)
        self.canvas.sig_new_box.connect(self._on_new_box)
        self.canvas.sig_new_poly.connect(self._on_new_poly)
        self.canvas.sig_new_obb.connect(self._on_new_obb)
        self.canvas.sig_new_keypoint.connect(self._on_new_keypoint)
        self.canvas.sig_new_cls.connect(self._on_new_cls)
        self.canvas.sig_delete_annotation.connect(self._on_delete)
        self.btn_one.clicked.connect(self.run_current)
        self.btn_all.clicked.connect(self.run_all)
        self.btn_clear.clicked.connect(self.clear_all)
        self.show_manual.toggled.connect(self.refresh)

    # ------------------------------------------------------------------ #
    # 右侧参数面板（共享「标签管理」Tab + 本页「说明」Tab）
    # ------------------------------------------------------------------ #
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

        lb_row = QHBoxLayout()
        lb_row.setSpacing(6)
        lb_title = QLabel("标注类别：")
        lb_title.setStyleSheet("font-size: 12px; color: #475569;")
        lb_row.addWidget(lb_title)
        self.label_combo = QComboBox()
        self.label_combo.setEditable(True)
        self.label_combo.setMinimumWidth(110)
        self.label_combo.setToolTip("手工绘制矩形/画笔时使用的类别")
        lb_row.addWidget(self.label_combo, 1)
        lay.addLayout(lb_row)

        self.detect_note = QLabel(
            "检测结果按“auto:yolo_detect”写入样本，红色叠加显示，仅供人工参考。"
        )
        self.detect_note.setWordWrap(True)
        self.detect_note.setStyleSheet(
            "font-size: 11px; color: #475569; background: #EFF6FF;"
            " border: 1px solid #BFDBFE; border-radius: 10px; padding: 8px;"
        )
        lay.addWidget(self.detect_note)
        lay.addStretch()

        tabs.addTab(page, "说明")

    # ------------------------------------------------------------------ #
    def _model_name(self) -> str:
        text = self.model_combo.currentText()
        return text.split("（")[0].strip() if text else "yolov8n"

    def _conf(self) -> float:
        return float(self.conf_spin.value())

    def set_node(self, node_id: str, tool_id: str, meta: dict, params: dict) -> None:
        self._node_id = node_id
        self._tool_id = tool_id
        self._auto_prefix = f"auto:{tool_id}"
        self._loading_node = True
        try:
            options = []
            for p in meta.get("params", []):
                if p["key"] == "model":
                    options = list(p.get("options") or [p.get("default")])
            if options:
                self.model_combo.clear()
                for m in options:
                    self.model_combo.addItem(f"{m}（模拟）")
                model = str(params.get("model") or options[0])
                idx = self.model_combo.findText(f"{model}（模拟）")
                if idx < 0:
                    idx = 0
                self.model_combo.setCurrentIndex(idx)
            if "conf" in params:
                self.conf_spin.setValue(float(params.get("conf") or 0.45))
            name = meta.get("name", "目标检测")
            self.title.setText(f"{name}（Mock 引擎 · 数据流演示）")
        finally:
            self._loading_node = False
        self.refresh()

    def _on_param_changed(self, *_args) -> None:
        if self._loading_node:
            return
        values = {"model": self._model_name(), "conf": self._conf()}
        self.ws.update_active_node_params(values)

    def _current(self) -> Optional[Sample]:
        return self.session.current()

    def _current_label(self) -> str:
        text = self.label_combo.currentText().strip()
        return text or "object"

    def _sync_label_combo(self) -> None:
        labels = tuple(self.session.labels)
        if labels == self._labels_sig:
            return
        self._labels_sig = labels
        current = self.label_combo.currentText()
        self.label_combo.blockSignals(True)
        self.label_combo.clear()
        for lb in self.session.labels:
            self.label_combo.addItem(lb)
        if current:
            self.label_combo.setCurrentText(current)
        elif self.session.labels:
            self.label_combo.setCurrentText(self.session.labels[0])
        else:
            self.label_combo.setCurrentText("object")
        self.label_combo.blockSignals(False)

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
        self.ws.refresh_all()

    def _on_new_poly(self, label: str, pts: list) -> None:
        sample = self._current()
        if sample is None or len(pts) < 3:
            return
        self.session.add_manual_annotation(
            sample, label=label, coords=pts, ann_type="poly"
        )
        self.session.observe_labels([label])
        self.ws.refresh_all()

    def _on_new_obb(self, label: str, pts: list) -> None:
        sample = self._current()
        if sample is None or len(pts) < 3:
            return
        self.session.add_manual_annotation(
            sample, label=label, coords=pts, ann_type="obb"
        )
        self.session.observe_labels([label])
        self.ws.refresh_all()

    def _on_new_keypoint(self, label: str, pts: list) -> None:
        sample = self._current()
        if sample is None or not pts:
            return
        self.session.add_manual_annotation(
            sample, label=label, coords=pts, ann_type="keypoint"
        )
        self.session.observe_labels([label])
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
        self.ws.refresh_all()

    def _on_delete(self, annotation) -> None:
        sample = self._current()
        if sample is None or annotation is None:
            return
        if annotation.producer != PRODUCER_MANUAL:
            return
        self.session.delete_annotation(sample, annotation)
        self.ws.refresh_all()

    # ------------------------------------------------------------------ #
    # 对外操作（通过 API 调用后端检测服务）
    # ------------------------------------------------------------------ #
    def run_current(self) -> None:
        sample = self._current()
        if sample is None:
            self.ws.message("请先在底部样本条中点击一张图片", 3000)
            return
        if not sample.db_id:
            self.ws.message("当前样本尚未入库，请重新扫描文件夹", 3000)
            return

        try:
            self.session.flush_pending()
            api = get_api_client()
            results = api.run_detection(
                tool_id=self._tool_id,
                model=self._model_name(),
                conf=self._conf(),
                sample_ids=[sample.db_id],
            )
            self.session.refresh_from_api()
            total = sum(r["count"] for r in results) if results else 0
            self.ws.refresh_all()
            self.ws.message(f"当前图检测完成：{total} 个候选框", 2500)
        except Exception as e:
            self.ws.message(f"检测失败：{e}", 4000)

    def run_all(self) -> None:
        if not self.session.samples:
            self.ws.message("没有可检测的样本：请先选择图片文件夹", 3000)
            return

        try:
            self.session.flush_pending()
            api = get_api_client()
            sample_ids = [s.db_id for s in self.session.samples if s.db_id]
            if not sample_ids:
                self.ws.message("没有有效的样本可检测", 3000)
                return
            results = api.run_detection(
                tool_id=self._tool_id,
                model=self._model_name(),
                conf=self._conf(),
                sample_ids=sample_ids,
            )
            self.session.refresh_from_api()
            total = sum(r["count"] for r in results) if results else 0
            self.session.collect_labels()
            self.ws.refresh_all()
            self.ws.message(f"检测完成：{len(sample_ids)} 张，共 {total} 个候选框", 4000)
        except Exception as e:
            self.ws.message(f"检测失败：{e}", 4000)

    def clear_all(self) -> None:
        cleared = self.session.clear_auto_all(self._auto_prefix)
        self.ws.refresh_all()
        self.ws.message(f"已清除本工具结果：{cleared} 条", 3000)

    # ------------------------------------------------------------------ #
    def set_tool_info(self, name: str) -> None:
        self.title.setText(name)
        self.title.setToolTip(
            "AI 推理预标注（当前 Mock）：生成候选框供人工参考/修改"
        )

    def refresh(self) -> None:
        super().refresh()  # 底部样本条
        self._sync_label_combo()
        sample = self._current()
        if sample is None:
            self.canvas.set_image_path("")
            self.sample_info.setText("尚无样本\n请先加载图片文件夹并选择一个样本")
            return
        ok = self.canvas.set_image_path(sample.path)
        if not ok:
            self.sample_info.setText(f"无法加载图像：{sample.path}")
            return
        self.canvas.set_overlays(
            build_overlays(sample, show_manual=self.show_manual.isChecked(), show_auto=True)
        )
        self.sample_info.setText(
            f"{sample.name}（{sample.width}×{sample.height}）\n{sample_summary(sample)}"
        )
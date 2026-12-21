"""传统预处理工具页（preprocess_*）—— 右侧参数表单 + 派生图预览。"""
from __future__ import annotations

import os
from typing import Optional

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from frontend.api_client import get_api_client
from frontend.schema import Sample
from frontend.ui.common.schema_form import SchemaFormWidget
from frontend.ui.tools.image_canvas import ImageCanvas
from frontend.ui.tools.workbench import AnnotationWorkbench

_RUN_STYLE = """
QPushButton { background: #0EA5E9; color: #FFFFFF; border: none; border-radius: 6px;
  padding: 4px 14px; font-size: 12px; font-weight: 600; }
QPushButton:hover { background: #0284C7; }
QPushButton:disabled { background: #CBD5E1; }
"""

_BTN = """
QPushButton { background: #FFFFFF; border: 1px solid #CBD5E1; border-radius: 6px;
  padding: 3px 10px; font-size: 12px; color: #334155; }
QPushButton:hover { background: #F1F5F9; }
"""


class PreprocessPage(AnnotationWorkbench):
    """预处理节点工作区。"""

    default_active_tool = "select"

    def __init__(self, ws, parent=None) -> None:
        super().__init__(ws, parent)
        self._node_id = ""
        self._tool_id = ""
        self._meta: dict = {}
        self._form: Optional[SchemaFormWidget] = None
        self._derived_sample_id: int = -1
        self._last_derived = ""
        self._build_content()
        self.populate_param_panel(self.param_body)
        self.refresh()

    def tool_specs(self):
        specs = super().tool_specs()
        for s in specs:
            s["enabled"] = s["id"] == "select"
        return specs

    def _build_content(self) -> None:
        lay = self.content_lay
        self.title = QLabel("传统预处理")
        self.title.setStyleSheet("font-size: 13px; font-weight: 700; color: #1E293B;")

        bar = QHBoxLayout()
        bar.setSpacing(8)
        bar.addWidget(self.title)
        bar.addStretch()
        self.btn_run = QPushButton("生成预处理图")
        self.btn_run.setStyleSheet(_RUN_STYLE)
        self.btn_run.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_run.clicked.connect(self.run_preview)
        bar.addWidget(self.btn_run)
        lay.addLayout(bar)

        self.canvas = ImageCanvas()
        self.set_canvas(self.canvas)
        lay.addWidget(self.canvas, 1)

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

        self.desc_label = QLabel("选择左侧预处理节点查看参数")
        self.desc_label.setWordWrap(True)
        self.desc_label.setStyleSheet("font-size: 12px; color: #64748B;")
        lay.addWidget(self.desc_label)

        self.form_host = QWidget()
        self.form_lay = QVBoxLayout(self.form_host)
        self.form_lay.setContentsMargins(0, 0, 0, 0)
        self.form_lay.setSpacing(6)
        lay.addWidget(self.form_host)

        self.btn_apply = QPushButton("应用预处理（生成派生图）")
        self.btn_apply.setStyleSheet(_RUN_STYLE)
        self.btn_apply.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_apply.clicked.connect(self.run_preview)
        lay.addWidget(self.btn_apply)

        self.result_label = QLabel("")
        self.result_label.setWordWrap(True)
        self.result_label.setStyleSheet(
            "font-size: 11px; color: #059669; background: #F0FDF4;"
            " border: 1px solid #BBF7D0; border-radius: 6px; padding: 6px;"
        )
        lay.addWidget(self.result_label)
        lay.addStretch()

        tabs.addTab(page, "预处理参数")

    # ------------------------------------------------------------------ #
    def set_node(self, node_id: str, tool_id: str, meta: dict, params: dict) -> None:
        self._node_id = node_id
        self._tool_id = tool_id
        self._meta = meta
        self.title.setText(meta.get("name", "传统预处理"))
        self.desc_label.setText(meta.get("description", ""))
        if self._form is not None:
            self._form.setParent(None)
            self._form.deleteLater()
        self._form = SchemaFormWidget(meta.get("params", []), params, self.form_host)
        self._form.params_changed.connect(self._on_params_changed)
        self.form_lay.addWidget(self._form)
        self._derived_sample_id = -1
        self._last_derived = ""
        self.result_label.setText("")

    def _on_params_changed(self, values: dict) -> None:
        self.ws.update_active_node_params(values)

    def _current(self) -> Optional[Sample]:
        return self.session.current()

    def run_preview(self) -> None:
        sample = self._current()
        if sample is None:
            self.ws.message("请先在底部样本条中选择一张图片", 2500)
            return
        if not self.session.project_id or not self._tool_id:
            self.ws.message("未绑定项目或未选择预处理节点", 2500)
            return
        params = self._form.values() if self._form is not None else {}
        self.ws.update_active_node_params(params)
        try:
            report = get_api_client().preprocess_run(
                self.session.project_id, self._tool_id, params, [sample.db_id]
            )
        except Exception as exc:  # noqa: BLE001
            self.ws.message(f"预处理失败：{exc}", 4000)
            self.result_label.setText(f"失败：{exc}")
            return
        results = report.get("results") or []
        if not results:
            self.ws.message("预处理未产生结果（图片可能不存在）", 3000)
            return
        r = results[0]
        derived = r.get("derived_path", "")
        if derived and os.path.isfile(derived):
            self.canvas.set_image_path(derived)
            self._derived_sample_id = sample.db_id
            self._last_derived = derived
            self.result_label.setText(
                f"派生图：{r.get('width')}×{r.get('height')}\n{derived}"
            )
            self.ws.message(f"预处理完成：{os.path.basename(derived)}", 3000)
        else:
            self.ws.message("预处理结果文件不存在", 3000)

    def refresh(self) -> None:
        super().refresh()
        sample = self._current()
        if sample is None:
            self.canvas.set_image_path("")
            self.sample_info.setText("尚无样本\n请先加载图片文件夹并选择一个样本")
            return
        self.sample_info.setText(
            f"{sample.name}（{sample.width}×{sample.height}）"
        )
        if self._derived_sample_id != sample.db_id:
            self.canvas.set_image_path(sample.path)
            self.result_label.setText("")

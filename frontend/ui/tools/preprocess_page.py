"""传统预处理工具页（preprocess_*）—— 右侧参数表单 + 派生图预览。"""
from __future__ import annotations

import base64
from typing import Optional

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from frontend.api_client import get_api_client
from frontend.schema import Sample
from frontend.ui.common.fa_icons import fa_icon
from frontend.ui.common.schema_form import SchemaFormWidget
from frontend.ui.tools.image_canvas import ImageCanvas
from frontend.ui.tools.preview_async import AsyncPreviewRequester
from frontend.ui.tools.workbench import AnnotationWorkbench

_BTN = """
QPushButton { background: #FFFFFF; border: 1px solid #D5DDE9; border-radius: 8px;
  padding: 5px 12px; font-size: 12px; color: #334155; }
QPushButton:hover { background: #F8FAFC; border-color: #C3CEDF; color: #0F172A; }
QPushButton:disabled { color: #B6C2D2; background: #F8FAFC; border-color: #E9EEF5; }
"""

_STOP_BTN = """
QPushButton { background: #FFFFFF; color: #B91C1C; border: 1px solid #FECACA;
  border-radius: 8px; padding: 5px 12px; font-size: 12px; }
QPushButton:hover { background: #FEF2F2; border-color: #FCA5A5; }
QPushButton:disabled { color: #E2E8F0; border-color: #F1F5F9; background: #FFFFFF; }
"""


class PreprocessPage(AnnotationWorkbench):
    """预处理节点工作区。"""

    default_active_tool = "select"
    show_label_tab = False

    def __init__(self, ws, parent=None) -> None:
        super().__init__(ws, parent)
        self._node_id = ""
        self._tool_id = ""
        self._meta: dict = {}
        self._form: Optional[SchemaFormWidget] = None
        self._preview_sample_id: int = -1
        self._last_preview_chain = ""
        self._preview_token = -1
        self._preview_req = AsyncPreviewRequester(self, delay_ms=160)
        self._preview_req.ready.connect(self._on_preview_ready)
        self._preview_req.failed.connect(self._on_preview_failed)
        self._task_id = None
        self._mock_interval = 0.0
        self._task_timer = QTimer(self)
        self._task_timer.setInterval(300)
        self._task_timer.timeout.connect(self._poll_task)
        self._build_content()
        self.populate_param_panel(self.param_body)
        self.refresh()

    def _build_content(self) -> None:
        lay = self.content_lay
        self.title = QLabel("传统预处理")
        self.title.setStyleSheet("font-size: 14px; font-weight: 700; color: #0F172A;")

        bar = QHBoxLayout()
        bar.setSpacing(8)
        bar.addWidget(self.title)
        bar.addStretch()
        self.btn_preview = QPushButton("预览预处理效果")
        self.btn_preview.setIcon(fa_icon("eye", size=14))
        self.btn_preview.setStyleSheet(_BTN)
        self.btn_preview.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_preview.setCheckable(True)
        self.btn_preview.setToolTip(
            "在原始图片与当前节点预处理链预览之间切换（预览在内存中生成，不落盘）"
        )
        self.btn_preview.toggled.connect(self._on_preview_toggled)
        bar.addWidget(self.btn_preview)
        self.btn_run_batch = QPushButton("整批生成派生图")
        self.btn_run_batch.setIcon(fa_icon("layer-group", size=14))
        self.btn_run_batch.setStyleSheet(_BTN)
        self.btn_run_batch.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_run_batch.setToolTip(
            "在后台为项目全部样本生成当前节点预处理链派生图并缓存（供下游推理/导出/预览复用，支持进度/取消）"
        )
        self.btn_run_batch.clicked.connect(self.run_chain_batch)
        bar.addWidget(self.btn_run_batch)
        self.btn_stop_task = QPushButton("停止")
        self.btn_stop_task.setStyleSheet(_STOP_BTN)
        self.btn_stop_task.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_stop_task.setEnabled(False)
        self.btn_stop_task.clicked.connect(self._cancel_task)
        bar.addWidget(self.btn_stop_task)
        lay.addLayout(bar)

        status_row = QHBoxLayout()
        status_row.setSpacing(8)
        self.task_status_label = QLabel("就绪（整批预处理在后台执行）")
        self.task_status_label.setStyleSheet("font-size: 12px; color: #475569;")
        status_row.addWidget(self.task_status_label, 1)
        self.task_progress = QProgressBar()
        self.task_progress.setRange(0, 100)
        self.task_progress.setValue(0)
        self.task_progress.setFixedWidth(180)
        self.task_progress.setTextVisible(True)
        self.task_progress.setStyleSheet(
            "QProgressBar { border: 1px solid #D5DDE9; border-radius: 7px;"
            " background: #F8FAFC; text-align: center; font-size: 11px;"
            " color: #334155; height: 16px; }"
            "QProgressBar::chunk { background: #2563EB; border-radius: 6px; }"
        )
        self.task_progress.setVisible(False)
        status_row.addWidget(self.task_progress)
        lay.addLayout(status_row)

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
            " border: 1px solid #E6EAF2; border-radius: 10px; padding: 9px;"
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

        self.result_label = QLabel("")
        self.result_label.setWordWrap(True)
        self.result_label.setVisible(False)
        lay.addWidget(self.result_label)
        lay.addStretch()

        tabs.addTab(page, "预处理参数")

    def _set_result(self, text: str, ok: bool = True) -> None:
        self.result_label.setText(text)
        self.result_label.setVisible(bool(text))
        if not text:
            return
        if ok:
            self.result_label.setStyleSheet(
                "font-size: 11px; color: #047857; background: #ECFDF5;"
                " border: 1px solid #A7F3D0; border-radius: 10px; padding: 9px;"
            )
        else:
            self.result_label.setStyleSheet(
                "font-size: 11px; color: #B91C1C; background: #FEF2F2;"
                " border: 1px solid #FECACA; border-radius: 10px; padding: 9px;"
            )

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
        self._preview_req.cancel()
        self._preview_token = -1
        self._preview_sample_id = -1
        self._last_preview_chain = ""
        self.btn_preview.blockSignals(True)
        self.btn_preview.setChecked(False)
        self.btn_preview.setText("预览预处理效果")
        self.btn_preview.blockSignals(False)
        self._set_result("")

    def _on_params_changed(self, values: dict) -> None:
        self.ws.update_active_node_params(values)
        if self.btn_preview.isChecked():
            self._schedule_preview(self._current(), push_params=False)

    def _current(self) -> Optional[Sample]:
        return self.session.current()

    def _node_id_safe(self) -> str:
        return str(getattr(self, "_node_id", "") or "")

    # ------------------------------------------------------------------ #
    # 整批预处理链任务（后台 + 进度 + 取消）
    # ------------------------------------------------------------------ #
    def _set_task_running(self, running: bool) -> None:
        self.btn_run_batch.setEnabled(not running)
        self.btn_stop_task.setEnabled(running and self._task_id is not None)

    def _set_task_status(self, text: str, color: str = "#475569", bold: bool = False) -> None:
        weight = "font-weight: 600;" if bold else ""
        self.task_status_label.setStyleSheet(f"font-size: 12px; color: {color}; {weight}")
        self.task_status_label.setText(text)

    def run_chain_batch(self) -> None:
        if self._task_id is not None:
            self.ws.message("已有预处理任务正在运行，请等待完成或先停止", 2500)
            return
        if not self.session.project_id:
            self.ws.message("未绑定项目或未选择预处理节点", 2500)
            return
        flush = getattr(self.ws, "flush_pipeline", None)
        if callable(flush):
            flush()
        try:
            job = get_api_client().start_preprocess_task(
                int(self.session.project_id),
                node_id=self._node_id_safe(),
                sample_ids=None,
                use_cache=True,
                mock_interval=float(self._mock_interval or 0.0),
            )
        except Exception as exc:  # noqa: BLE001
            self.ws.message(f"启动预处理任务失败：{exc}", 4000)
            return
        self._task_id = int((job or {}).get("id") or 0)
        self.task_progress.setValue(0)
        self.task_progress.setVisible(True)
        self._set_task_running(True)
        self._set_task_status(
            f"已提交预处理任务 #{self._task_id}…",
            "#2563EB", True,
        )
        self._task_timer.start()
        self._poll_task()

    def _poll_task(self) -> None:
        if self._task_id is None:
            self._task_timer.stop()
            return
        try:
            job = get_api_client().get_preprocess_task(self._task_id)
        except Exception as exc:  # noqa: BLE001
            self._task_timer.stop()
            self._task_id = None
            self._set_task_running(False)
            self._set_task_status(f"查询预处理任务失败：{exc}", "#DC2626", True)
            self.ws.message(f"查询预处理任务失败：{exc}", 4000)
            return
        status = str(job.get("status") or "")
        progress = int(round(float(job.get("progress") or 0.0) * 100))
        self.task_progress.setValue(max(0, min(100, progress)))
        if status in ("pending", "running"):
            if job.get("cancel_requested"):
                prefix = "正在取消预处理任务"
            elif status == "pending":
                prefix = "预处理排队中"
            else:
                prefix = "预处理中"
            self._set_task_status(
                f"{prefix}：{job.get('message') or ''}", "#2563EB", True
            )
            return
        self._task_timer.stop()
        job_id = self._task_id
        self._task_id = None
        self._set_task_running(False)
        res = job.get("result") or {}
        if status == "success":
            self.task_progress.setValue(100)
            text = (
                f"预处理完成：{res.get('processed', 0)}/{res.get('total', 0)} 张"
                f"（节点 {res.get('node_id', self._node_id_safe())}，"
                f"缓存命中 {res.get('cached', 0)}）"
            )
            self._set_task_status(text, "#059669", True)
            self.ws.message(text, 3500)
            self.refresh()
            self._set_result(
                text + "\n派生图已缓存，供后续预处理推理/导出复用；预处理链："
                + " → ".join(str(o) for o in (res.get("ops") or []))
            )
        elif status == "cancelled":
            self._set_task_status(f"预处理任务 #{job_id} 已取消", "#B45309", True)
            self.ws.message(
                f"预处理任务 #{job_id} 已取消：{job.get('message') or ''}", 3500
            )
        else:
            err = str(job.get("message") or "未知错误")
            self._set_task_status(f"预处理失败：{err}", "#DC2626", True)
            self.ws.message(f"预处理任务 #{job_id} 失败：{err}", 4500)

    def _cancel_task(self) -> None:
        if self._task_id is None:
            return
        job_id = self._task_id
        try:
            job = get_api_client().cancel_preprocess_task(job_id)
        except Exception as exc:  # noqa: BLE001
            self.ws.message(f"取消预处理任务失败：{exc}", 3500)
            return
        if str(job.get("status")) == "cancelled":
            self._poll_task()
        else:
            self.btn_stop_task.setEnabled(False)
            self._set_task_status(
                f"正在取消预处理任务 #{job_id}…（等待检查点停止）", "#B45309", True
            )
            self._poll_task()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._task_id is not None and not self._task_timer.isActive():
            self._task_timer.start()
            self._poll_task()

    def hideEvent(self, event) -> None:
        self._task_timer.stop()
        super().hideEvent(event)

    def _on_preview_toggled(self, checked: bool) -> None:
        if checked:
            sample = self._current()
            if sample is None or not sample.db_id:
                self.btn_preview.blockSignals(True)
                self.btn_preview.setChecked(False)
                self.btn_preview.blockSignals(False)
                self.ws.message("请先在底部样本条中选择一张图片", 2500)
                return
            self.btn_preview.setText("查看原图")
            self._schedule_preview(sample)
        else:
            self._preview_req.cancel()
            self._preview_token = -1
            self.btn_preview.setText("预览预处理效果")
            sample = self._current()
            if sample is not None:
                self.canvas.set_image_path(sample.path)
                self.sample_info.setText(
                    f"{sample.name}（{sample.width}×{sample.height}）"
                )
            self._preview_sample_id = -1
            self._set_result("")

    def _schedule_preview(self, sample: Sample, push_params: bool = True) -> None:
        if sample is None or not sample.db_id or not self.btn_preview.isChecked():
            return
        if not self.session.project_id:
            self._on_preview_failed(-1, "未绑定项目")
            return
        if push_params:
            params = self._form.values() if self._form is not None else {}
            self.ws.update_active_node_params(params)
        flush = getattr(self.ws, "flush_pipeline", None)
        if callable(flush):
            flush()
        project_id = int(self.session.project_id)
        node_id = self._node_id_safe()
        sample_id = int(sample.db_id)

        def fetch():
            return get_api_client().preview_preprocess_node(
                project_id,
                node_id=node_id,
                sample_id=sample_id,
                include_self=True,
            )

        self._set_result("正在生成预处理预览…")
        self._preview_token = self._preview_req.request(fetch)

    def _on_preview_ready(self, token: int, report: object) -> None:
        if int(token) != int(self._preview_token) or not self.btn_preview.isChecked():
            return
        sample = self._current()
        if sample is None or not isinstance(report, dict):
            return
        try:
            data = base64.b64decode(str(report.get("image_base64") or ""))
        except Exception:  # noqa: BLE001
            data = b""
        if not data:
            self._fail_preview("未生成预览图")
            return
        key = (
            f"preview:{sample.db_id}:{self._node_id_safe()}:"
            f"{report.get('chain_hash', '')}"
        )
        if not self.canvas.set_image_data(data, cache_key=key):
            self._fail_preview("预处理预览图无法显示")
            return
        self._preview_sample_id = sample.db_id
        self._last_preview_chain = str(report.get("chain_hash") or "")
        ops = report.get("ops") or []
        chain = " → ".join(str(o) for o in ops) or "原图"
        self.sample_info.setText(
            f"{sample.name}（{sample.width}×{sample.height}）\n"
            f"当前显示：预处理预览（{report.get('width', 0)}×{report.get('height', 0)}，未落盘）"
        )
        self._set_result(
            f"预览预处理效果（内存预览，未落盘）\n{chain}\n"
            f"链哈希：{self._last_preview_chain}"
        )
        self.ws.message("已切换到预处理预览（再次点击可切回原图）", 2500)

    def _on_preview_failed(self, token: int, err: str) -> None:
        if int(token) != int(self._preview_token):
            return
        self._fail_preview(str(err))

    def _fail_preview(self, err: str) -> None:
        self._preview_req.cancel()
        self._preview_token = -1
        self.btn_preview.blockSignals(True)
        self.btn_preview.setChecked(False)
        self.btn_preview.blockSignals(False)
        self.btn_preview.setText("预览预处理效果")
        sample = self._current()
        if sample is not None:
            self.canvas.set_image_path(sample.path)
            self.sample_info.setText(
                f"{sample.name}（{sample.width}×{sample.height}）"
            )
        self.ws.message(f"预处理预览失败：{err}", 4000)
        self._set_result(f"失败：{err}", ok=False)

    def refresh(self) -> None:
        super().refresh()
        sample = self._current()
        if sample is None:
            self._preview_req.cancel()
            self._preview_token = -1
            self.canvas.set_image_path("")
            self.sample_info.setText("尚无样本\n请先加载图片文件夹并选择一个样本")
            self.btn_preview.setEnabled(False)
            return
        self.btn_preview.setEnabled(
            bool(sample.db_id and getattr(self.session, "project_id", None))
        )
        self.sample_info.setText(
            f"{sample.name}（{sample.width}×{sample.height}）"
        )
        if self.btn_preview.isChecked():
            if self._preview_sample_id != sample.db_id:
                self.canvas.set_image_path(sample.path)
            self._schedule_preview(sample)
        else:
            self.canvas.set_image_path(sample.path)
